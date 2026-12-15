// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `Worker` — runtime lifecycle driver for an [`LLMEngine`].
//!
//! Creates the `DistributedRuntime`, starts the engine, registers the
//! model, serves the endpoint, and runs cleanup on shutdown. Non-generic
//! over the engine type so a PyO3-wrapped engine can feed in through the
//! same `Arc<dyn LLMEngine>` path.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use dynamo_model_card::local_model::runtime_config::{
    DisaggregatedEndpoint, ModelRuntimeConfig, StructuralTagConfig, TOPOLOGY_TAINT_PREFIX,
};
use dynamo_model_card::local_model::{LocalModel, LocalModelBuilder, update_model_taints};
use dynamo_model_card::media_config::{MediaDecoder, MediaFetcher};
use dynamo_model_card::model_type::{ModelInput, ModelType};
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_runtime::config::HealthStatus;
use dynamo_runtime::engine_routes::EngineRouteCallback;
use dynamo_runtime::pipeline::network::Ingress;
use dynamo_runtime::protocols::EndpointId;
use dynamo_runtime::system_health::ReadinessHold;
use dynamo_runtime::telemetry::LifecycleOperationRole;
use dynamo_runtime::traits::DistributedRuntimeProvider;
use dynamo_runtime::{DistributedRuntime, Runtime};
use tokio_util::sync::CancellationToken;

use crate::adapter::{EngineAdapter, RawEngineAdapter};
use crate::admission_gate::{AdmissionEngine, WorkerAdmissionGate};
use crate::disagg::DisaggregationMode;
use crate::engine::{
    EngineConfig, KvEventSource, LLMEngine, MetricsBindings, MetricsCtx, RawEngine,
};
use crate::error::{BackendError, DynamoError, ErrorType};
use crate::experimental::actions::ActionEngine;
use crate::first_token::FirstTokenSource;
use crate::publisher::{PublisherHandles, setup_publishers};

/// Default grace-period in seconds between discovery unregister and engine drain.
/// Mirrors the Python `_DEFAULT_GRACE_PERIOD_SECS` constant.
const DEFAULT_GRACE_PERIOD_SECS: f64 = 5.0;

/// Environment variable name for overriding the grace-period.
/// Shared with the Python helper so a single env var controls both.
const GRACE_PERIOD_ENV: &str = "DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS";

/// Default drain budget: max time spent polling `is_quiescent` before cleanup.
/// Capped at `graceful_shutdown_timeout - CLEANUP_RESERVE_S`.
const DEFAULT_DRAIN_TIMEOUT_S: f64 = 30.0;
const DRAIN_TIMEOUT_ENV: &str = "DYN_PREFILL_DRAIN_TIMEOUT_S";
/// Interval between `engine.is_quiescent()` polls during drain.
const DRAIN_POLL_INTERVAL_S: f64 = 0.5;
/// Cadence at which the drain loop emits a progress log.
const DRAIN_HEARTBEAT_INTERVAL_S: f64 = 5.0;
/// Budget reserved for `cleanup()` so the drain loop can't consume the whole
/// graceful-shutdown deadline and trip the hard-exit that skips cleanup.
const CLEANUP_RESERVE_S: f64 = 5.0;

/// Operator override for the health-check canary, mirrors the Python helper
/// in `lib/bindings/python/src/dynamo/health_check.py`.
const HEALTH_CHECK_PAYLOAD_ENV: &str = "DYN_HEALTH_CHECK_PAYLOAD";

/// Runtime-system route for replacing this worker's caller-managed model taints.
const MODEL_TAINT_UPDATE_NAME: &str = "model_taints";
const MODEL_TAINT_UPDATE_ROUTE: &str = "update/model_taints";

/// Per-worker transport configuration. Explicit values take precedence over
/// environment defaults when the worker constructs its distributed runtime.
#[derive(clap::Args, Clone, Debug, Default, PartialEq, Eq)]
pub struct RuntimeConfig {
    /// Discovery backend selector — e.g. `"etcd"`, `"kubernetes"`, `"file"`,
    /// `"mem"`. Maps to `DYN_DISCOVERY_BACKEND`.
    #[arg(long, env = "DYN_DISCOVERY_BACKEND", value_parser = ["kubernetes", "etcd", "file", "mem"])]
    pub discovery_backend: Option<String>,
    /// Request-plane transport — e.g. `"tcp"`, `"nats"`. Maps to `DYN_REQUEST_PLANE`.
    #[arg(long, env = "DYN_REQUEST_PLANE", value_parser = ["tcp", "nats"], ignore_case = true)]
    pub request_plane: Option<String>,
    /// Response transport. Frontend and workers must use the same value.
    /// Maps to `DYN_RESPONSE_PLANE`.
    #[arg(long, env = "DYN_RESPONSE_PLANE", value_parser = ["tcp", "quic", "velo"])]
    pub response_plane: Option<String>,
    /// Event-plane transport — `"nats"` or `"zmq"`. When `None` the runtime
    /// uses its default transport. Maps to `DYN_EVENT_PLANE`.
    #[arg(long, env = "DYN_EVENT_PLANE", value_parser = [
        clap::builder::PossibleValue::new("nats"),
        clap::builder::PossibleValue::new("zmq").alias(""),
    ])]
    pub event_plane: Option<String>,
}

impl RuntimeConfig {
    pub fn has_overrides(&self) -> bool {
        self.discovery_backend.is_some()
            || self.request_plane.is_some()
            || self.response_plane.is_some()
            || self.event_plane.is_some()
    }

    /// Resolve transport settings without changing the process environment.
    pub fn to_distributed_config(
        &self,
    ) -> anyhow::Result<dynamo_runtime::distributed::DistributedConfig> {
        use dynamo_runtime::pipeline::network::ResponsePlaneMode;

        let mut config =
            dynamo_runtime::distributed::DistributedConfig::from_settings_with_overrides(
                self.discovery_backend.as_deref(),
                self.request_plane.as_deref(),
                self.event_plane.as_deref(),
            )?;
        config.response_plane = match self.response_plane.as_deref() {
            Some("tcp") => Some(ResponsePlaneMode::Tcp),
            Some("quic") => Some(ResponsePlaneMode::Quic),
            Some("velo") => Some(ResponsePlaneMode::Velo),
            Some(value) => {
                anyhow::bail!("invalid response plane '{value}'; expected 'tcp', 'quic', or 'velo'")
            }
            None => None,
        };
        Ok(config)
    }

    /// Apply each set field to the corresponding environment variable.
    /// Unset fields leave the existing environment value untouched.
    pub fn apply_to_env(&self) {
        // SAFETY: set_var is unsafe in edition 2024 because it can race with
        // other threads reading the environment. We call it before any
        // runtime threads spawn, matching the convention used by
        // `dynamo-runtime` itself in DistributedConfig::from_settings.
        unsafe {
            self.apply_with(|key, value| std::env::set_var(key, value));
        }
    }

    fn apply_with(&self, mut set: impl FnMut(&str, &str)) {
        if let Some(ref value) = self.discovery_backend {
            set("DYN_DISCOVERY_BACKEND", value);
        }
        if let Some(ref value) = self.request_plane {
            set("DYN_REQUEST_PLANE", value);
        }
        if let Some(ref value) = self.response_plane {
            set("DYN_RESPONSE_PLANE", value);
        }
        if let Some(ref value) = self.event_plane {
            set("DYN_EVENT_PLANE", value);
        }
    }
}

/// Per-worker runtime configuration.
#[derive(Clone, Debug)]
pub struct WorkerConfig {
    /// Dynamo namespace for discovery routing.
    pub namespace: String,
    /// Component name within the namespace.
    pub component: String,
    /// Endpoint name exposed by this worker (e.g. `"generate"`).
    pub endpoint: String,
    /// Optional KV-state event endpoint. When unset, KV state uses the serving endpoint.
    pub kv_state_endpoint: Option<EndpointId>,
    /// HF repo name or local model path. Empty means name-only registration
    /// (no tokenizer / chat-template on the card). An HF repo is fetched
    /// without weight files; the engine loads weights itself.
    pub model_name: String,
    /// Public-facing model name (operator CLI override). When unset, the
    /// served name falls back to `EngineConfig.served_model_name`, then to
    /// `EngineConfig.model`.
    pub served_model_name: Option<String>,
    /// Whether the engine consumes tokens (`Tokens`) or raw text (`Text`).
    pub model_input: ModelInput,
    /// Comma-separated list, e.g. `"chat,completions"`.
    /// Accepted values: `chat`, `completions`, `embedding`/`embeddings`,
    /// `classify`, `tensor`, `prefill` (see `parse_endpoint_types`).
    pub endpoint_types: String,
    /// Optional path to a custom Jinja chat template. When `None`, the
    /// template shipped with `model_name` is used.
    pub custom_jinja_template: Option<PathBuf>,
    /// Optional tool-call parser name written to model runtime metadata.
    pub tool_call_parser: Option<String>,
    /// Optional reasoning parser name written to model runtime metadata.
    pub reasoning_parser: Option<String>,
    /// Whether templates should omit tools when `tool_choice` is `none`.
    pub exclude_tools_when_tool_choice_none: bool,
    /// Whether this worker should keep an in-process KV indexer.
    pub enable_local_indexer: bool,
    /// Kill switch for KV-aware-routing publishers. When `false`, skip
    /// `engine.kv_event_sources()` and `SnapshotPublisher` setup.
    pub enable_kv_routing: bool,
    /// Per-endpoint Prometheus metric labels appended to every metric.
    /// Common labels: `("model", "<served-name>")`.
    pub metrics_labels: Vec<(String, String)>,
    /// Disaggregation role for this worker.
    ///
    /// `Aggregated` (default) registers the model with the parsed
    /// `endpoint_types`. `Prefill` registers with the legacy `ModelType::Prefill`
    /// marker bit (no OpenAI surface — dual-emitted for cross-version compat)
    /// and `WorkerType::Prefill`, so the frontend's prefill router targets it
    /// via `worker_type`. `Decode` keeps `endpoint_types` and honors
    /// `enable_local_indexer` for its KV event sources. `Encode` registers as
    /// `WorkerType::Encode` with topology needs
    /// `[[Prefill, Decode], [Aggregated]]`; it force-disables the local KV
    /// indexer.
    pub disaggregation_mode: DisaggregationMode,
    /// Operator override. `Worker` resolves precedence: this field >
    /// `DYN_HEALTH_CHECK_PAYLOAD` env > `engine.health_check_payload()`.
    /// Python sets this via `--health-check-payload` / env; Rust-only
    /// engines leave it `None` and let `Worker` read the env directly.
    pub health_check_payload: Option<serde_json::Value>,
    /// Structural-tag guided-decoding policy. Presence enables structural tags.
    pub structural_tag: Option<StructuralTagConfig>,
    /// Runtime / transport overrides used when constructing the
    /// `DistributedRuntime`.
    pub runtime: RuntimeConfig,
    /// When `true`, this worker declares an upstream `Encode` dependency in
    /// its topology `needs`. Meaningful only for `Prefill` and `Aggregated`
    /// roles -- setting it on `Decode` or `Encode` is rejected at
    /// `Worker::run` validation time with `BackendError::InvalidArgument`.
    pub route_to_encoder: bool,
    /// Publish the worker's engine routes through an auxiliary RL discovery endpoint.
    pub enable_rl: bool,
    /// Optional RL topology and weight-transfer metadata published by the worker.
    pub rl_metadata: Option<crate::RlWorkerMetadata>,
    /// Optional frontend media decoding and fetch policy advertised on the
    /// model deployment card.
    pub media_decoder: Option<MediaDecoder>,
    pub media_fetcher: Option<MediaFetcher>,
    /// Deployment-level default thinking mode written to runtime metadata.
    pub default_thinking_mode: Option<String>,
}

impl WorkerConfig {
    /// Effective `enable_local_indexer`, accounting for disaggregation
    /// mode. Encode workers force this off because they don't
    /// host the in-process KV indexer endpoint and must not advertise it.
    pub(crate) fn effective_enable_local_indexer(&self) -> bool {
        self.enable_local_indexer && !self.disaggregation_mode.is_encode()
    }
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            namespace: "dynamo".to_string(),
            component: "backend".to_string(),
            endpoint: "generate".to_string(),
            kv_state_endpoint: None,
            model_name: String::new(),
            served_model_name: None,
            model_input: ModelInput::Tokens,
            endpoint_types: "chat,completions".to_string(),
            custom_jinja_template: None,
            tool_call_parser: None,
            reasoning_parser: None,
            exclude_tools_when_tool_choice_none: true,
            enable_local_indexer: true,
            enable_kv_routing: true,
            metrics_labels: Vec::new(),
            disaggregation_mode: DisaggregationMode::Aggregated,
            health_check_payload: None,
            structural_tag: None,
            runtime: RuntimeConfig::default(),
            route_to_encoder: false,
            enable_rl: false,
            rl_metadata: None,
            media_decoder: None,
            media_fetcher: None,
            default_thinking_mode: None,
        }
    }
}

/// Lifecycle state for [`Worker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LifecycleState {
    /// `start_engine` has not been called (or shutdown arrived first and
    /// flipped us straight to `Stopped`).
    Init,
    /// `engine.start()` returned successfully; `engine.cleanup()` is owed.
    Running,
    /// `engine.start()` raised. The engine may have allocated partial
    /// state (inner LLM, sockets, background tasks) before failing, so
    /// `engine.cleanup()` is still owed exactly once.
    StartFailed,
    /// Cleanup done. `engine.cleanup()` will not be called again.
    Stopped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EngineRouteLifecycle {
    Starting,
    Running,
    ShuttingDown,
}

/// The serving endpoint's discovery state while the worker runs: whether a
/// control holds it out, what discovery holds, and the engine's live
/// readiness. Guarded by the lock that serializes discovery changes while
/// engine routes run; each register or unregister call then goes through
/// [`reconcile_discovery`] under that lock.
#[derive(Debug)]
struct Withdrawal {
    /// A pause or sleep control withdrew the endpoint; only a resume or wake
    /// control returns it. Set only once the endpoint is out of discovery.
    by_control: bool,
    /// Whether the endpoint is in discovery after the last successful
    /// change. `None` while unknown: a change that failed or was cancelled
    /// may still have taken effect, so the next reconcile makes its call
    /// again. Some discovery stores refuse to remove an absent instance.
    is_registered: Option<bool>,
    /// The engine's readiness, if it reports one. Installed once, when the
    /// engine routes open. Every decision reads its live value; nothing
    /// caches it.
    readiness: Option<tokio::sync::watch::Receiver<bool>>,
    /// Asks the readiness follower for a pass. A control notifies it right
    /// before each discovery call it makes, so a call the control does not
    /// finish is made again.
    retry: Arc<tokio::sync::Notify>,
    /// Test seam: decides how each discovery call goes.
    #[cfg(test)]
    discovery_gate: Option<Arc<DiscoveryGate>>,
}

impl Default for Withdrawal {
    fn default() -> Self {
        Self {
            by_control: false,
            // Serving starts by registering the endpoint.
            is_registered: Some(true),
            readiness: None,
            retry: Arc::new(tokio::sync::Notify::new()),
            #[cfg(test)]
            discovery_gate: None,
        }
    }
}

impl Withdrawal {
    /// The engine's latest readiness, read now: `true` while it takes new
    /// requests, and for an engine that reports no readiness.
    fn is_engine_ready(&self) -> bool {
        self.readiness
            .as_ref()
            .is_none_or(|readiness| *readiness.borrow())
    }

    /// Whether the serving endpoint belongs in discovery now.
    fn should_be_registered(&self) -> bool {
        !self.by_control && self.is_engine_ready()
    }
}

/// Test seam for discovery calls. [`reconcile_discovery`] runs it inside its
/// shutdown-cancellable select, around the real register or unregister call,
/// so a test can make that call fail, fail after it took effect, or wait,
/// exactly where a slow or broken discovery store would.
#[cfg(test)]
#[derive(Debug)]
struct DiscoveryGate {
    /// What the next calls do, in order; once it is empty, calls go through.
    script: std::sync::Mutex<std::collections::VecDeque<GateStep>>,
    /// The direction of every call that reached the gate (`true` = register).
    attempts: std::sync::Mutex<Vec<bool>>,
}

#[cfg(test)]
#[derive(Debug)]
enum GateStep {
    /// The call fails without reaching discovery.
    Fail,
    /// The call reaches discovery and takes effect, then reports a failure.
    FailAfterCall,
    /// The call notifies `entered`, then waits for `release` before it
    /// reaches discovery.
    Hold {
        entered: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    },
    /// The call takes effect, then notifies `entered` and waits for
    /// `release` before it returns.
    HoldAfterCall {
        entered: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    },
}

#[cfg(test)]
impl DiscoveryGate {
    fn new(steps: impl IntoIterator<Item = GateStep>) -> Arc<Self> {
        Arc::new(Self {
            script: std::sync::Mutex::new(steps.into_iter().collect()),
            attempts: std::sync::Mutex::new(Vec::new()),
        })
    }

    /// Runs right before the real call: records it, then runs the next step
    /// if it acts before the call. Returns the step to run after the call.
    async fn before_call(&self, register: bool) -> anyhow::Result<Option<GateStep>> {
        self.attempts.lock().unwrap().push(register);
        // The guard is dropped at the end of this statement, before any await.
        let step = self.script.lock().unwrap().pop_front();
        match step {
            Some(GateStep::Fail) => anyhow::bail!("scripted discovery failure"),
            Some(GateStep::Hold { entered, release }) => {
                entered.notify_one();
                release.notified().await;
                Ok(None)
            }
            after_call => Ok(after_call),
        }
    }

    /// Runs right after the real call succeeded.
    async fn after_call(step: Option<GateStep>) -> anyhow::Result<()> {
        match step {
            Some(GateStep::FailAfterCall) => {
                anyhow::bail!("scripted discovery failure after the call took effect")
            }
            Some(GateStep::HoldAfterCall { entered, release }) => {
                entered.notify_one();
                release.notified().await;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn attempts(&self) -> Vec<bool> {
        self.attempts.lock().unwrap().clone()
    }
}

/// Delay before retrying a discovery change that following engine readiness
/// could not make.
const READINESS_RETRY_INTERVAL: Duration = Duration::from_secs(1);

/// An engine a host drives, tagged by request modality: the sidecar [`Worker`]
/// or the direct-mode host in [`crate::direct`]. The variants share the
/// lifecycle (driven via the forwarders below); they differ in the adapter
/// that serves their requests: `Llm` → token pipeline ([`EngineAdapter`]),
/// `Raw` → JSON passthrough ([`RawEngineAdapter`]) for media, `Action` →
/// opaque bidirectional frames. A new media modality is a new `Raw` engine,
/// not a new variant.
#[derive(Clone)]
#[non_exhaustive]
pub enum EngineKind {
    Llm(Arc<dyn LLMEngine>),
    Raw(Arc<dyn RawEngine>),
    /// Experimental; served in direct mode only. See
    /// [`crate::experimental::actions`].
    Action(Arc<dyn ActionEngine>),
}

impl EngineKind {
    pub(crate) async fn start(&self, worker_id: u64) -> Result<EngineConfig, DynamoError> {
        match self {
            EngineKind::Llm(e) => e.start(worker_id).await,
            EngineKind::Raw(e) => e.start(worker_id).await,
            EngineKind::Action(e) => e.start(worker_id).await,
        }
    }

    pub(crate) async fn cleanup(&self) -> Result<(), DynamoError> {
        match self {
            EngineKind::Llm(e) => e.cleanup().await,
            EngineKind::Raw(e) => e.cleanup().await,
            EngineKind::Action(e) => e.cleanup().await,
        }
    }

    /// See [`LLMEngine::is_quiescent`].
    async fn is_quiescent(&self) -> Result<Option<bool>, DynamoError> {
        match self {
            EngineKind::Llm(e) => e.is_quiescent().await,
            EngineKind::Raw(e) => e.is_quiescent().await,
            EngineKind::Action(_) => Ok(None),
        }
    }

    async fn setup_metrics(&self, ctx: MetricsCtx<'_>) -> Result<MetricsBindings, DynamoError> {
        match self {
            EngineKind::Llm(e) => e.setup_metrics(ctx).await,
            EngineKind::Raw(e) => e.setup_metrics(ctx).await,
            EngineKind::Action(_) => Ok(MetricsBindings::default()),
        }
    }

    /// See [`LLMEngine::engine_lost`].
    pub(crate) async fn engine_lost(&self) -> DynamoError {
        match self {
            EngineKind::Llm(e) => e.engine_lost().await,
            EngineKind::Raw(e) => e.engine_lost().await,
            EngineKind::Action(e) => e.engine_lost().await,
        }
    }

    /// See [`LLMEngine::readiness`].
    fn readiness(&self) -> Option<tokio::sync::watch::Receiver<bool>> {
        match self {
            EngineKind::Llm(e) => e.readiness(),
            // Raw media and action engines report no readiness of their own.
            EngineKind::Raw(_) | EngineKind::Action(_) => None,
        }
    }

    pub(crate) async fn kv_event_sources(&self) -> Result<Vec<KvEventSource>, DynamoError> {
        match self {
            EngineKind::Llm(e) => e.kv_event_sources().await,
            // Raw media and action engines have no block-structured KV cache to route on.
            EngineKind::Raw(_) | EngineKind::Action(_) => Ok(Vec::new()),
        }
    }

    async fn health_check_payload(&self) -> Result<Option<serde_json::Value>, DynamoError> {
        match self {
            EngineKind::Llm(e) => e.health_check_payload().await,
            EngineKind::Raw(e) => e.health_check_payload().await,
            EngineKind::Action(_) => Ok(None),
        }
    }

    fn tensor_model_config(&self) -> Option<dynamo_model_card::tensor_model::TensorModelConfig> {
        match self {
            EngineKind::Llm(_) | EngineKind::Action(_) => None,
            EngineKind::Raw(engine) => engine.tensor_model_config(),
        }
    }

    async fn supported_controls(&self) -> Result<Vec<String>, DynamoError> {
        match self {
            EngineKind::Llm(e) => e.supported_controls().await,
            // Raw media and action engines advertise no semantic engine controls.
            EngineKind::Raw(_) | EngineKind::Action(_) => Ok(Vec::new()),
        }
    }

    async fn engine_control(
        &self,
        control: String,
        body: serde_json::Value,
    ) -> Result<serde_json::Value, DynamoError> {
        match self {
            EngineKind::Llm(e) => e.engine_control(control, body).await,
            EngineKind::Raw(_) | EngineKind::Action(_) => Ok(serde_json::json!({
                "status": "error",
                "message": format!("unsupported engine control: {control}"),
            })),
        }
    }

    fn validate_engine_control(
        &self,
        control: &str,
        body: &serde_json::Value,
    ) -> Result<(), DynamoError> {
        match self {
            EngineKind::Llm(e) => e.validate_engine_control(control, body),
            EngineKind::Raw(_) | EngineKind::Action(_) => Ok(()),
        }
    }

    async fn supported_updates(&self) -> Result<Vec<String>, DynamoError> {
        match self {
            EngineKind::Llm(e) => e.supported_updates().await,
            // Raw media and action engines advertise no semantic engine updates.
            EngineKind::Raw(_) | EngineKind::Action(_) => Ok(Vec::new()),
        }
    }

    async fn engine_update(
        &self,
        update: String,
        body: serde_json::Value,
    ) -> Result<serde_json::Value, DynamoError> {
        match self {
            EngineKind::Llm(e) => e.engine_update(update, body).await,
            EngineKind::Raw(_) | EngineKind::Action(_) => Ok(serde_json::json!({
                "status": "error",
                "message": format!("unsupported engine update: {update}"),
            })),
        }
    }

    async fn on_endpoint_ready(
        &self,
        endpoint: dynamo_runtime::component::Endpoint,
    ) -> Result<(), DynamoError> {
        match self {
            EngineKind::Llm(e) => e.on_endpoint_ready(endpoint).await,
            // Raw media and action engines publish no discovery records of their own.
            EngineKind::Raw(_) | EngineKind::Action(_) => Ok(()),
        }
    }

    /// Raw media engines (image/video/audio) register name-only — the engine
    /// loads the model itself and the model has no LLM artifacts (tokenizer /
    /// chat template / config.json) for Dynamo to fetch.
    fn is_raw(&self) -> bool {
        matches!(self, EngineKind::Raw(_))
    }
}

/// Why a sidecar finished running one engine connection.
#[derive(Debug)]
pub enum ConnectionExit {
    Shutdown,
    EngineLost { reason: DynamoError, paused: bool },
    StartFailed(DynamoError),
}

/// Runtime host for an engine (an [`LLMEngine`] or a [`RawEngine`]).
///
/// `run()` creates the distributed runtime, calls `engine.start()`,
/// registers the model, serves the endpoint, and calls
/// `engine.cleanup()` on shutdown (guaranteed once `start()` succeeded).
pub struct Worker {
    engine: EngineKind,
    config: WorkerConfig,
    state: LifecycleState,
    /// Only the sidecar can own a runtime that outlives this worker.
    connection_scoped: bool,
    /// Finish all cleanup, but do not reuse the runtime after a failed teardown.
    teardown_error: Option<DynamoError>,
    /// Gates administrative engine routes so they cannot run before the serving
    /// endpoint is registered or after shutdown begins. Concurrent read guards
    /// let independent routes run in parallel while shutdown waits for accepted
    /// Rust route futures to exit.
    engine_route_lifecycle: Arc<tokio::sync::RwLock<EngineRouteLifecycle>>,
    /// Serializes discovery changes while engine routes run (pause and resume
    /// controls, following engine readiness) and shutdown's final lifecycle
    /// transition, and holds what each decision reads, so a resume cannot
    /// re-register a stale worker.
    engine_route_mutation: Arc<tokio::sync::Mutex<Withdrawal>>,
    /// Signals in-flight Rust administrative route futures to stop. Engine
    /// adapters that detach work (such as a separately scheduled language
    /// runtime task) remain responsible for cancelling that work themselves.
    engine_route_shutdown: CancellationToken,
    /// Cancelled as `engine.cleanup()` starts; see `EngineAdapter::with_engine_cleanup`.
    engine_cleanup: CancellationToken,
    /// KV-aware-routing publisher handles. Drained in `cleanup_once` while NATS is alive.
    publishers: Option<PublisherHandles>,
    /// Framework-owned lifecycle gauges. Set in `setup_publishing` after
    /// `engine.start()` succeeds; observed in `cleanup_once` and the drain
    /// step. Always present once `start()` returns Ok, independent of
    /// whether the engine returned a component publisher.
    lifecycle: Option<crate::metrics::LifecycleGauges>,
    /// This worker's backend admission gate, which its token pipeline admits
    /// network requests through. Created as the worker serves, for its
    /// component; anything else serving for this worker holds a clone.
    admission_gate: WorkerAdmissionGate,
}

impl Worker {
    /// Build a `Worker` for a token-pipeline [`LLMEngine`].
    pub fn new(engine: Arc<dyn LLMEngine>, config: WorkerConfig) -> Self {
        Self::with_engine(EngineKind::Llm(engine), config)
    }

    /// Build a `Worker` for a raw media-pipeline [`RawEngine`]
    /// (image/video/audio generation).
    pub fn new_raw(engine: Arc<dyn RawEngine>, config: WorkerConfig) -> Self {
        Self::with_engine(EngineKind::Raw(engine), config)
    }

    /// Build a `Worker` for an engine of any kind, as an engine plugin's factory returns it.
    /// [`run`](Self::run) and [`run_with_drt`](Self::run_with_drt) reject a kind the `Worker`
    /// does not serve.
    pub fn from_kind(engine: EngineKind, config: WorkerConfig) -> Self {
        Self::with_engine(engine, config)
    }

    fn with_engine(engine: EngineKind, config: WorkerConfig) -> Self {
        Self {
            engine,
            config,
            state: LifecycleState::Init,
            connection_scoped: false,
            teardown_error: None,
            engine_route_lifecycle: Arc::new(tokio::sync::RwLock::new(
                EngineRouteLifecycle::Starting,
            )),
            engine_route_mutation: Arc::new(tokio::sync::Mutex::new(Withdrawal::default())),
            engine_route_shutdown: CancellationToken::new(),
            engine_cleanup: CancellationToken::new(),
            publishers: None,
            lifecycle: None,
            admission_gate: WorkerAdmissionGate::default(),
        }
    }

    /// Admit this worker's requests through `admission_gate`, a handle its
    /// caller also gave the worker's engine, so the engine's own registrations
    /// size the gate the worker admits through rather than another.
    pub fn with_admission_gate(mut self, admission_gate: WorkerAdmissionGate) -> Self {
        self.admission_gate = admission_gate;
        self
    }

    /// Lifecycle driver. Takes owned `self` — `Worker` is single-shot and
    /// cannot be reused after `run()` returns.
    ///
    /// Shutdown sequence (mirrors `graceful_shutdown_with_discovery` in
    /// `components/src/dynamo/common/utils/graceful_shutdown.py`):
    ///   1. `endpoint.unregister_endpoint_instance()` — router stops routing.
    ///   2. Sleep `DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS` (default 5s) to
    ///      let in-flight router decisions complete.
    ///   3. Poll `engine.is_quiescent()` until it returns true or the drain
    ///      budget (`DYN_PREFILL_DRAIN_TIMEOUT_S`, default 30s) expires.
    ///   4. `engine.cleanup()` — release engine resources while NATS / etcd
    ///      are still reachable.
    ///   5. Return — caller (`run.rs`) drives `runtime.shutdown()` for
    ///      request-plane drain and transport teardown.
    ///
    /// A SIGTERM/SIGINT listener is installed at the top of `run` and
    /// shared via a [`CancellationToken`]:
    ///   * Pre-start signal (during `DistributedRuntime` construction):
    ///     the post-DRT cancellation check returns `Ok(())` cleanly and
    ///     `engine.start()` is never called.
    ///   * Mid-start signal: `engine.start()` is allowed to complete (we
    ///     never cancel a partially-initialized engine mid-flight); the
    ///     post-start cancellation check then runs the orchestrator
    ///     directly without entering the serve loop.
    ///   * Mid-serve signal: the serve loop's [`tokio::select`] picks up
    ///     the same token and runs the orchestrator.
    ///
    /// `engine.cleanup()` is guaranteed to run exactly once if
    /// `engine.start()` succeeded, regardless of which path led to shutdown.
    pub async fn run(self, runtime: Runtime) -> Result<(), DynamoError> {
        // Validate the worker config up front so misconfiguration surfaces
        // before any signal handlers, tokio tasks, or runtime construction.
        // The same validation is also reachable via `run_inner`, but doing
        // it here means a user who passes an unsupported `model_input`
        // doesn't pay the cost of installing signal handlers and spawning
        // a listener task just to get an InvalidArgument error.
        validate_model_input(self.config.model_input, &self.engine)?;
        validate_route_to_encoder(&self.config)?;

        // Install the OS signal handlers synchronously, before spawning
        // anything, so a SIGTERM delivered between this point and the
        // task's first poll is captured by the kernel-side handler rather
        // than the OS default (which would terminate the process abruptly).
        // `Signal::recv` then drives the shared cancellation token.
        let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .map_err(|e| {
                err(
                    ErrorType::Backend(BackendError::Unknown),
                    format!("install SIGTERM handler: {e}"),
                )
            })?;
        let mut sigint = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
            .map_err(|e| {
                err(
                    ErrorType::Backend(BackendError::Unknown),
                    format!("install SIGINT handler: {e}"),
                )
            })?;

        // Single shared shutdown signal observed across all phases. The
        // background task only flips the token; lifecycle transitions stay
        // on this owned Worker instance.
        let shutdown_token = CancellationToken::new();
        let signal_token = shutdown_token.clone();
        let signal_handle = tokio::spawn(async move {
            tokio::select! {
                _ = sigterm.recv() => tracing::info!("SIGTERM received"),
                _ = sigint.recv() => tracing::info!("SIGINT received"),
            }
            signal_token.cancel();
        });

        let outcome = self.run_with_shutdown(runtime, None, shutdown_token).await;
        signal_handle.abort();
        let _ = signal_handle.await;
        outcome
    }

    /// Run on the sidecar's already-connected runtime and process shutdown token.
    /// Registration, drain and cleanup retain the ordinary Worker behavior.
    pub async fn run_with_drt(
        self,
        drt: DistributedRuntime,
        shutdown: CancellationToken,
    ) -> Result<(), DynamoError> {
        validate_model_input(self.config.model_input, &self.engine)?;
        validate_route_to_encoder(&self.config)?;
        self.run_with_shutdown(drt.runtime().clone(), Some(drt), shutdown)
            .await
    }

    /// Serve one connection on a long-lived sidecar runtime. The caller owns
    /// the process token. Each worker gets its own cancellation and cleanup.
    pub async fn run_connection(
        mut self,
        drt: DistributedRuntime,
        shutdown: &CancellationToken,
        paused: bool,
    ) -> Result<ConnectionExit, DynamoError> {
        validate_model_input(self.config.model_input, &self.engine)?;
        validate_route_to_encoder(&self.config)?;
        self.connection_scoped = true;
        self.engine_route_mutation.lock().await.by_control = paused;
        self.drive(drt.runtime().clone(), Some(drt), shutdown.child_token())
            .await
    }

    async fn run_with_shutdown(
        self,
        runtime: Runtime,
        drt: Option<DistributedRuntime>,
        shutdown_token: CancellationToken,
    ) -> Result<(), DynamoError> {
        match self.drive(runtime, drt, shutdown_token).await? {
            ConnectionExit::Shutdown => Ok(()),
            ConnectionExit::EngineLost { reason, .. } | ConnectionExit::StartFailed(reason) => {
                Err(reason)
            }
        }
    }

    async fn drive(
        mut self,
        runtime: Runtime,
        drt: Option<DistributedRuntime>,
        shutdown_token: CancellationToken,
    ) -> Result<ConnectionExit, DynamoError> {
        // Mirror `dynamo_runtime::Worker::execute`'s shutdown deadline:
        // once a signal arrives, the orchestrator + cleanup must finish
        // within `DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT` seconds (plus the
        // grace-period sleep, which is a fixed wait rather than a hang
        // risk), otherwise we exit(911). Healthy long-running workers
        // never hit this — the timer only starts after `shutdown_token`
        // is cancelled. A lost engine starts the same shutdown.
        let engine = self.engine.clone();
        let connection_scoped = self.connection_scoped;
        let (outcome, lost) = {
            let inner_fut = self.run_inner(runtime.clone(), drt, &shutdown_token);
            tokio::pin!(inner_fut);

            // If startup and loss wake together, signal loss before startup
            // can poll a pending registration on the reusable runtime.
            let (finished, lost) = if connection_scoped {
                tokio::select! {
                    biased;
                    _ = shutdown_token.cancelled() => (None, None),
                    error = engine.engine_lost() => (None, Some(error)),
                    result = &mut inner_fut => (Some(result), None),
                }
            } else {
                tokio::select! {
                    biased;
                    result = &mut inner_fut => (Some(result), None),
                    _ = shutdown_token.cancelled() => (None, None),
                    error = engine.engine_lost() => (None, Some(error)),
                }
            };
            match finished {
                Some(result) => (result, None),
                None => {
                    if let Some(error) = &lost {
                        if !connection_scoped {
                            tracing::error!(%error, "Engine lost; shutting down the worker");
                        }
                        shutdown_token.cancel();
                    }
                    if !connection_scoped {
                        runtime.mark_shutting_down();
                    }
                    let timeout = graceful_shutdown_timeout();
                    let grace = grace_period_secs();
                    let deadline = shutdown_deadline(timeout, grace);
                    tracing::debug!(
                        "graceful shutdown started; deadline {}s ({}s timeout + {:.2}s grace)",
                        deadline.as_secs(),
                        timeout.as_secs(),
                        grace,
                    );
                    let result = match tokio::time::timeout(deadline, &mut inner_fut).await {
                        Ok(result) => result,
                        Err(_) => {
                            tracing::error!(
                                "Graceful shutdown exceeded {}s; force-exiting with code 911. \
                                 Set DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT to override.",
                                deadline.as_secs()
                            );
                            std::process::exit(911);
                        }
                    };
                    (result, lost)
                }
            }
        };

        let start_failed = self.state == LifecycleState::StartFailed;
        if !connection_scoped {
            runtime.mark_shutting_down();
        }
        self.cleanup_once().await;
        if let Some(error) = self.teardown_error {
            return Err(error);
        }

        if let Some(reason) = lost {
            if connection_scoped && start_failed {
                return Ok(ConnectionExit::StartFailed(reason));
            }
            if let Err(error) = outcome {
                if connection_scoped {
                    // Never start another worker over a failed teardown.
                    return Err(error);
                }
                tracing::warn!(%error, "Worker shutdown failed");
            }
            let paused = self.engine_route_mutation.lock().await.by_control;
            return Ok(ConnectionExit::EngineLost { reason, paused });
        }
        match outcome {
            Ok(()) => Ok(ConnectionExit::Shutdown),
            Err(error) if start_failed => Ok(ConnectionExit::StartFailed(error)),
            Err(error) => Err(error),
        }
    }

    /// Connect with per-worker transport settings, start the engine, and serve
    /// requests until shutdown. The caller owns signal handling and cleanup.
    async fn run_inner(
        &mut self,
        runtime: Runtime,
        drt: Option<DistributedRuntime>,
        shutdown: &CancellationToken,
    ) -> Result<(), DynamoError> {
        // model_input was already validated at the top of `run`; re-checking
        // here would double-error on misconfig.
        let drt = match drt {
            Some(drt) => drt,
            None => {
                let config = self.config.runtime.to_distributed_config().map_err(|e| {
                    err(
                        ErrorType::Backend(BackendError::InvalidArgument),
                        format!("distributed runtime config: {e}"),
                    )
                })?;
                let result = DistributedRuntime::new(runtime, config).await;
                // A signal cancels DRT initialization through the runtime token.
                // Preserve the clean pre-start shutdown contract before mapping
                // independent connection failures to CannotConnect.
                if shutdown.is_cancelled() {
                    return Ok(());
                }
                result.map_err(|e| {
                    err(
                        ErrorType::Backend(BackendError::CannotConnect),
                        format!("distributed runtime: {e}"),
                    )
                })?
            }
        };
        tracing::debug!("distributed runtime connected");

        let namespace = drt
            .namespace(&self.config.namespace)
            .map_err(|e| crate::error::cannot_connect(format!("namespace: {e}")))?;
        let component = namespace.component(&self.config.component).map_err(|e| {
            err(
                ErrorType::Backend(BackendError::CannotConnect),
                format!("component: {e}"),
            )
        })?;
        let endpoint = component.endpoint(&self.config.endpoint);
        let result = self.run_on_endpoint(endpoint.clone(), shutdown).await;
        if self.connection_scoped {
            // The next connection uses this same name and runtime ID.
            drt.local_endpoint_registry().unregister(endpoint.name());
            drt.system_health()
                .lock()
                .unregister_health_check_target(endpoint.name());
            namespace.release();
        }
        result
    }

    async fn run_on_endpoint(
        &mut self,
        endpoint: dynamo_runtime::component::Endpoint,
        shutdown: &CancellationToken,
    ) -> Result<(), DynamoError> {
        tracing::debug!(
            namespace = %self.config.namespace,
            component = %self.config.component,
            endpoint = %self.config.endpoint,
            "component and endpoint resolved"
        );

        // Shutdown arrived during DRT construction; engine never started,
        // nothing to clean up.
        if shutdown.is_cancelled() {
            tracing::info!("Shutdown signal observed before engine.start(); exiting cleanly");
            return Ok(());
        }

        // Pull the worker's unique runtime ID from the DRT before handing it
        // to the engine. Backed by `discovery_client.instance_id()` so it is
        // unique-per-replica by construction; engines see only an opaque
        // `worker_id`.
        let worker_id = endpoint.drt().connection_id();
        let engine_start = std::time::Instant::now();
        let engine_config = if self.connection_scoped {
            // A signal must interrupt a replacement stuck waiting for readiness.
            tokio::select! {
                biased;
                _ = shutdown.cancelled() => {
                    self.state = LifecycleState::StartFailed;
                    return Ok(());
                }
                result = self.start_engine(worker_id) => result?,
            }
        } else {
            self.start_engine(worker_id).await?
        };
        let model_load_time_seconds = engine_start.elapsed().as_secs_f64();
        tracing::debug!(
            model = %engine_config.model,
            worker_id,
            model_load_time_seconds,
            "engine.start() complete"
        );

        // Engine builds its EngineMetrics once. `setup_metrics` is the
        // single hook for both foreign-registry expfmt callbacks (side-
        // effect on engine_metrics) and the structured component publisher
        // (returned in MetricsBindings).
        let engine_metrics =
            crate::metrics::EngineMetrics::with_engine_config(endpoint.clone(), &engine_config);

        // Framework-owned lifecycle gauges (cleanup_time, drain_time,
        // model_load_time) — always emitted, regardless of engine opt-in.
        let lifecycle =
            crate::metrics::LifecycleGauges::new(&engine_metrics, model_load_time_seconds)?;

        self.setup_publishing(
            &endpoint,
            &engine_config,
            &engine_metrics,
            model_load_time_seconds,
            lifecycle,
        )
        .await?;

        // Mid-start signal: engine.start() ran to completion but a signal
        // arrived during it. Skip the serve loop and run the orchestrator
        // directly so `engine.cleanup()` still runs while the runtime is
        // alive.
        if shutdown.is_cancelled() {
            tracing::info!("Shutdown signal observed during engine.start(); running orchestrator");
            self.orchestrator_steps(&endpoint).await;
            return Ok(());
        }

        self.serve_with_orchestrator(&engine_config, endpoint, shutdown.clone())
            .await
    }

    /// Build KV-event publishers and the `SnapshotPublisher` from the
    /// engine's declarations. KV events flow on the engine's own threads
    /// (via Push or ZMQ); snapshot writes flow through the publisher
    /// inline (no polling, no GIL on the framework side). KV/snapshot setup is skipped when the
    /// engine declares neither source, and KV events additionally require a block size. The
    /// lifecycle publisher is independent of those engine declarations.
    async fn setup_publishing(
        &mut self,
        endpoint: &dynamo_runtime::component::Endpoint,
        engine_config: &EngineConfig,
        engine_metrics: &crate::metrics::EngineMetrics,
        model_load_time_seconds: f64,
        lifecycle: crate::metrics::LifecycleGauges,
    ) -> Result<(), DynamoError> {
        let ctx = crate::engine::MetricsCtx {
            model: &engine_config.model,
            component: &self.config.component,
            model_load_time_seconds,
            metrics: engine_metrics,
        };
        let bindings = self.engine.setup_metrics(ctx).await?;

        if !self.config.enable_kv_routing {
            tracing::debug!("enable_kv_routing=false; skipping kv/snapshot publishers");
            self.lifecycle = Some(lifecycle);
            return Ok(());
        }
        let first_token_source = if matches!(&self.engine, EngineKind::Llm(_)) {
            let (worker_type, _) = resolve_worker_type_and_needs(&self.config);
            FirstTokenSource::for_endpoint(endpoint, worker_type).await
        } else {
            None
        };
        let kv_sources = match self.engine.kv_event_sources().await {
            Err(error) if self.connection_scoped => {
                // Engine discovery is still in progress. In particular the
                // replacement can disappear between start and this RPC.
                self.state = LifecycleState::StartFailed;
                return Err(error);
            }
            result => result?,
        };
        if self.connection_scoped
            && !kv_sources.is_empty()
            && let Some(metrics) = crate::kv_publisher::metrics::kv_publisher_metrics()
        {
            metrics.reattach(endpoint.component()).map_err(|e| {
                err(
                    ErrorType::Backend(BackendError::Unknown),
                    format!("KV metrics: {e}"),
                )
            })?;
        }
        if kv_sources.is_empty() && bindings.dp_ranks.is_empty() {
            tracing::debug!(
                "engine returned no KV sources / dp_ranks; skipping KV/snapshot publishers"
            );
            self.publishers = Some(PublisherHandles::lifecycle_only(first_token_source));
            self.lifecycle = Some(lifecycle);
            return Ok(());
        }
        let enable_local_indexer = self.config.effective_enable_local_indexer();
        // None for raw engines (no block-structured KV cache).
        let kv_cache_block_size = engine_config
            .llm
            .as_ref()
            .and_then(|l| l.kv_cache_block_size);
        tracing::debug!(
            kv_sources = kv_sources.len(),
            snapshot_dp_ranks = bindings.dp_ranks.len(),
            enable_local_indexer,
            kv_cache_block_size = ?kv_cache_block_size,
            "Starting KV-aware-routing publishers"
        );
        let kv_state_endpoint = match &self.config.kv_state_endpoint {
            Some(endpoint) => endpoint.clone(),
            None => {
                let endpoint = endpoint.id();
                tracing::debug!(
                    %endpoint,
                    "No KV-state endpoint configured; using the serving endpoint"
                );
                endpoint
            }
        };
        let handles = setup_publishers(
            endpoint,
            &kv_state_endpoint,
            engine_metrics,
            kv_sources,
            bindings.dp_ranks,
            bindings.on_publisher_ready,
            kv_cache_block_size,
            enable_local_indexer,
            first_token_source,
        )
        .await?;
        self.publishers = Some(handles);
        self.lifecycle = Some(lifecycle);
        Ok(())
    }

    /// Register advertised engine controls on the runtime system server.
    async fn register_engine_controls(
        &self,
        endpoint: &dynamo_runtime::component::Endpoint,
    ) -> Result<Vec<String>, DynamoError> {
        let controls = self.engine.supported_controls().await?;
        if controls.is_empty() {
            tracing::debug!("engine returned no management controls");
            return Ok(Vec::new());
        }

        let registry = endpoint.drt().engine_routes();
        let control_count = controls.len();
        for control_name in &controls {
            let callback = engine_control_callback(control_name.clone(), self.engine.clone());
            let callback = wrap_engine_control_callback(
                control_name.clone(),
                callback,
                self.engine.clone(),
                endpoint.clone(),
                self.engine_route_lifecycle.clone(),
                self.engine_route_mutation.clone(),
                self.engine_route_shutdown.clone(),
            );
            // Namespace control routes under `/engine/control/<name>` so they
            // share the `/engine/{*path}` route without colliding with updates.
            registry.register(&format!("control/{control_name}"), callback);
        }
        tracing::info!(control_count, "registered engine management controls");
        Ok(controls)
    }

    /// Register advertised engine updates on the runtime system server.
    ///
    /// Updates are a sibling surface to controls for operations that mutate
    /// engine-managed assets. They register under
    /// `/engine/update/<name>` and, unlike controls, never toggle discovery
    /// registration. They still share the administrative lifecycle gate so
    /// startup and shutdown cannot race an engine mutation.
    async fn register_engine_updates(
        &self,
        endpoint: &dynamo_runtime::component::Endpoint,
    ) -> Result<Vec<String>, DynamoError> {
        let updates = self.engine.supported_updates().await?;
        if updates.is_empty() {
            tracing::debug!("engine returned no management updates");
            return Ok(Vec::new());
        }

        let registry = endpoint.drt().engine_routes();
        let update_count = updates.len();
        if updates.iter().any(|name| name == MODEL_TAINT_UPDATE_NAME) {
            return Err(err(
                ErrorType::Backend(BackendError::InvalidArgument),
                format!(
                    "engine update '{MODEL_TAINT_UPDATE_NAME}' conflicts with reserved Dynamo route /engine/{MODEL_TAINT_UPDATE_ROUTE}"
                ),
            ));
        }
        for update_name in &updates {
            let callback = engine_update_callback(
                update_name.clone(),
                self.engine.clone(),
                self.engine_route_lifecycle.clone(),
                self.engine_route_shutdown.clone(),
            );
            // Namespace update routes under `/engine/update/<name>`.
            registry.register(&format!("update/{update_name}"), callback);
        }
        tracing::info!(update_count, "registered engine management updates");
        Ok(updates)
    }

    async fn activate_engine_routes(&self) {
        // Every control that passes the lifecycle gate, and the follower,
        // decide on the engine's live readiness: install it before the routes
        // open. The engine is asked once.
        if !self.connection_scoped {
            let readiness = self.engine.readiness();
            self.engine_route_mutation.lock().await.readiness = readiness;
        }
        let mut lifecycle = self.engine_route_lifecycle.write().await;
        debug_assert_eq!(*lifecycle, EngineRouteLifecycle::Starting);
        *lifecycle = EngineRouteLifecycle::Running;
    }

    async fn begin_engine_route_shutdown(&self) {
        self.engine_route_shutdown.cancel();
        let _mutation = self.engine_route_mutation.lock().await;
        let mut lifecycle = self.engine_route_lifecycle.write().await;
        *lifecycle = EngineRouteLifecycle::ShuttingDown;
    }

    /// Register the Dynamo-owned model taint update on the runtime system server.
    ///
    /// Unlike engine-advertised updates, this mutates the worker's discovery
    /// metadata and therefore applies uniformly to every engine implementation.
    fn register_model_taint_update_route(&self, endpoint: &dynamo_runtime::component::Endpoint) {
        endpoint.drt().engine_routes().register(
            MODEL_TAINT_UPDATE_ROUTE,
            model_taint_update_callback(
                endpoint.clone(),
                self.engine_route_lifecycle.clone(),
                self.engine_route_shutdown.clone(),
            ),
        );
    }

    fn teardown_failed(&mut self, operation: &'static str, error: impl std::fmt::Display) {
        tracing::warn!(operation, %error, "Worker cleanup failed");
        if self.connection_scoped && self.teardown_error.is_none() {
            self.teardown_error = Some(crate::error::cannot_connect(format!(
                "{operation}: {error}"
            )));
        }
    }

    /// Full graceful-shutdown orchestrator: discovery unregister →
    /// grace period → engine drain → cleanup. Shared by every shutdown path —
    /// pre-serve (mid-start signal) and the serve loop's signal arm.
    async fn orchestrator_steps(&mut self, endpoint: &dynamo_runtime::component::Endpoint) {
        // A scoped worker withdraws once through its StartedEndpoint, which
        // also joins the transport teardown before the next connection.
        if !self.connection_scoped {
            endpoint.drt().runtime().mark_shutting_down();
            if let Err(e) = endpoint.unregister_endpoint_instance().await {
                tracing::warn!(error = %e, "discovery unregister failed");
            } else {
                tracing::info!("Endpoint unregistered from discovery");
            }
        }
        self.run_engine_shutdown_steps().await;
    }

    /// Start the engine exactly once. `Worker::run` consumes `self`, so all
    /// lifecycle transitions are single-threaded and do not need a mutex.
    async fn start_engine(&mut self, worker_id: u64) -> Result<EngineConfig, DynamoError> {
        // `start_engine` is called once from `run_inner`, which consumes
        // `self`. Hitting any other state is a programmer error worth
        // panicking over in release as well as debug builds.
        assert_eq!(
            self.state,
            LifecycleState::Init,
            "start_engine called in unexpected state {:?}",
            self.state
        );
        match self.engine.start(worker_id).await {
            Ok(cfg) => {
                self.state = LifecycleState::Running;
                Ok(cfg)
            }
            Err(e) => {
                // Engine.cleanup() still owed: start() may have built up
                // partial state (inner LLM, sockets, background tasks)
                // before raising, and the contract requires cleanup to be
                // safe against that. cleanup_once() picks up StartFailed.
                self.state = LifecycleState::StartFailed;
                Err(e)
            }
        }
    }

    /// Idempotent cleanup.
    async fn cleanup_once(&mut self) {
        match self.state {
            LifecycleState::Init | LifecycleState::Stopped => {
                // Pre-start shutdown, or cleanup already ran. Nothing
                // engine-side to do — `engine.start()` either never ran
                // or its allocations have already been released.
                self.state = LifecycleState::Stopped;
                return;
            }
            LifecycleState::Running | LifecycleState::StartFailed => {}
        }
        let cleanup_start = std::time::Instant::now();
        self.engine_cleanup.cancel();
        match self.engine.cleanup().await {
            Ok(()) => tracing::info!("Engine cleanup complete"),
            Err(e) if self.connection_scoped => self.teardown_failed("engine cleanup", e),
            Err(e) => tracing::error!(error = %e, "engine cleanup failed"),
        }
        let cleanup_elapsed = cleanup_start.elapsed().as_secs_f64();
        // Record cleanup latency on dynamo_component_cleanup_time_seconds.
        // The gauge is operator-useful when scraped in the brief window
        // between cleanup-complete and pod-terminate.
        if let Some(lifecycle) = self.lifecycle.as_ref() {
            lifecycle.observe_cleanup_time(cleanup_elapsed);
        }
        // Drop publisher handles AFTER engine.cleanup so the engine's last snapshot writes
        // complete. The worker completion publisher follows the serving endpoint's process-local
        // lifetime; its channel closes naturally when the adapter and any request clones drop.
        if self.connection_scoped
            && let Some(handles) = &self.publishers
            && let Err(error) = handles.stop_and_wait().await
        {
            self.teardown_failed("stop KV publishers", error);
        }
        self.publishers = None;
        // Mark stopped even on failure so a follow-up call no-ops. Cleanup may
        // tear down process groups that cannot safely be destroyed twice.
        self.state = LifecycleState::Stopped;
    }

    /// Drive the serve loop and the shutdown orchestrator. Returns when
    /// either the serve loop exits or `shutdown` is cancelled.
    async fn serve_with_orchestrator(
        &mut self,
        engine_config: &EngineConfig,
        endpoint: dynamo_runtime::component::Endpoint,
        shutdown: CancellationToken,
    ) -> Result<(), DynamoError> {
        let model_type = resolve_model_type(&self.config)?;
        let (worker_type, needs) = resolve_worker_type_and_needs(&self.config);
        let rl_config = if self.config.enable_rl {
            Some(
                crate::rl::prepare_endpoint(&endpoint, self.config.rl_metadata.clone()).map_err(
                    |error| {
                        err(
                            ErrorType::Backend(BackendError::InvalidArgument),
                            format!("RL endpoint configuration: {error}"),
                        )
                    },
                )?,
            )
        } else {
            None
        };
        let mut local_model = build_local_model(
            &self.config,
            engine_config,
            self.engine.is_raw(),
            self.engine.tensor_model_config(),
        )
        .await?;
        tracing::debug!("local model built");

        // An LLM engine admits its network requests through this worker's
        // gate. Create it before the engine receives its endpoint or the model
        // is published, so an invalid admission configuration fails startup
        // with nothing published; the ingress below gets the same gate.
        if let EngineKind::Llm(_) = &self.engine {
            self.admission_gate.get_or_create(endpoint.component())?;
        }

        // Hand the engine its serving endpoint before registering the model
        // with discovery. on_endpoint_ready is a fatal handoff: doing it first
        // means a failure leaves nothing published, so there is no stale
        // discovery entry to reclaim. Engines that publish their own discovery
        // records stash the endpoint here, and this
        // still runs before `register_engine_controls`, so `/engine/*` cannot
        // fire before the engine has the endpoint.
        if !self.connection_scoped || !shutdown.is_cancelled() {
            self.engine.on_endpoint_ready(endpoint.clone()).await?;
        }
        if self.connection_scoped && shutdown.is_cancelled() {
            self.cleanup_once().await;
            return Ok(());
        }

        local_model
            .attach(
                &endpoint,
                model_type,
                self.config.model_input,
                None,
                Some(worker_type),
                needs,
            )
            .await
            .map_err(|e| {
                err(
                    ErrorType::Backend(BackendError::Unknown),
                    format!("model attach: {e}"),
                )
            })?;
        tracing::debug!("model registered with discovery");

        let controls = self.register_engine_controls(&endpoint).await?;
        let updates = self.register_engine_updates(&endpoint).await?;
        self.register_model_taint_update_route(&endpoint);

        let result = self
            .serve_registered(
                endpoint.clone(),
                engine_config,
                rl_config,
                &local_model,
                shutdown,
            )
            .await;
        if self.connection_scoped {
            let routes = endpoint.drt().engine_routes();
            for name in controls {
                routes.unregister(&format!("control/{name}"));
            }
            for name in updates {
                routes.unregister(&format!("update/{name}"));
            }
            routes.unregister(MODEL_TAINT_UPDATE_ROUTE);
            LocalModel::detach_from_endpoint(&endpoint, None)
                .await
                .map_err(|e| crate::error::cannot_connect(format!("detach model: {e}")))?;
        }
        result
    }

    async fn serve_registered(
        &mut self,
        endpoint: dynamo_runtime::component::Endpoint,
        engine_config: &EngineConfig,
        rl_config: Option<crate::rl::RlEndpointConfig>,
        local_model: &LocalModel,
        shutdown: CancellationToken,
    ) -> Result<(), DynamoError> {
        let served = resolve_served_name(&self.config, engine_config)
            .unwrap_or_else(|| engine_config.model.clone());
        tracing::info!(
            "Serving {} on {}.{}.{}",
            served,
            self.config.namespace,
            self.config.component,
            self.config.endpoint
        );

        // Build the request adapter and a JSON-shaped health-check probe
        // engine for the worker's modality. The token pipeline
        // (`EngineAdapter`) needs a `JsonProbeAdapter` wrapper to expose a
        // `serde_json::Value` probe surface; the raw pipeline
        // (`RawEngineAdapter`) is already JSON-shaped, so it serves as its
        // own probe. The tuple annotation drives the trait-object coercions.
        let (ingress, probe_engine): (
            Arc<dyn dynamo_runtime::pipeline::network::PushWorkHandler>,
            dynamo_runtime::local_endpoint_registry::LocalAsyncEngine,
        ) = match &self.engine {
            EngineKind::Llm(engine) => {
                let mut engine_adapter =
                    EngineAdapter::new(engine.clone(), self.config.disaggregation_mode)
                        .with_engine_cleanup(self.engine_cleanup.clone());
                if let Some(source) = self
                    .publishers
                    .as_ref()
                    .and_then(PublisherHandles::first_token_source)
                {
                    engine_adapter = engine_adapter.with_first_token_source(source);
                }
                let engine_adapter = Arc::new(engine_adapter);
                let lifecycle_role = match self.config.disaggregation_mode {
                    DisaggregationMode::Prefill => LifecycleOperationRole::Prefill,
                    DisaggregationMode::Decode => LifecycleOperationRole::Decode,
                    DisaggregationMode::Encode => LifecycleOperationRole::Encode,
                    DisaggregationMode::Aggregated => LifecycleOperationRole::Worker,
                };
                // Network requests are admitted through this worker's gate
                // before they reach the engine, sized by the model card it
                // registered above; the local health-check probe below calls
                // the adapter directly, outside admission.
                let admission_gate = self.admission_gate.get()?;
                admission_gate.record_model_card(local_model.card());
                let admitted_engine = if self.config.disaggregation_mode.is_encode() {
                    AdmissionEngine::new_with_cleanup(admission_gate, engine_adapter.clone(), {
                        let engine = engine.clone();
                        move |request| {
                            request.is_encoder_result_release()
                                && engine.is_cleanup_request(request)
                        }
                    })
                } else {
                    AdmissionEngine::new(admission_gate, engine_adapter.clone())
                };
                let ingress =
                    Ingress::for_engine_with_lifecycle_role(admitted_engine, lifecycle_role)
                        .map_err(|e| {
                            err(
                                ErrorType::Backend(BackendError::Unknown),
                                format!("ingress: {e}"),
                            )
                        })?;
                let probe = Arc::new(crate::adapter::JsonProbeAdapter::new(engine_adapter));
                (ingress, probe)
            }
            EngineKind::Raw(engine) => {
                let raw_adapter = Arc::new(RawEngineAdapter::new(engine.clone()));
                let ingress = Ingress::for_engine(raw_adapter.clone()).map_err(|e| {
                    err(
                        ErrorType::Backend(BackendError::Unknown),
                        format!("ingress: {e}"),
                    )
                })?;
                (ingress, raw_adapter)
            }
            EngineKind::Action(_) => return Err(action_engine_in_worker()),
        };

        let metrics_labels = if self.config.metrics_labels.is_empty() {
            None
        } else {
            Some(self.config.metrics_labels.clone())
        };

        // Hold a registration with the DRT's graceful-shutdown tracker for
        // the entire serve + orchestrate window. If `Runtime::shutdown` is
        // initiated externally, its Phase 2 wait will block on this guard
        // (in addition to the endpoint's own registration), so Phase 3
        // (NATS/etcd teardown) doesn't fire until our `orchestrator_steps`
        // — discovery unregister, grace period, drain, cleanup — finishes.
        let _orchestrator_registration = endpoint.drt().register_graceful_task();

        // Precedence: WorkerConfig (Python argparse plumbs CLI/env here) >
        // DYN_HEALTH_CHECK_PAYLOAD env (backstop for Rust-only engines) >
        // engine default. Every override path stamps the `_HEALTH_CHECK`
        // marker so engines can branch on `is_probe(request)` regardless of
        // where the payload came from.
        let probe = match std::mem::take(&mut self.config.health_check_payload)
            .or_else(load_health_check_payload_from_env)
        {
            Some(p) => stamp_canary_marker(p),
            None => self
                .engine
                .health_check_payload()
                .await
                .unwrap_or_else(|e| {
                    tracing::warn!(
                        error = %e,
                        "engine.health_check_payload() failed; canary disabled for this endpoint",
                    );
                    None
                })
                .and_then(stamp_canary_marker),
        };

        let mut builder = endpoint
            .endpoint_builder()
            .handler(ingress)
            .metrics_labels(metrics_labels)
            .graceful_shutdown(true);
        if let Some(payload) = probe {
            builder = builder.health_check_payload(payload);
            // The runtime's `HealthCheckManager` fires the canary by looking
            // up a `LocalAsyncEngine` for this endpoint name. Register the
            // modality's JSON-shaped probe engine so the probe exercises the
            // same `generate()` path as real traffic.
            builder = builder.register_local_engine(probe_engine).map_err(|e| {
                err(
                    ErrorType::Backend(BackendError::Unknown),
                    format!("register_local_engine: {e}"),
                )
            })?;
        }
        // Readiness is this worker's to publish: it is not serviceable until every
        // mandatory endpoint is registered and the engine routes are open. The
        // hold suppresses the whole process's readiness, so covering the primary
        // endpoint also covers the RL endpoint registered further down.
        let readiness_hold = ReadinessHold::take(endpoint.drt().system_health(), endpoint.name());

        if self.connection_scoped && shutdown.is_cancelled() {
            self.begin_engine_route_shutdown().await;
            self.cleanup_once().await;
            return Ok(());
        }
        let connection_shutdown = self.connection_scoped.then_some(&shutdown);
        let register = if self.connection_scoped {
            let mut withdrawal = self.engine_route_mutation.lock().await;
            withdrawal.readiness = self.engine.readiness();
            let register = withdrawal.should_be_registered();
            withdrawal.is_registered = Some(register);
            register
        } else {
            true
        };
        let start_fut = builder.start_with_initial_registration(register, connection_shutdown);
        tokio::pin!(start_fut);
        let mut primary_endpoint = tokio::select! {
            biased;
            result = &mut start_fut => match result {
                Ok(endpoint) => endpoint,
                Err(error) => {
                    self.begin_engine_route_shutdown().await;
                    self.orchestrator_steps(&endpoint).await;
                    return Err(err(
                        ErrorType::Backend(BackendError::Unknown),
                        format!("serve: {error}"),
                    ));
                }
            },
            // Finish an in-flight registration before tearing it down on
            // a shared runtime. Dropping this future can strand the handler.
            _ = shutdown.cancelled(), if !self.connection_scoped => {
                self.begin_engine_route_shutdown().await;
                self.orchestrator_steps(&endpoint).await;
                return Ok(());
            }
        };

        // A signal can arrive while primary registration is in flight. Keep
        // routes closed and tear the endpoint back down rather than briefly
        // accepting administrative calls during shutdown.
        if shutdown.is_cancelled() {
            self.begin_engine_route_shutdown().await;
            set_worker_health(&endpoint, HealthStatus::NotReady);
            if let Err(error) = primary_endpoint.shutdown_checked().await {
                self.teardown_failed("stop primary endpoint", error);
            }
            self.orchestrator_steps(&endpoint).await;
            return Ok(());
        }

        // Administrative routes are registered above, but remain gated until
        // the exact primary discovery instance is callable.
        self.activate_engine_routes().await;

        let rl_endpoint = if let Some(rl_config) = rl_config {
            match crate::rl::serve_endpoint(&endpoint, rl_config, connection_shutdown).await {
                Ok(endpoint) => Some(endpoint),
                Err(error) => {
                    self.begin_engine_route_shutdown().await;
                    set_worker_health(&endpoint, HealthStatus::NotReady);
                    if let Err(shutdown_error) = primary_endpoint.shutdown_checked().await {
                        self.teardown_failed("stop primary endpoint", shutdown_error);
                    }
                    self.orchestrator_steps(&endpoint).await;
                    return Err(err(
                        ErrorType::Backend(BackendError::Unknown),
                        format!("RL endpoint setup: {error}"),
                    ));
                }
            }
        } else {
            None
        };

        // Opening the routes and registering the RL endpoint are both awaits, so
        // a signal can land after the check above. Re-check before publishing a
        // readiness that shutdown has already invalidated.
        if shutdown.is_cancelled() {
            self.begin_engine_route_shutdown().await;
            // Engine routes have been open since `activate_engine_routes`, so a
            // resume control may already have published readiness. Withdraw it
            // here as the serve loop's own teardown does.
            set_worker_health(&endpoint, HealthStatus::NotReady);
            if let Some(rl_endpoint) = rl_endpoint
                && let Err(error) = rl_endpoint.shutdown().await
            {
                self.teardown_failed("stop RL endpoint", error);
            }
            if let Err(error) = primary_endpoint.shutdown_checked().await {
                self.teardown_failed("stop primary endpoint", error);
            }
            self.orchestrator_steps(&endpoint).await;
            return Ok(());
        }

        // First instant the worker is serviceable: every mandatory endpoint is
        // registered, the token is uncancelled, and engine routes are open. The
        // hold taken before registration is what kept the runtime from reporting
        // ready before this point; drop it here, because the write below
        // publishes readiness through the very signal it suppresses.
        drop(readiness_hold);
        if register {
            set_worker_health(&endpoint, HealthStatus::Ready);
        }

        // An engine that reports readiness leaves discovery while it takes no
        // new requests and returns when it does; for an engine that reports
        // none, following returns at once. The future is dropped when the
        // select below ends, before shutdown takes the mutation lock.
        let following = {
            let endpoint = endpoint.clone();
            let lifecycle = self.engine_route_lifecycle.clone();
            let mutation = self.engine_route_mutation.clone();
            let route_shutdown = self.engine_route_shutdown.clone();
            async move {
                follow_engine_readiness(&endpoint, &lifecycle, &mutation, &route_shutdown).await;
                std::future::pending::<()>().await
            }
        };

        let mut completed = false;
        let serve_result = tokio::select! {
            biased;
            result = primary_endpoint.wait_for_exit() => {
                completed = true;
                match result {
                    // Endpoint exited cleanly (e.g. DRT primary token
                    // cancelled it) — run the orchestrator so drain/cleanup
                    // don't race transport teardown.
                    Ok(()) => {
                        tracing::info!(
                            "Endpoint completed gracefully; running shutdown orchestration"
                        );
                        Ok(())
                    }
                    // Serve errored; cleanup_once in run() is the safety net.
                    Err(e) => {
                        Err(err(
                            ErrorType::Backend(BackendError::Unknown),
                            format!("serve: {e}"),
                        ))
                    }
                }
            }
            _ = shutdown.cancelled() => {
                tracing::info!("Received shutdown signal; running graceful orchestration");
                Ok(())
            }
            () = following => unreachable!("following engine readiness never completes"),
        };

        // Cancel accepted Rust route futures, wait for their shared lifecycle
        // guards and any discovery-mutation critical section, then close the
        // routes. No resume callback can re-register after the final unregister.
        self.begin_engine_route_shutdown().await;

        // Symmetric with the ready write: stop advertising ready before the
        // orchestrator drains and unregisters.
        set_worker_health(&endpoint, HealthStatus::NotReady);

        if let Some(rl_endpoint) = rl_endpoint
            && let Err(error) = rl_endpoint.shutdown().await
        {
            self.teardown_failed("stop RL endpoint", error);
        }

        if self.connection_scoped && !completed {
            // Stop admission immediately. The transport may be waiting on
            // streams that only engine cleanup can release.
            let (stopped, ()) = tokio::join!(
                primary_endpoint.shutdown_checked(),
                self.run_engine_shutdown_steps(),
            );
            if let Err(error) = stopped {
                self.teardown_failed("stop primary endpoint", error);
            }
        } else {
            self.orchestrator_steps(&endpoint).await;
        }
        serve_result
    }

    /// Engine-facing shutdown sequence: grace period sleep → drain loop on
    /// `engine.is_quiescent()` → `cleanup_once()`. Each engine step swallows
    /// non-fatal failures so a misbehaving engine can't block the worker
    /// from exiting.
    async fn run_engine_shutdown_steps(&mut self) {
        self.run_engine_shutdown_steps_with_grace(grace_period_secs())
            .await
    }

    /// Same as [`run_engine_shutdown_steps`] but with an explicit grace
    /// period. Lets unit tests assert on call ordering without setting
    /// `DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS` (which is process-global
    /// and would race other parallel tests).
    async fn run_engine_shutdown_steps_with_grace(&mut self, grace: f64) {
        if grace > 0.0 {
            tracing::info!("Grace period {:.2}s before drain", grace);
            tokio::time::sleep(Duration::from_secs_f64(grace)).await;
        }

        let drain_start = std::time::Instant::now();
        self.drain_until_idle_or_deadline().await;
        let drain_elapsed = drain_start.elapsed().as_secs_f64();
        if let Some(lifecycle) = self.lifecycle.as_ref() {
            lifecycle.observe_drain_time(drain_elapsed);
        }

        self.cleanup_once().await;
    }

    /// Hold a prefill worker open until its KV transfers finish, so cleanup
    /// doesn't free GPU memory a decode peer is still pulling.
    ///
    /// Prefill-only: aggregated/decode workers return immediately. Otherwise
    /// poll [`is_quiescent`](LLMEngine::is_quiescent) every
    /// `DRAIN_POLL_INTERVAL_S`, exiting on `Some(true)` or when the budget
    /// expires. Budget = `DYN_PREFILL_DRAIN_TIMEOUT_S` capped at
    /// `graceful_shutdown_timeout - CLEANUP_RESERVE_S`.
    async fn drain_until_idle_or_deadline(&self) {
        if !self.config.disaggregation_mode.is_prefill() {
            return;
        }
        let configured = drain_timeout_secs();
        let cap = (graceful_shutdown_timeout().as_secs_f64() - CLEANUP_RESERVE_S).max(0.0);
        let budget = configured.min(cap);
        let deadline = std::time::Instant::now() + Duration::from_secs_f64(budget);
        let start = std::time::Instant::now();
        let mut last_heartbeat = start;
        let mut announced = false;
        loop {
            match self.engine.is_quiescent().await {
                // Quiescent: in-flight transfers done, safe to exit drain.
                Ok(Some(true)) => {
                    if announced {
                        tracing::info!(
                            "drain: exited (quiescent, elapsed={:.1}s)",
                            start.elapsed().as_secs_f64()
                        );
                    }
                    return;
                }
                // Busy (Some(false)) or no introspection (None): keep polling.
                Ok(Some(false)) | Ok(None) => {}
                Err(e) => {
                    tracing::debug!(error = %e, "is_quiescent raised; treating as not quiescent")
                }
            }
            if !announced {
                // First non-quiescent poll: announce once that we're waiting.
                tracing::info!(
                    "drain: waiting for prefill to quiesce; polling is_quiescent (timeout={:.1}s)",
                    budget
                );
                announced = true;
            }
            if std::time::Instant::now() >= deadline {
                tracing::warn!(
                    "drain: timed out at {:.1}s; proceeding with cleanup",
                    start.elapsed().as_secs_f64()
                );
                return;
            }
            if last_heartbeat.elapsed().as_secs_f64() >= DRAIN_HEARTBEAT_INTERVAL_S {
                tracing::info!(
                    "drain: heartbeat (elapsed={:.1}s)",
                    start.elapsed().as_secs_f64()
                );
                last_heartbeat = std::time::Instant::now();
            }
            tokio::time::sleep(Duration::from_secs_f64(DRAIN_POLL_INTERVAL_S)).await;
        }
    }
}

/// Publish worker readiness on both layers the runtime's health route reads.
///
/// `SystemHealth::get_health_status` consults `use_endpoint_health_status`, then
/// the canary targets, and only falls back to the process-wide status last. The
/// operator renders those two shapes on different containers — worker base
/// containers get `DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS`, failover engine
/// containers have it stripped — so a write to either layer alone is invisible
/// to half the fleet.
///
/// `Ready` goes through `set_endpoint_registered`, which skips the endpoint
/// layer whenever that endpoint owns a canary target. Writing the target
/// `Ready` here instead would report readiness the canary has not yet verified.
fn set_worker_health(endpoint: &dynamo_runtime::component::Endpoint, status: HealthStatus) {
    let system_health = endpoint.drt().system_health();
    let mut system_health = system_health.lock();
    match status {
        HealthStatus::Ready => system_health.set_endpoint_registered(endpoint.name()),
        HealthStatus::NotReady => {
            system_health.set_endpoint_health_status(endpoint.name(), HealthStatus::NotReady)
        }
    }
    system_health.set_health_status(status);
}

/// Drain-budget resolver: `DYN_PREFILL_DRAIN_TIMEOUT_S` with the same
/// validation policy as `grace_period_secs` (invalid → default, negative
/// → 0).
fn drain_timeout_secs() -> f64 {
    match std::env::var(DRAIN_TIMEOUT_ENV) {
        Err(_) => DEFAULT_DRAIN_TIMEOUT_S,
        Ok(s) if s.is_empty() => DEFAULT_DRAIN_TIMEOUT_S,
        Ok(s) => match s.parse::<f64>() {
            Ok(v) if !v.is_finite() => {
                tracing::warn!(
                    "Non-finite {}={:?}; using default {:.1}s",
                    DRAIN_TIMEOUT_ENV,
                    s,
                    DEFAULT_DRAIN_TIMEOUT_S
                );
                DEFAULT_DRAIN_TIMEOUT_S
            }
            Ok(v) if v < 0.0 => {
                tracing::warn!("Negative {}={:?}; clamping to 0", DRAIN_TIMEOUT_ENV, s);
                0.0
            }
            Ok(v) => v,
            Err(_) => {
                tracing::warn!(
                    "Invalid {}={:?}; using default {:.1}s",
                    DRAIN_TIMEOUT_ENV,
                    s,
                    DEFAULT_DRAIN_TIMEOUT_S
                );
                DEFAULT_DRAIN_TIMEOUT_S
            }
        },
    }
}

/// Read the post-signal shutdown deadline from
/// `DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT` (matching `dynamo_runtime::Worker`).
/// On expiry the worker hard-exits with code 911 — same contract as the
/// upstream `worker.execute` flow we bypass. Defaults are imported from
/// `dynamo_runtime::worker` so a default change there propagates here
/// without manual sync.
fn graceful_shutdown_timeout() -> Duration {
    use dynamo_runtime::config::environment_names::worker as env_worker;
    use dynamo_runtime::worker::{
        DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_DEBUG, DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_RELEASE,
    };

    let default = if cfg!(debug_assertions) {
        DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_DEBUG
    } else {
        DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_RELEASE
    };

    let value = std::env::var(env_worker::DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT).ok();
    let secs = graceful_shutdown_timeout_secs(value.as_deref(), default);
    Duration::from_secs(secs)
}

fn graceful_shutdown_timeout_secs(value: Option<&str>, default: u64) -> u64 {
    value
        .and_then(|value| value.parse::<u64>().ok())
        .unwrap_or(default)
}

/// Compose the post-signal shutdown deadline from the drain+cleanup
/// timeout and the grace-period sleep that precedes them.
///
/// The grace sleep is a fixed wait (not a hang risk), so reserving its
/// duration on top of `timeout` ensures the drain loop and
/// `engine.cleanup()` always get the full timeout budget regardless of
/// how the operator configures the grace period. Without this reserve,
/// a grace period equal to the timeout (the debug default — both 5s)
/// consumes the whole budget and the deadline expires before drain or
/// cleanup get scheduled.
fn shutdown_deadline(timeout: Duration, grace_secs: f64) -> Duration {
    let grace = if grace_secs > 0.0 {
        Duration::from_secs_f64(grace_secs)
    } else {
        Duration::ZERO
    };
    timeout.saturating_add(grace)
}

/// Validate that `value` is a JSON object and stamp the canary marker on
/// it. Returns `None` for non-object payloads (logs a warning) so the
/// canary stays disabled rather than being registered with an invalid
/// shape. Operator overrides reach the engine's `generate()` with the
/// marker set so `is_probe(request)` detects them.
fn stamp_canary_marker(mut value: serde_json::Value) -> Option<serde_json::Value> {
    let Some(obj) = value.as_object_mut() else {
        tracing::warn!(
            ?value,
            "health_check_payload override is not a JSON object; canary disabled"
        );
        return None;
    };
    obj.insert(
        crate::engine::HEALTH_CHECK_KEY.to_string(),
        serde_json::Value::Bool(true),
    );
    Some(value)
}

/// Read `DYN_HEALTH_CHECK_PAYLOAD` (JSON object or `@/path/to/file.json`).
/// Returns `None` when the env is unset or the value is invalid; an invalid
/// value logs a warning so it can't silently disable the engine default.
fn load_health_check_payload_from_env() -> Option<serde_json::Value> {
    let raw = std::env::var(HEALTH_CHECK_PAYLOAD_ENV).ok();
    load_health_check_payload(raw.as_deref())
}

fn load_health_check_payload(raw: Option<&str>) -> Option<serde_json::Value> {
    let raw = raw.filter(|s| !s.is_empty())?;
    let parsed: Result<serde_json::Value, _> = if let Some(path) = raw.strip_prefix('@') {
        std::fs::read_to_string(path).map_or_else(
            |e| Err(format!("read {path}: {e}")),
            |s| serde_json::from_str(&s).map_err(|e| e.to_string()),
        )
    } else {
        serde_json::from_str(raw).map_err(|e| e.to_string())
    };
    match parsed {
        Ok(v) if v.is_object() => Some(v),
        Ok(_) => {
            tracing::warn!(
                env = HEALTH_CHECK_PAYLOAD_ENV,
                "value must be a JSON object"
            );
            None
        }
        Err(e) => {
            tracing::warn!(env = HEALTH_CHECK_PAYLOAD_ENV, error = %e, "parse failed");
            None
        }
    }
}

/// Read the grace-period seconds from `DYN_GRACEFUL_SHUTDOWN_GRACE_PERIOD_SECS`,
/// matching the Python helper. Negative values clamp to 0.
fn grace_period_secs() -> f64 {
    let value = std::env::var(GRACE_PERIOD_ENV).ok();
    grace_period_secs_from(value.as_deref())
}

fn grace_period_secs_from(value: Option<&str>) -> f64 {
    match value {
        Some(s) if !s.is_empty() => match s.parse::<f64>() {
            Ok(v) if v >= 0.0 => v,
            Ok(_) => 0.0,
            Err(_) => {
                tracing::warn!(
                    "Invalid {}={:?}; using default {}",
                    GRACE_PERIOD_ENV,
                    s,
                    DEFAULT_GRACE_PERIOD_SECS
                );
                DEFAULT_GRACE_PERIOD_SECS
            }
        },
        _ => DEFAULT_GRACE_PERIOD_SECS,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EngineControlPolicy {
    Direct,
    UnregisterBefore,
    RegisterAfter,
}

fn engine_control_policy(control: &str) -> EngineControlPolicy {
    // This policy only governs discovery (un)registration ordering. Draining
    // in-flight work before memory is freed is delegated to each backend's
    // pause controller. The UnregisterBefore step here is an additional guard
    // that stops new routing, not the drain itself.
    match control {
        // Pause controls make the engine unsafe for new requests, so remove
        // the endpoint before they mutate engine state. Resume controls make
        // the engine serving-safe again, so advertise it only after success.
        "pause_generation" | "sleep" | "release_memory_occupation" => {
            EngineControlPolicy::UnregisterBefore
        }
        "resume_generation" | "wake_up" | "resume_memory_occupation" => {
            EngineControlPolicy::RegisterAfter
        }
        _ => EngineControlPolicy::Direct,
    }
}

fn control_response_is_error(value: &serde_json::Value) -> bool {
    value
        .get("status")
        .and_then(|v| v.as_str())
        .is_some_and(|status| status.eq_ignore_ascii_case("error"))
        || value
            .get("success")
            .and_then(|v| v.as_bool())
            .is_some_and(|success| !success)
}

fn control_response_allows_registration(value: &serde_json::Value) -> bool {
    !control_response_is_error(value)
        && !value
            .get("is_sleeping")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
}

fn control_error_response(message: impl Into<String>) -> serde_json::Value {
    serde_json::json!({"status": "error", "message": message.into()})
}

fn engine_route_lifecycle_error(lifecycle: EngineRouteLifecycle) -> serde_json::Value {
    let state = match lifecycle {
        EngineRouteLifecycle::Starting => "starting",
        EngineRouteLifecycle::Running => "running",
        EngineRouteLifecycle::ShuttingDown => "shutting down",
    };
    control_error_response(format!(
        "engine administrative routes are unavailable while the worker is {state}"
    ))
}

fn engine_route_unavailable_response(
    lifecycle: EngineRouteLifecycle,
    shutdown: &CancellationToken,
) -> Option<serde_json::Value> {
    let lifecycle = if shutdown.is_cancelled() {
        EngineRouteLifecycle::ShuttingDown
    } else {
        lifecycle
    };
    (lifecycle != EngineRouteLifecycle::Running).then(|| engine_route_lifecycle_error(lifecycle))
}

async fn acquire_engine_route_guard(
    route_lifecycle: Arc<tokio::sync::RwLock<EngineRouteLifecycle>>,
    route_shutdown: &CancellationToken,
) -> Result<tokio::sync::OwnedRwLockReadGuard<EngineRouteLifecycle>, serde_json::Value> {
    let lifecycle = tokio::select! {
        biased;
        _ = route_shutdown.cancelled() => {
            return Err(engine_route_lifecycle_error(EngineRouteLifecycle::ShuttingDown));
        }
        lifecycle = route_lifecycle.read_owned() => lifecycle,
    };
    if let Some(response) = engine_route_unavailable_response(*lifecycle, route_shutdown) {
        Err(response)
    } else {
        Ok(lifecycle)
    }
}

fn control_request_body_error(body: &serde_json::Value) -> Option<serde_json::Value> {
    if body.is_object() {
        None
    } else {
        Some(control_error_response(
            "engine control request body must be a JSON object",
        ))
    }
}

fn update_request_body_error(body: &serde_json::Value) -> Option<serde_json::Value> {
    if body.is_object() {
        None
    } else {
        Some(control_error_response(
            "engine update request body must be a JSON object",
        ))
    }
}

#[derive(serde::Deserialize)]
struct ModelTaintUpdateRequest {
    taints: Vec<String>,
}

fn parse_model_taint_update_request(body: serde_json::Value) -> anyhow::Result<HashSet<String>> {
    if !body.is_object() {
        anyhow::bail!("request body must be a JSON object");
    }

    let request: ModelTaintUpdateRequest = serde_json::from_value(body)
        .map_err(|_| anyhow::anyhow!("'taints' must be a JSON array of strings"))?;
    if let Some(reserved) = request
        .taints
        .iter()
        .find(|taint| taint.starts_with(TOPOLOGY_TAINT_PREFIX))
    {
        anyhow::bail!("taint '{reserved}' uses reserved prefix '{TOPOLOGY_TAINT_PREFIX}'");
    }

    Ok(request.taints.into_iter().collect())
}

fn model_taint_update_callback(
    endpoint: dynamo_runtime::component::Endpoint,
    route_lifecycle: Arc<tokio::sync::RwLock<EngineRouteLifecycle>>,
    route_shutdown: CancellationToken,
) -> EngineRouteCallback {
    Arc::new(move |body| {
        let endpoint = endpoint.clone();
        let route_lifecycle = route_lifecycle.clone();
        let route_shutdown = route_shutdown.clone();
        Box::pin(async move {
            let taints = parse_model_taint_update_request(body)?;
            let _lifecycle =
                match acquire_engine_route_guard(route_lifecycle, &route_shutdown).await {
                    Ok(lifecycle) => lifecycle,
                    Err(response) => return Ok(response),
                };
            tokio::select! {
                biased;
                _ = route_shutdown.cancelled() => {
                    return Ok(engine_route_lifecycle_error(EngineRouteLifecycle::ShuttingDown));
                }
                result = update_model_taints(&endpoint, taints.clone()) => result?,
            }

            let mut response_taints: Vec<_> = taints.into_iter().collect();
            response_taints.sort();
            Ok(serde_json::json!({
                "status": "ok",
                "taints": response_taints,
            }))
        })
    })
}

fn engine_control_callback(control_name: String, engine: EngineKind) -> EngineRouteCallback {
    Arc::new(move |body| {
        let engine = engine.clone();
        let control_name = control_name.clone();
        Box::pin(async move {
            engine
                .engine_control(control_name, body)
                .await
                .map_err(|e| anyhow::anyhow!(e.to_string()))
        })
    })
}

fn engine_update_callback(
    update_name: String,
    engine: EngineKind,
    route_lifecycle: Arc<tokio::sync::RwLock<EngineRouteLifecycle>>,
    route_shutdown: CancellationToken,
) -> EngineRouteCallback {
    Arc::new(move |body| {
        let engine = engine.clone();
        let update_name = update_name.clone();
        let route_lifecycle = route_lifecycle.clone();
        let route_shutdown = route_shutdown.clone();
        Box::pin(async move {
            if let Some(response) = update_request_body_error(&body) {
                return Ok(response);
            }
            let _lifecycle =
                match acquire_engine_route_guard(route_lifecycle, &route_shutdown).await {
                    Ok(lifecycle) => lifecycle,
                    Err(response) => return Ok(response),
                };
            tokio::select! {
                biased;
                _ = route_shutdown.cancelled() => {
                    Ok(engine_route_lifecycle_error(EngineRouteLifecycle::ShuttingDown))
                }
                result = engine.engine_update(update_name, body) => {
                    result.map_err(|e| anyhow::anyhow!(e.to_string()))
                }
            }
        })
    })
}

fn wrap_engine_control_callback(
    control_name: String,
    callback: EngineRouteCallback,
    engine: EngineKind,
    endpoint: dynamo_runtime::component::Endpoint,
    route_lifecycle: Arc<tokio::sync::RwLock<EngineRouteLifecycle>>,
    route_mutation: Arc<tokio::sync::Mutex<Withdrawal>>,
    route_shutdown: CancellationToken,
) -> EngineRouteCallback {
    let policy = engine_control_policy(&control_name);
    Arc::new(move |body| {
        let callback = callback.clone();
        let engine = engine.clone();
        let endpoint = endpoint.clone();
        let control_name = control_name.clone();
        let route_lifecycle = route_lifecycle.clone();
        let route_mutation = route_mutation.clone();
        let route_shutdown = route_shutdown.clone();
        Box::pin(async move {
            if let Some(response) = control_request_body_error(&body) {
                return Ok(response);
            }
            if let Err(error) = engine.validate_engine_control(&control_name, &body) {
                return Ok(control_error_response(error.to_string()));
            }

            match policy {
                EngineControlPolicy::Direct => {
                    let _lifecycle =
                        match acquire_engine_route_guard(route_lifecycle, &route_shutdown).await {
                            Ok(lifecycle) => lifecycle,
                            Err(response) => return Ok(response),
                        };
                    tokio::select! {
                        biased;
                        _ = route_shutdown.cancelled() => {
                            Ok(engine_route_lifecycle_error(EngineRouteLifecycle::ShuttingDown))
                        }
                        result = callback(body) => result,
                    }
                }
                EngineControlPolicy::UnregisterBefore => {
                    let mut withdrawal = tokio::select! {
                        biased;
                        _ = route_shutdown.cancelled() => {
                            return Ok(engine_route_lifecycle_error(EngineRouteLifecycle::ShuttingDown));
                        }
                        mutation = route_mutation.lock() => mutation,
                    };
                    let _lifecycle =
                        match acquire_engine_route_guard(route_lifecycle, &route_shutdown).await {
                            Ok(lifecycle) => lifecycle,
                            Err(response) => return Ok(response),
                        };
                    // Withdraw before the engine call. An endpoint already out
                    // of discovery (an earlier pause, or the engine's
                    // readiness) needs no call. The hold is recorded only once
                    // discovery matches, so a pause that fails, or is dropped
                    // because its client went away, leaves no hold behind.
                    match reconcile_discovery(
                        &mut withdrawal,
                        ReconcileFor::Pause,
                        &endpoint,
                        &route_shutdown,
                    )
                    .await
                    {
                        Reconciled::Unchanged | Reconciled::Changed { .. } => {}
                        Reconciled::Failed { error, .. } => {
                            return Ok(control_error_response(format!(
                                "failed to unregister endpoint before /engine/control/{control_name}: {error}"
                            )));
                        }
                        Reconciled::ShuttingDown => {
                            return Ok(engine_route_lifecycle_error(
                                EngineRouteLifecycle::ShuttingDown,
                            ));
                        }
                    }
                    withdrawal.by_control = true;
                    // Out of discovery, so no longer routable. Whether the
                    // control itself then succeeds or fails, the endpoint is
                    // left unregistered until a resume control returns it.
                    set_worker_health(&endpoint, HealthStatus::NotReady);

                    let callback_result = tokio::select! {
                        biased;
                        _ = route_shutdown.cancelled() => {
                            return Ok(engine_route_lifecycle_error(EngineRouteLifecycle::ShuttingDown));
                        }
                        result = callback(body) => result,
                    };
                    match callback_result {
                        Ok(response) => {
                            if control_response_is_error(&response) {
                                tracing::warn!(
                                    control = %control_name,
                                    "engine control returned an error after endpoint unregister; leaving endpoint unregistered"
                                );
                            }
                            Ok(response)
                        }
                        Err(e) => {
                            tracing::warn!(
                                control = %control_name,
                                error = %e,
                                "engine control callback failed after endpoint unregister; leaving endpoint unregistered"
                            );
                            Err(e)
                        }
                    }
                }
                EngineControlPolicy::RegisterAfter => {
                    let mut withdrawal = tokio::select! {
                        biased;
                        _ = route_shutdown.cancelled() => {
                            return Ok(engine_route_lifecycle_error(EngineRouteLifecycle::ShuttingDown));
                        }
                        mutation = route_mutation.lock() => mutation,
                    };
                    let _lifecycle =
                        match acquire_engine_route_guard(route_lifecycle, &route_shutdown).await {
                            Ok(lifecycle) => lifecycle,
                            Err(response) => return Ok(response),
                        };
                    let response = tokio::select! {
                        biased;
                        _ = route_shutdown.cancelled() => {
                            return Ok(engine_route_lifecycle_error(EngineRouteLifecycle::ShuttingDown));
                        }
                        result = callback(body) => result?,
                    };
                    if !control_response_allows_registration(&response) {
                        if !control_response_is_error(&response) {
                            tracing::info!(
                                control = %control_name,
                                "engine control completed but the engine is not serving-ready; leaving endpoint unregistered"
                            );
                        }
                        return Ok(response);
                    }
                    // The engine call succeeded and allows registration, so
                    // this control's hold is over, whatever discovery does
                    // next. Clearing it before the discovery call lets the
                    // follower register the endpoint if that call fails or
                    // this control is dropped.
                    withdrawal.by_control = false;
                    // Registers only if the engine's live readiness says it
                    // takes new requests. vLLM answers a resume before its
                    // readiness turns SERVING again; following readiness
                    // registers the endpoint then.
                    match reconcile_discovery(
                        &mut withdrawal,
                        ReconcileFor::Resume,
                        &endpoint,
                        &route_shutdown,
                    )
                    .await
                    {
                        Reconciled::Changed { registered: true } => Ok(response),
                        Reconciled::Unchanged | Reconciled::Changed { registered: false } => {
                            tracing::debug!(
                                control = %control_name,
                                "registration deferred until the engine reports readiness"
                            );
                            Ok(response)
                        }
                        Reconciled::Failed {
                            register: true,
                            error,
                        } => {
                            // The engine is serving-safe but absent from
                            // discovery. An engine that reports readiness has
                            // its follower retry at once. Retrying the control
                            // also re-registers without repeating the wake or
                            // resume work (the controller short-circuits
                            // "already awake/resumed").
                            Ok(control_error_response(format!(
                                "engine resumed but re-registration failed after /engine/control/{control_name}: {error}; retry /engine/control/{control_name} to rejoin discovery"
                            )))
                        }
                        Reconciled::Failed {
                            register: false,
                            error,
                        } => {
                            // Readiness turned false before the follower
                            // withdrew the endpoint, and withdrawing it here
                            // failed. The control itself succeeded; the
                            // follower retries at once.
                            tracing::warn!(
                                control = %control_name,
                                %error,
                                "could not withdraw an endpoint whose engine takes no new requests; following readiness retries"
                            );
                            Ok(response)
                        }
                        Reconciled::ShuttingDown => Ok(engine_route_lifecycle_error(
                            EngineRouteLifecycle::ShuttingDown,
                        )),
                    }
                }
            }
        })
    })
}

/// Who asks [`reconcile_discovery`] for a change, which sets what discovery
/// should hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReconcileFor {
    /// Following readiness: [`Withdrawal::should_be_registered`].
    Readiness,
    /// A pause or sleep control, before its engine call: out of discovery.
    /// The control records its hold only once discovery matches.
    Pause,
    /// A resume or wake control whose engine call cleared its hold:
    /// [`Withdrawal::should_be_registered`]. An endpoint that belongs in
    /// discovery is registered again even when it should already be there,
    /// which repairs an entry that discovery lost; registering is
    /// create-if-absent on every store.
    Resume,
}

/// What one [`reconcile_discovery`] did.
#[must_use]
enum Reconciled {
    /// Discovery was known to match; nothing was called.
    Unchanged,
    /// One register (`registered: true`) or unregister call succeeded;
    /// `is_registered` and worker health now match it.
    Changed { registered: bool },
    /// The call failed. `is_registered` is unknown, so the next reconcile
    /// makes the call again; worker health is as before.
    Failed {
        register: bool,
        error: anyhow::Error,
    },
    /// Engine routes are shutting down; nothing more is called. A call cut
    /// short leaves `is_registered` unknown.
    ShuttingDown,
}

/// Make discovery hold what `why` asks for, with at most one register or
/// unregister call, which shutdown cancels. The caller holds the discovery
/// lock, so the decision reads the engine's live readiness and no other
/// change runs meanwhile. Until the call succeeds, `is_registered` is
/// unknown: a call can fail after it took effect, and a control's future is
/// dropped mid-call when its HTTP client disconnects. So a control asks the
/// readiness follower for a pass before it calls; that pass makes the call
/// again if the control did not finish it.
async fn reconcile_discovery(
    withdrawal: &mut Withdrawal,
    why: ReconcileFor,
    endpoint: &dynamo_runtime::component::Endpoint,
    route_shutdown: &CancellationToken,
) -> Reconciled {
    let register = why != ReconcileFor::Pause && withdrawal.should_be_registered();
    let register_again = why == ReconcileFor::Resume && register;
    if withdrawal.is_registered == Some(register) && !register_again {
        return Reconciled::Unchanged;
    }
    withdrawal.is_registered = None;
    if why != ReconcileFor::Readiness {
        // Wakes the follower, or leaves it one permit; its pass waits for
        // this lock.
        withdrawal.retry.notify_one();
    }
    #[cfg(test)]
    let gate = withdrawal.discovery_gate.clone();
    let change = async {
        #[cfg(test)]
        let after_call = match &gate {
            Some(gate) => gate.before_call(register).await?,
            None => None,
        };
        if register {
            endpoint.register_endpoint_instance().await?;
        } else {
            endpoint.unregister_endpoint_instance().await?;
        }
        #[cfg(test)]
        DiscoveryGate::after_call(after_call).await?;
        anyhow::Ok(())
    };
    let result = tokio::select! {
        biased;
        _ = route_shutdown.cancelled() => return Reconciled::ShuttingDown,
        result = change => result,
    };
    match result {
        Ok(()) => {
            withdrawal.is_registered = Some(register);
            let health = if register {
                HealthStatus::Ready
            } else {
                HealthStatus::NotReady
            };
            set_worker_health(endpoint, health);
            Reconciled::Changed {
                registered: register,
            }
        }
        Err(error) => Reconciled::Failed { register, error },
    }
}

/// Keep discovery true to the engine's readiness while engine routes run:
/// withdraw the serving endpoint while the engine takes no new requests and
/// register it again when it does, unless a pause or sleep control holds it
/// out. Requests already accepted keep running. Every decision is made by
/// [`reconcile_discovery`] under the discovery lock, on the live value. A
/// call that failed, or whose outcome is unknown, is made again every
/// [`READINESS_RETRY_INTERVAL`], or at once when a control asks. The first
/// pass also sets worker health from what discovery holds, because a control
/// may have changed discovery before the start-up health write. Returns once
/// engine routes shut down, at once for an engine that reports no readiness,
/// or when the engine drops its sender and the last call succeeded; a call
/// that failed is retried first, with the last value in force. Discovery
/// then stays as it is.
async fn follow_engine_readiness(
    endpoint: &dynamo_runtime::component::Endpoint,
    route_lifecycle: &Arc<tokio::sync::RwLock<EngineRouteLifecycle>>,
    route_mutation: &tokio::sync::Mutex<Withdrawal>,
    route_shutdown: &CancellationToken,
) {
    let (mut readiness, retry) = {
        let withdrawal = tokio::select! {
            biased;
            _ = route_shutdown.cancelled() => return,
            withdrawal = route_mutation.lock() => withdrawal,
        };
        let Some(readiness) = withdrawal.readiness.clone() else {
            return;
        };
        (readiness, withdrawal.retry.clone())
    };
    tracing::info!("Following engine readiness");
    let mut first_pass = true;
    // The engine dropped its sender: the last value stays in force.
    let mut sender_gone = false;
    loop {
        if !sender_gone {
            // Every value sent so far is seen by the pass below, which reads
            // the live value under the lock; a value sent after this line
            // wakes `changed()` for another pass.
            readiness.mark_unchanged();
        }
        let failed = match reconcile_engine_readiness(
            endpoint,
            route_lifecycle,
            route_mutation,
            route_shutdown,
            first_pass,
        )
        .await
        {
            Reconciled::ShuttingDown => return,
            Reconciled::Failed { .. } => true,
            Reconciled::Unchanged | Reconciled::Changed { .. } => false,
        };
        first_pass = false;
        if sender_gone && !failed {
            // No value can change any more, and discovery matches the last
            // one: stop, and leave discovery as it is.
            return;
        }
        loop {
            let pass = tokio::select! {
                biased;
                _ = route_shutdown.cancelled() => return,
                changed = readiness.changed(), if !sender_gone => match changed {
                    Ok(()) => true,
                    // Every value was seen and the last call succeeded.
                    Err(_) if !failed => return,
                    // Keep retrying the failed call on its schedule.
                    Err(_) => {
                        sender_gone = true;
                        false
                    }
                },
                () = retry.notified() => true,
                () = tokio::time::sleep(READINESS_RETRY_INTERVAL), if failed => true,
            };
            if pass {
                break;
            }
        }
    }
}

/// One pass of following engine readiness: reconcile discovery under the
/// discovery lock, and log what changed. On the first pass, when nothing
/// changes, it also sets worker health from what discovery holds.
async fn reconcile_engine_readiness(
    endpoint: &dynamo_runtime::component::Endpoint,
    route_lifecycle: &Arc<tokio::sync::RwLock<EngineRouteLifecycle>>,
    route_mutation: &tokio::sync::Mutex<Withdrawal>,
    route_shutdown: &CancellationToken,
    first_pass: bool,
) -> Reconciled {
    let mut withdrawal = tokio::select! {
        biased;
        _ = route_shutdown.cancelled() => return Reconciled::ShuttingDown,
        withdrawal = route_mutation.lock() => withdrawal,
    };
    // Following starts only once the routes are open, so closed routes mean
    // shutdown began.
    let Ok(_lifecycle) = acquire_engine_route_guard(route_lifecycle.clone(), route_shutdown).await
    else {
        return Reconciled::ShuttingDown;
    };
    let reconciled = reconcile_discovery(
        &mut withdrawal,
        ReconcileFor::Readiness,
        endpoint,
        route_shutdown,
    )
    .await;
    match &reconciled {
        Reconciled::Changed { registered: true } => {
            tracing::info!("Engine takes new requests again; endpoint registered");
        }
        Reconciled::Changed { registered: false } => {
            tracing::info!(
                "Engine takes no new requests; endpoint withdrawn, finishing accepted requests"
            );
        }
        Reconciled::Failed { register, error } => {
            tracing::warn!(
                %error,
                ready = *register,
                "Could not follow engine readiness in discovery; retrying"
            );
        }
        Reconciled::Unchanged => {
            // A control that ran between the routes opening and the start-up
            // health write may have withdrawn the endpoint; that write then
            // said Ready. Following starts after that write, so this one
            // comes last.
            if first_pass && let Some(registered) = withdrawal.is_registered {
                let health = if registered {
                    HealthStatus::Ready
                } else {
                    HealthStatus::NotReady
                };
                set_worker_health(endpoint, health);
            }
        }
        Reconciled::ShuttingDown => {}
    }
    reconciled
}

/// Convenience shorthand for `DynamoError::builder().error_type(..).message(..).build()`.
fn err(error_type: ErrorType, message: impl Into<String>) -> DynamoError {
    DynamoError::builder()
        .error_type(error_type)
        .message(message)
        .build()
}

/// Resolve the public-facing served-model name.
///
/// Priority: `WorkerConfig.served_model_name` (operator CLI override) →
/// `EngineConfig.served_model_name` (engine's preferred advertise-as name).
/// Returns `None` if neither is set; callers fall back to
/// `EngineConfig.model`.
fn resolve_served_name(config: &WorkerConfig, engine_config: &EngineConfig) -> Option<String> {
    config
        .served_model_name
        .clone()
        .or_else(|| engine_config.served_model_name.clone())
}

/// Pick the `ModelType` to register with based on the worker's disaggregation
/// role. The prefill role is carried by `worker_type`; prefill workers expose
/// no OpenAI surface. They register the legacy `ModelType::Prefill` *marker*
/// bit (not a surface) so an OLD frontend, which detects prefill via that bit,
/// still routes disaggregated traffic during the cross-version rollout. A new
/// frontend ignores it and dispatches off `worker_type`.
///
/// Encode workers also expose no public OpenAI surface — they are reached
/// through encoder routing, not the frontend's public serving surface. They
/// register surface-less
/// (`ModelType::empty()`) so the discovery watcher registers them for
/// serving-readiness only and hides them from `/v1/models`; the role is
/// carried by `WorkerType::Encode`.
///
/// Everything else falls back to the parsed `endpoint_types`.
pub(crate) fn resolve_model_type(config: &WorkerConfig) -> Result<ModelType, DynamoError> {
    if config.disaggregation_mode.is_prefill() {
        return Ok(ModelType::Prefill);
    }
    if config.disaggregation_mode.is_encode() {
        return Ok(ModelType::empty());
    }
    parse_endpoint_types(&config.endpoint_types)
}

/// Derive the topology-readiness fields (`worker_type`, `needs`) for the
/// worker's disaggregation role. Prefill workers need a Decode peer, Decode
/// workers need a Prefill peer, Aggregated workers stand alone, and Encode
/// workers need either a Prefill+Decode pair or a single Aggregated peer.
///
/// `route_to_encoder` extends the `needs` of `Prefill`/`Aggregated` to
/// also require an `Encode` peer. Invalid combinations (`Decode` or
/// `Encode` with `route_to_encoder=true`) are rejected upstream in
/// `validate_route_to_encoder`; this function trusts that gate and only
/// applies the flag when it is meaningful.
pub(crate) fn resolve_worker_type_and_needs(
    config: &WorkerConfig,
) -> (WorkerType, Vec<Vec<WorkerType>>) {
    match config.disaggregation_mode {
        DisaggregationMode::Prefill => {
            let inner = if config.route_to_encoder {
                vec![WorkerType::Decode, WorkerType::Encode]
            } else {
                vec![WorkerType::Decode]
            };
            (WorkerType::Prefill, vec![inner])
        }
        DisaggregationMode::Decode => (WorkerType::Decode, vec![vec![WorkerType::Prefill]]),
        DisaggregationMode::Aggregated => {
            let needs = if config.route_to_encoder {
                vec![vec![WorkerType::Encode]]
            } else {
                Vec::new()
            };
            (WorkerType::Aggregated, needs)
        }
        DisaggregationMode::Encode => (
            WorkerType::Encode,
            vec![
                vec![WorkerType::Prefill, WorkerType::Decode],
                vec![WorkerType::Aggregated],
            ],
        ),
    }
}

/// Validate that `route_to_encoder` is meaningful for the worker's
/// disaggregation role. Setting the flag on `Decode` or `Encode` is a
/// configuration bug: Decode reads KV cache from a Prefill peer and never
/// sees the encoder output (the dependency is transitive through Prefill),
/// while Encode is the producer of the encoder result and has nothing
/// upstream to route to.
fn validate_route_to_encoder(config: &WorkerConfig) -> Result<(), DynamoError> {
    if !config.route_to_encoder {
        return Ok(());
    }
    match config.disaggregation_mode {
        DisaggregationMode::Aggregated | DisaggregationMode::Prefill => Ok(()),
        DisaggregationMode::Decode | DisaggregationMode::Encode => Err(err(
            ErrorType::Backend(BackendError::InvalidArgument),
            format!(
                "--route-to-encoder is meaningful only for --disaggregation-mode \
                 agg|prefill; got '{}'. Decode workers consume KV cache from a \
                 Prefill peer (encoder dependency propagates transitively through \
                 Prefill); Encode workers are the producer of the encoder result.",
                config.disaggregation_mode
            ),
        )),
    }
}

fn parse_endpoint_types(s: &str) -> Result<ModelType, DynamoError> {
    let mut out = ModelType::empty();
    let mut any = false;
    for raw in s.split(',') {
        let t = raw.trim().to_ascii_lowercase();
        if t.is_empty() {
            continue;
        }
        let flag = match t.as_str() {
            "chat" => ModelType::Chat,
            "completions" => ModelType::Completions,
            "embedding" | "embeddings" => ModelType::Embedding,
            "classify" => ModelType::Classify,
            "tensor" => ModelType::TensorBased,
            // The prefill role is declared via `worker_type` (driven by the
            // disaggregation mode), not as an endpoint type. Reject
            // "prefill" here — it never made sense as one.
            // Raw media-generation modalities (served by a RawEngine).
            "images" | "image" => ModelType::Images,
            "videos" | "video" => ModelType::Videos,
            "audios" | "audio" => ModelType::Audios,
            other => {
                return Err(err(
                    ErrorType::Backend(BackendError::InvalidArgument),
                    format!("unknown endpoint type '{other}'"),
                ));
            }
        };
        out |= flag;
        any = true;
    }
    if !any {
        return Err(err(
            ErrorType::Backend(BackendError::InvalidArgument),
            "endpoint_types cannot be empty",
        ));
    }
    Ok(out)
}

/// An [`LLMEngine`] takes tokens: `model_input` must be `Tokens`.
pub(crate) fn validate_llm_model_input(model_input: ModelInput) -> Result<(), DynamoError> {
    if model_input == ModelInput::Tokens {
        return Ok(());
    }
    Err(err(
        ErrorType::Backend(BackendError::InvalidArgument),
        format!(
            "LLMEngine (token pipeline) requires ModelInput::Tokens; got '{}'. \
             Use a RawEngine for ModelInput::Text / Tensor.",
            model_input.as_str()
        ),
    ))
}

/// Check `model_input` matches the engine modality: [`LLMEngine`] needs
/// `Tokens`; [`RawEngine`] needs `Text`/`Tensor` (no tokenizer stage).
fn validate_model_input(model_input: ModelInput, engine: &EngineKind) -> Result<(), DynamoError> {
    match engine {
        EngineKind::Llm(_) => validate_llm_model_input(model_input),
        EngineKind::Raw(_) => {
            if model_input == ModelInput::Tokens {
                Err(err(
                    ErrorType::Backend(BackendError::InvalidArgument),
                    "RawEngine (raw media pipeline) requires ModelInput::Text or ::Tensor; \
                     got 'tokens'. Use an LLMEngine for the token pipeline."
                        .to_string(),
                ))
            } else {
                Ok(())
            }
        }
        EngineKind::Action(_) => Err(action_engine_in_worker()),
    }
}

fn action_engine_in_worker() -> DynamoError {
    err(
        ErrorType::Backend(BackendError::InvalidArgument),
        "an ActionEngine is served in direct mode only, not by a Worker".to_string(),
    )
}

pub(crate) async fn build_local_model(
    config: &WorkerConfig,
    engine_config: &EngineConfig,
    name_only: bool,
    tensor_model_config: Option<dynamo_model_card::tensor_model::TensorModelConfig>,
) -> Result<LocalModel, DynamoError> {
    let served_name = resolve_served_name(config, engine_config)
        .or_else(|| Some(engine_config.model.clone()))
        .filter(|s| !s.is_empty());

    // Use the same effective setting for publisher setup and model metadata.
    let enable_local_indexer = config.effective_enable_local_indexer();

    // None for raw engines → all-`None` fields → no KV/DP/bootstrap hints.
    let llm = engine_config.llm.clone().unwrap_or_default();

    // Publish the disaggregated bootstrap endpoint when the engine
    // returned one. Only meaningful for prefill workers — decode/agg
    // engines leave both fields `None`. The frontend's `PrefillRouter`
    // reads this from `model_manager.prefill_worker_info(...)` to
    // take its optimised "Bootstrap path" (route decode concurrent with
    // prefill instead of waiting for prefill to drain).
    let disaggregated_endpoint = match (&llm.bootstrap_host, llm.bootstrap_port) {
        (Some(host), Some(port)) => {
            tracing::info!(
                bootstrap_host = %host,
                bootstrap_port = port,
                "Publishing disaggregated_endpoint for prefill worker"
            );
            Some(DisaggregatedEndpoint {
                bootstrap_host: Some(host.clone()),
                bootstrap_port: Some(port),
            })
        }
        _ => None,
    };

    let mut runtime_data = engine_config.runtime_data.clone();
    if config.route_to_encoder {
        runtime_data.insert(
            "encoder_result_handoff".to_string(),
            serde_json::Value::Bool(true),
        );
    }
    if let Some(default_thinking_mode) = config.default_thinking_mode.as_deref() {
        runtime_data.insert(
            "default_thinking_mode".to_string(),
            serde_json::json!(default_thinking_mode),
        );
    }

    let mut rt_cfg = ModelRuntimeConfig {
        context_length: llm.context_length,
        total_kv_blocks: llm.total_kv_blocks,
        max_num_seqs: llm.max_num_seqs,
        max_num_batched_tokens: llm.max_num_batched_tokens,
        max_gpu_lora_count: llm.max_gpu_lora_count,
        data_parallel_size: llm.data_parallel_size.unwrap_or(1),
        data_parallel_start_rank: llm.data_parallel_start_rank.unwrap_or(0),
        enable_eagle: llm.enable_eagle,
        tool_call_parser: config.tool_call_parser.clone(),
        reasoning_parser: config.reasoning_parser.clone(),
        exclude_tools_when_tool_choice_none: config.exclude_tools_when_tool_choice_none,
        structural_tag: config.structural_tag.clone(),
        enable_local_indexer,
        kv_state_endpoint: config.kv_state_endpoint.clone(),
        disaggregated_endpoint,
        runtime_data,
        ..ModelRuntimeConfig::default()
    };

    crate::topology::apply_topology_config(&mut rt_cfg).await?;

    let mut builder = LocalModelBuilder::default();
    builder
        .model_name(served_name)
        .model_aliases(engine_config.model_aliases.clone())
        .kv_cache_block_size(llm.kv_cache_block_size)
        .custom_template_path(config.custom_jinja_template.clone())
        .media_decoder(config.media_decoder.clone())
        .media_fetcher(config.media_fetcher.clone())
        .tensor_model_config(tensor_model_config)
        .runtime_config(rt_cfg);

    // Resolve model_name to a local path. Empty string or a raw media engine
    // (`name_only`) → name-only card (no tokenizer/template): raw models carry
    // no LLM artifacts to fetch and load themselves (cf. the legacy
    // diffusion path's `ModelDeploymentCard::with_name_only()`).
    if !config.model_name.is_empty() && !name_only {
        let source = config.model_name.clone();
        let local_path = if std::fs::exists(&source).map_err(|e| {
            err(
                ErrorType::Backend(BackendError::InvalidArgument),
                format!("model path: {e}"),
            )
        })? {
            PathBuf::from(&source)
        } else {
            // Skip weights: the engine loaded them in start(); the card needs only metadata.
            LocalModel::fetch(&source, true).await.map_err(|e| {
                err(
                    ErrorType::Backend(BackendError::CannotConnect),
                    format!("fetch '{source}': {e}"),
                )
            })?
        };
        builder.model_path(local_path);
        builder.source_path(PathBuf::from(source));
    }

    builder.build().await.map_err(|e| {
        err(
            ErrorType::Backend(BackendError::Unknown),
            format!("build local model: {e}"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_taint_update_request_deserializes_and_deduplicates() {
        let taints = parse_model_taint_update_request(serde_json::json!({
            "taints": ["capacity/fast", "capacity/fast", "region/west"]
        }))
        .unwrap();

        assert_eq!(
            taints,
            HashSet::from(["capacity/fast".to_string(), "region/west".to_string(),])
        );
    }

    #[test]
    fn model_taint_update_request_rejects_invalid_payloads() {
        let cases = [
            (serde_json::json!([]), "request body must be a JSON object"),
            (
                serde_json::json!({}),
                "'taints' must be a JSON array of strings",
            ),
            (
                serde_json::json!({"taints": "fast"}),
                "'taints' must be a JSON array of strings",
            ),
            (
                serde_json::json!({"taints": [1]}),
                "'taints' must be a JSON array of strings",
            ),
        ];

        for (body, expected) in cases {
            let error = parse_model_taint_update_request(body).unwrap_err();
            assert_eq!(error.to_string(), expected);
        }
    }

    #[test]
    fn model_taint_update_request_rejects_reserved_topology_taints() {
        let error = parse_model_taint_update_request(serde_json::json!({
            "taints": ["dynamo.topology/zone=west"]
        }))
        .unwrap_err();

        assert_eq!(
            error.to_string(),
            "taint 'dynamo.topology/zone=west' uses reserved prefix 'dynamo.topology/'"
        );
    }

    fn error_type_of(result: Result<ModelType, DynamoError>) -> ErrorType {
        result.unwrap_err().error_type()
    }

    #[test]
    fn parse_endpoint_types_happy_path() {
        let got = parse_endpoint_types("chat,completions").unwrap();
        assert_eq!(got, ModelType::Chat | ModelType::Completions);
    }

    #[test]
    fn parse_endpoint_types_single() {
        assert_eq!(parse_endpoint_types("chat").unwrap(), ModelType::Chat);
        assert_eq!(
            parse_endpoint_types("completions").unwrap(),
            ModelType::Completions
        );
        assert_eq!(
            parse_endpoint_types("classify").unwrap(),
            ModelType::Classify
        );
        assert_eq!(
            parse_endpoint_types("embedding").unwrap(),
            ModelType::Embedding
        );
    }

    #[test]
    fn parse_endpoint_types_trims_and_lowercases() {
        let got = parse_endpoint_types("  Chat , COMPLETIONS  ").unwrap();
        assert_eq!(got, ModelType::Chat | ModelType::Completions);
    }

    #[test]
    fn parse_endpoint_types_rejects_empty() {
        assert_eq!(
            error_type_of(parse_endpoint_types("")),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert_eq!(
            error_type_of(parse_endpoint_types("   ,  ")),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
    }

    #[test]
    fn parse_endpoint_types_rejects_unknown() {
        let e = parse_endpoint_types("chat,bogus").unwrap_err();
        assert_eq!(
            e.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(e.to_string().contains("bogus"));
    }

    /// Minimal `RawEngine` for validation tests — never started/served.
    struct ValidationRawMock;

    #[async_trait]
    impl RawEngine for ValidationRawMock {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            unreachable!("not used in validation tests")
        }
        async fn generate(
            &self,
            _request: serde_json::Value,
            _ctx: crate::engine::GenerateContext,
        ) -> Result<BoxStream<'static, Result<serde_json::Value, DynamoError>>, DynamoError>
        {
            unreachable!("not used in validation tests")
        }
        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    /// Minimal `ActionEngine` for validation tests — never started/served.
    struct ValidationActionMock;

    #[async_trait]
    impl ActionEngine for ValidationActionMock {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            unreachable!("not used in validation tests")
        }
        async fn generate(
            &self,
            _frames: dynamo_runtime::pipeline::ManyIn<crate::experimental::actions::ActionFrame>,
        ) -> Result<
            dynamo_runtime::pipeline::ManyOut<crate::experimental::actions::ActionResponse>,
            DynamoError,
        > {
            unreachable!("not used in validation tests")
        }
        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    fn llm_kind() -> EngineKind {
        let (engine, _) = StateMockEngine::new(false);
        EngineKind::Llm(engine)
    }

    #[test]
    fn engine_control_policy_wraps_discovery_mutating_controls() {
        assert_eq!(
            engine_control_policy("start_profile"),
            EngineControlPolicy::Direct
        );
        assert_eq!(
            engine_control_policy("stop_profile"),
            EngineControlPolicy::Direct
        );
        assert_eq!(
            engine_control_policy("update_weights_from_disk"),
            EngineControlPolicy::Direct
        );
        assert_eq!(
            engine_control_policy("clear_kv_blocks"),
            EngineControlPolicy::Direct
        );
        assert_eq!(
            engine_control_policy("sleep"),
            EngineControlPolicy::UnregisterBefore
        );
        assert_eq!(
            engine_control_policy("pause_generation"),
            EngineControlPolicy::UnregisterBefore
        );
        assert_eq!(
            engine_control_policy("release_memory_occupation"),
            EngineControlPolicy::UnregisterBefore
        );
        assert_eq!(
            engine_control_policy("wake_up"),
            EngineControlPolicy::RegisterAfter
        );
        assert_eq!(
            engine_control_policy("resume_generation"),
            EngineControlPolicy::RegisterAfter
        );
        assert_eq!(
            engine_control_policy("resume_memory_occupation"),
            EngineControlPolicy::RegisterAfter
        );
    }

    #[test]
    fn control_request_body_validation_requires_json_object() {
        assert!(control_request_body_error(&serde_json::json!({})).is_none());
        assert!(control_request_body_error(&serde_json::json!({"tags": ["kv_cache"]})).is_none());

        for body in [
            serde_json::json!(null),
            serde_json::json!(true),
            serde_json::json!("bad"),
            serde_json::json!(["kv_cache"]),
        ] {
            let response = control_request_body_error(&body).unwrap();
            assert!(control_response_is_error(&response));
            assert_eq!(
                response.get("message").and_then(|value| value.as_str()),
                Some("engine control request body must be a JSON object")
            );
        }
    }

    #[test]
    fn update_request_body_validation_requires_json_object() {
        assert!(update_request_body_error(&serde_json::json!({})).is_none());
        assert!(update_request_body_error(&serde_json::json!({"lora_name": "a"})).is_none());

        for body in [
            serde_json::json!(null),
            serde_json::json!(true),
            serde_json::json!("bad"),
            serde_json::json!(["lora_name"]),
        ] {
            let response = update_request_body_error(&body).unwrap();
            assert!(control_response_is_error(&response));
            assert_eq!(
                response.get("message").and_then(|value| value.as_str()),
                Some("engine update request body must be a JSON object")
            );
        }
    }

    #[test]
    fn control_response_error_detection_matches_backend_conventions() {
        assert!(control_response_is_error(&serde_json::json!({
            "status": "error"
        })));
        assert!(control_response_is_error(&serde_json::json!({
            "status": "ERROR"
        })));
        assert!(control_response_is_error(&serde_json::json!({
            "success": false
        })));

        assert!(!control_response_is_error(&serde_json::json!({
            "status": "ok"
        })));
        assert!(!control_response_is_error(&serde_json::json!({
            "success": true
        })));
        assert!(!control_response_is_error(&serde_json::json!({
            "message": "ok"
        })));
    }

    fn raw_kind() -> EngineKind {
        EngineKind::Raw(Arc::new(ValidationRawMock))
    }

    #[test]
    fn validate_model_input_llm_accepts_tokens() {
        validate_model_input(ModelInput::Tokens, &llm_kind()).unwrap();
    }

    #[test]
    fn validate_model_input_llm_rejects_text_and_tensor() {
        for input in [ModelInput::Text, ModelInput::Tensor] {
            let e = validate_model_input(input, &llm_kind()).unwrap_err();
            assert_eq!(
                e.error_type(),
                ErrorType::Backend(BackendError::InvalidArgument)
            );
            assert!(e.to_string().contains(input.as_str()));
        }
    }

    #[test]
    fn validate_model_input_raw_accepts_text_and_tensor() {
        validate_model_input(ModelInput::Text, &raw_kind()).unwrap();
        validate_model_input(ModelInput::Tensor, &raw_kind()).unwrap();
    }

    #[test]
    fn validate_model_input_raw_rejects_tokens() {
        let e = validate_model_input(ModelInput::Tokens, &raw_kind()).unwrap_err();
        assert_eq!(
            e.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
    }

    // `from_kind` takes any kind, as an engine plugin's factory returns it; `run` refuses the
    // one a `Worker` does not serve before it starts anything.
    #[tokio::test]
    async fn a_worker_built_from_an_action_engine_is_rejected_by_run() {
        let worker = Worker::from_kind(
            EngineKind::Action(Arc::new(ValidationActionMock)),
            WorkerConfig::default(),
        );
        let e = worker
            .run(Runtime::from_current().unwrap())
            .await
            .unwrap_err();
        assert_eq!(
            e.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(e.to_string().contains("direct mode only"), "{e}");
    }

    #[tokio::test]
    async fn build_local_model_carries_runtime_parser_settings() {
        let config = WorkerConfig {
            tool_call_parser: Some("kimi_k2".to_string()),
            reasoning_parser: Some("kimi_k25".to_string()),
            default_thinking_mode: Some("disabled".to_string()),
            exclude_tools_when_tool_choice_none: false,
            enable_local_indexer: false,
            kv_state_endpoint: Some(EndpointId::from("dynamo/kv-state/events")),
            route_to_encoder: true,
            ..WorkerConfig::default()
        };
        let engine_config = EngineConfig {
            model: "nvidia/Kimi-K2.5-NVFP4".to_string(),
            runtime_data: [(
                "sglang_worker_group_id".to_string(),
                serde_json::json!("group-a"),
            )]
            .into(),
            llm: Some(crate::engine::LlmRegistration {
                context_length: Some(32_768),
                total_kv_blocks: Some(100),
                max_num_seqs: Some(16),
                max_num_batched_tokens: Some(8192),
                max_gpu_lora_count: Some(8),
                enable_eagle: true,
                ..Default::default()
            }),
            ..EngineConfig::default()
        };

        let local_model = build_local_model(&config, &engine_config, false, None)
            .await
            .unwrap();
        let runtime_config = local_model.runtime_config();

        assert_eq!(runtime_config.context_length, Some(32_768));
        assert_eq!(runtime_config.total_kv_blocks, Some(100));
        assert_eq!(runtime_config.max_num_seqs, Some(16));
        assert_eq!(runtime_config.max_num_batched_tokens, Some(8192));
        assert_eq!(runtime_config.max_gpu_lora_count, Some(8));
        assert!(runtime_config.enable_eagle);
        assert_eq!(runtime_config.tool_call_parser.as_deref(), Some("kimi_k2"));
        assert_eq!(runtime_config.reasoning_parser.as_deref(), Some("kimi_k25"));
        assert_eq!(
            runtime_config
                .runtime_data
                .get("default_thinking_mode")
                .and_then(|value| value.as_str()),
            Some("disabled")
        );
        assert_eq!(
            runtime_config
                .runtime_data
                .get("encoder_result_handoff")
                .and_then(|value| value.as_bool()),
            Some(true)
        );
        assert!(!runtime_config.exclude_tools_when_tool_choice_none);
        assert!(!runtime_config.enable_local_indexer);
        assert_eq!(
            runtime_config.kv_state_endpoint,
            Some(EndpointId::from("dynamo/kv-state/events"))
        );
        assert_eq!(
            runtime_config
                .runtime_data
                .get("sglang_worker_group_id")
                .and_then(|value| value.as_str()),
            Some("group-a")
        );
    }

    #[tokio::test]
    async fn build_local_model_name_only_skips_fetch() {
        // Raw media engines register name-only: a model_name that is neither a
        // local path nor a valid HF repo must NOT trigger a fetch (the engine
        // loads the model itself). If the gate regresses, this would attempt a
        // network fetch and fail with BackendCannotConnect.
        let bogus = "definitely/not-a-real-hf-model-xyz".to_string();
        let config = WorkerConfig {
            model_name: bogus.clone(),
            endpoint_types: "images".to_string(),
            ..WorkerConfig::default()
        };
        let engine_config = EngineConfig {
            model: bogus,
            ..EngineConfig::default()
        };
        // name_only=true must succeed offline; name_only=false would fetch.
        build_local_model(&config, &engine_config, true, None)
            .await
            .expect("name-only build must not fetch");
    }

    #[tokio::test]
    async fn build_local_model_carries_tensor_model_config() {
        let tensor_model_config = dynamo_model_card::tensor_model::TensorModelConfig {
            name: "identity".to_string(),
            triton_model_config: Some(vec![1, 2, 3]),
            ..Default::default()
        };
        let engine_config = EngineConfig {
            model: "identity".to_string(),
            ..Default::default()
        };

        let local_model = build_local_model(
            &WorkerConfig::default(),
            &engine_config,
            true,
            Some(tensor_model_config.clone()),
        )
        .await
        .expect("tensor model card");

        assert_eq!(
            local_model.card().tensor_model_config.as_ref(),
            Some(&tensor_model_config)
        );
    }

    #[tokio::test]
    async fn build_local_model_carries_media_configuration() {
        let config = WorkerConfig {
            media_decoder: Some(MediaDecoder::default()),
            media_fetcher: Some(MediaFetcher::default()),
            ..WorkerConfig::default()
        };
        let engine_config = EngineConfig {
            model: "media-config-test".to_string(),
            model_aliases: vec!["media-alias".to_string()],
            ..EngineConfig::default()
        };

        let local_model = build_local_model(&config, &engine_config, true, None)
            .await
            .expect("name-only model with media config must build");

        assert!(local_model.card().media_decoder.is_some());
        assert!(local_model.card().media_fetcher.is_some());
        assert_eq!(local_model.card().aliases, ["media-alias"]);
    }

    /// A weights-free HF cache is enough to register: the engine loads weights itself.
    #[tokio::test]
    #[serial_test::serial]
    async fn build_local_model_uses_weights_free_hf_cache() {
        use dynamo_runtime::config::environment_names::model::huggingface;

        // hf-hub cache layout whose snapshot is the metadata-only fixture.
        let cache = tempfile::TempDir::new().unwrap();
        let repo = cache.path().join("models--test-org--weights-free");
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::create_dir_all(repo.join("snapshots")).unwrap();
        std::fs::write(repo.join("refs/main"), "rev").unwrap();
        std::os::unix::fs::symlink(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../frontend/llm/tests/data/sample-models/mock-llama-3.1-8b-instruct"
            ),
            repo.join("snapshots/rev"),
        )
        .unwrap();

        let config = WorkerConfig {
            model_name: "test-org/weights-free".to_string(),
            ..WorkerConfig::default()
        };
        temp_env::async_with_vars(
            [
                (huggingface::HF_HUB_CACHE, cache.path().to_str()),
                // Offline mode accepts a weights-free cache even without the fix.
                (huggingface::HF_HUB_OFFLINE, None),
                (huggingface::HF_ENDPOINT, Some("http://127.0.0.1:9")),
            ],
            build_local_model(&config, &EngineConfig::default(), false, None),
        )
        .await
        .expect("a weights-free cache must be enough to register");
    }

    #[test]
    fn resolve_model_type_aggregated_uses_endpoint_types() {
        let config = WorkerConfig {
            endpoint_types: "chat,completions".to_string(),
            disaggregation_mode: DisaggregationMode::Aggregated,
            ..WorkerConfig::default()
        };
        assert_eq!(
            resolve_model_type(&config).unwrap(),
            ModelType::Chat | ModelType::Completions,
        );
    }

    #[test]
    fn resolve_model_type_decode_uses_endpoint_types() {
        // Decode workers register with the chat/completions surface; only
        // prefill workers short-circuit to an empty ModelType (their role
        // is carried by WorkerType::Prefill instead).
        let config = WorkerConfig {
            endpoint_types: "chat".to_string(),
            disaggregation_mode: DisaggregationMode::Decode,
            ..WorkerConfig::default()
        };
        assert_eq!(resolve_model_type(&config).unwrap(), ModelType::Chat);
    }

    #[test]
    fn resolve_model_type_prefill_uses_prefill_marker() {
        // The operator may have left endpoint_types at the default
        // "chat,completions"; --disaggregation-mode prefill forces the
        // ModelType to the legacy Prefill marker bit (no OpenAI surface) — the
        // prefill role is declared on `worker_type`, and the marker is
        // dual-emitted so an old frontend still detects it. It must expose no
        // OpenAI surface.
        let config = WorkerConfig {
            endpoint_types: "chat,completions".to_string(),
            disaggregation_mode: DisaggregationMode::Prefill,
            ..WorkerConfig::default()
        };
        let mt = resolve_model_type(&config).unwrap();
        assert_eq!(mt, ModelType::Prefill);
        assert!(mt.supports_prefill());
        assert!(!mt.supports_chat());
        assert!(!mt.supports_completions());
    }

    #[test]
    fn resolve_model_type_encode_is_surface_less() {
        // Encode workers expose no public OpenAI surface: they are reached
        // through encoder routing, not the frontend. --disaggregation-mode encode
        // forces ModelType::empty() (even when endpoint_types is left at the
        // "chat,completions" default) so the discovery watcher registers them
        // for serving-readiness only and hides them from /v1/models. The role
        // is carried by WorkerType::Encode + topology needs at the discovery
        // layer.
        let config = WorkerConfig {
            endpoint_types: "chat,completions".to_string(),
            disaggregation_mode: DisaggregationMode::Encode,
            ..WorkerConfig::default()
        };
        let mt = resolve_model_type(&config).unwrap();
        assert_eq!(mt, ModelType::empty());
        assert!(mt.is_empty());
        assert!(!mt.supports_chat());
        assert!(!mt.supports_completions());
    }

    // -------------------------------------------------------------------
    // resolve_worker_type_and_needs: one test per row of the topology table
    // -------------------------------------------------------------------

    #[test]
    fn topology_aggregated_no_route_to_encoder() {
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Aggregated,
            route_to_encoder: false,
            ..WorkerConfig::default()
        };
        let (wt, needs) = resolve_worker_type_and_needs(&cfg);
        assert_eq!(wt, WorkerType::Aggregated);
        assert!(needs.is_empty());
    }

    #[test]
    fn topology_aggregated_with_route_to_encoder() {
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Aggregated,
            route_to_encoder: true,
            ..WorkerConfig::default()
        };
        let (wt, needs) = resolve_worker_type_and_needs(&cfg);
        assert_eq!(wt, WorkerType::Aggregated);
        assert_eq!(needs, vec![vec![WorkerType::Encode]]);
    }

    #[test]
    fn topology_prefill_no_route_to_encoder() {
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Prefill,
            route_to_encoder: false,
            ..WorkerConfig::default()
        };
        let (wt, needs) = resolve_worker_type_and_needs(&cfg);
        assert_eq!(wt, WorkerType::Prefill);
        assert_eq!(needs, vec![vec![WorkerType::Decode]]);
    }

    #[test]
    fn topology_prefill_with_route_to_encoder() {
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Prefill,
            route_to_encoder: true,
            ..WorkerConfig::default()
        };
        let (wt, needs) = resolve_worker_type_and_needs(&cfg);
        assert_eq!(wt, WorkerType::Prefill);
        assert_eq!(needs, vec![vec![WorkerType::Decode, WorkerType::Encode]]);
    }

    #[test]
    fn topology_decode_ignores_route_to_encoder_flag_in_needs() {
        // route_to_encoder=true on Decode is rejected by
        // validate_route_to_encoder; resolve_worker_type_and_needs only
        // sees the flag false case in production. But sanity-check that
        // even if it leaks through (e.g. internal callers bypassing the
        // validator), Decode's needs don't grow an encoder leg.
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Decode,
            route_to_encoder: false,
            ..WorkerConfig::default()
        };
        let (wt, needs) = resolve_worker_type_and_needs(&cfg);
        assert_eq!(wt, WorkerType::Decode);
        assert_eq!(needs, vec![vec![WorkerType::Prefill]]);
    }

    #[test]
    fn topology_encode_has_two_alternative_needs() {
        // Encode: needs `[[Prefill, Decode], [Aggregated]]` (DNF).
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Encode,
            route_to_encoder: false,
            ..WorkerConfig::default()
        };
        let (wt, needs) = resolve_worker_type_and_needs(&cfg);
        assert_eq!(wt, WorkerType::Encode);
        assert_eq!(
            needs,
            vec![
                vec![WorkerType::Prefill, WorkerType::Decode],
                vec![WorkerType::Aggregated],
            ],
        );
    }

    // -------------------------------------------------------------------
    // validate_route_to_encoder: one test per row of the rejection table
    // -------------------------------------------------------------------

    #[test]
    fn validate_route_to_encoder_accepts_aggregated_and_prefill_when_true() {
        for mode in [DisaggregationMode::Aggregated, DisaggregationMode::Prefill] {
            let cfg = WorkerConfig {
                disaggregation_mode: mode,
                route_to_encoder: true,
                ..WorkerConfig::default()
            };
            validate_route_to_encoder(&cfg).unwrap_or_else(|e| {
                panic!("route_to_encoder=true should be accepted for {mode}; got {e}")
            });
        }
    }

    #[test]
    fn validate_route_to_encoder_rejects_decode_when_true() {
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Decode,
            route_to_encoder: true,
            ..WorkerConfig::default()
        };
        let e = validate_route_to_encoder(&cfg).unwrap_err();
        assert_eq!(
            e.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(e.to_string().contains("decode"), "msg = {e}");
    }

    #[test]
    fn validate_route_to_encoder_rejects_encode_when_true() {
        let cfg = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Encode,
            route_to_encoder: true,
            ..WorkerConfig::default()
        };
        let e = validate_route_to_encoder(&cfg).unwrap_err();
        assert_eq!(
            e.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(e.to_string().contains("encode"), "msg = {e}");
    }

    #[test]
    fn validate_route_to_encoder_accepts_any_mode_when_false() {
        for mode in [
            DisaggregationMode::Aggregated,
            DisaggregationMode::Prefill,
            DisaggregationMode::Decode,
            DisaggregationMode::Encode,
        ] {
            let cfg = WorkerConfig {
                disaggregation_mode: mode,
                route_to_encoder: false,
                ..WorkerConfig::default()
            };
            validate_route_to_encoder(&cfg).unwrap_or_else(|e| {
                panic!("route_to_encoder=false should be accepted for {mode}; got {e}")
            });
        }
    }

    // -------------------------------------------------------------------
    // effective_enable_local_indexer: Encode must force off
    // -------------------------------------------------------------------

    #[test]
    fn effective_enable_local_indexer_encode_force_disabled() {
        let cfg = WorkerConfig {
            enable_local_indexer: true,
            disaggregation_mode: DisaggregationMode::Encode,
            ..WorkerConfig::default()
        };
        assert!(!cfg.effective_enable_local_indexer());
    }

    #[tokio::test]
    async fn build_local_model_decode_keeps_local_indexer() {
        let config = WorkerConfig {
            enable_local_indexer: true,
            disaggregation_mode: DisaggregationMode::Decode,
            ..WorkerConfig::default()
        };
        let engine_config = EngineConfig {
            model: "test/model".to_string(),
            ..EngineConfig::default()
        };

        let local_model = build_local_model(&config, &engine_config, false, None)
            .await
            .unwrap();
        assert!(local_model.runtime_config().enable_local_indexer);
    }

    #[tokio::test]
    async fn build_local_model_aggregated_keeps_local_indexer() {
        let config = WorkerConfig {
            enable_local_indexer: true,
            disaggregation_mode: DisaggregationMode::Aggregated,
            ..WorkerConfig::default()
        };
        let engine_config = EngineConfig {
            model: "test/model".to_string(),
            ..EngineConfig::default()
        };

        let local_model = build_local_model(&config, &engine_config, false, None)
            .await
            .unwrap();
        assert!(local_model.runtime_config().enable_local_indexer);
    }

    #[tokio::test]
    async fn build_local_model_publishes_disaggregated_endpoint_when_engine_provides_it() {
        // Prefill engines populate `EngineConfig.bootstrap_host/port` in
        // `start()`; `build_local_model` must surface that on the
        // `ModelRuntimeConfig` so the frontend's PrefillRouter can take
        // its optimised Bootstrap path.
        let config = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Prefill,
            ..WorkerConfig::default()
        };
        let engine_config = EngineConfig {
            model: "test/model".to_string(),
            llm: Some(crate::engine::LlmRegistration {
                bootstrap_host: Some("10.0.0.5".to_string()),
                bootstrap_port: Some(12345),
                ..Default::default()
            }),
            ..EngineConfig::default()
        };

        let local_model = build_local_model(&config, &engine_config, false, None)
            .await
            .unwrap();
        let endpoint = local_model
            .runtime_config()
            .disaggregated_endpoint
            .as_ref()
            .expect("disaggregated_endpoint must be published");
        assert_eq!(endpoint.bootstrap_host.as_deref(), Some("10.0.0.5"));
        assert_eq!(endpoint.bootstrap_port, Some(12345));
    }

    #[tokio::test]
    async fn build_local_model_skips_disaggregated_endpoint_when_engine_omits_it() {
        // Aggregated/decode workers don't have a bootstrap address —
        // leaving both fields None on EngineConfig must keep the
        // disaggregated_endpoint slot empty so the router doesn't try to
        // route prefill traffic to them.
        let config = WorkerConfig::default();
        let engine_config = EngineConfig {
            model: "test/model".to_string(),
            ..EngineConfig::default()
        };

        let local_model = build_local_model(&config, &engine_config, false, None)
            .await
            .unwrap();
        assert!(
            local_model
                .runtime_config()
                .disaggregated_endpoint
                .is_none()
        );
    }

    // -------------------------------------------------------------------
    // Lifecycle state machine tests
    // -------------------------------------------------------------------

    use crate::engine::PreprocessedRequest;
    use async_trait::async_trait;
    use futures::stream::BoxStream;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Mock engine that records `cleanup` calls and lets a test drive
    /// `start` success/failure via a flag.
    struct StateMockEngine {
        start_should_fail: bool,
        start_calls: AtomicUsize,
        cleanup_calls: Arc<AtomicUsize>,
    }

    impl StateMockEngine {
        fn new(start_should_fail: bool) -> (Arc<Self>, Arc<AtomicUsize>) {
            let cleanup_calls = Arc::new(AtomicUsize::new(0));
            let eng = Arc::new(Self {
                start_should_fail,
                start_calls: AtomicUsize::new(0),
                cleanup_calls: cleanup_calls.clone(),
            });
            (eng, cleanup_calls)
        }
    }

    #[async_trait]
    impl LLMEngine for StateMockEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            self.start_calls.fetch_add(1, Ordering::SeqCst);
            if self.start_should_fail {
                Err(err(
                    ErrorType::Backend(BackendError::EngineShutdown),
                    "synthetic start failure",
                ))
            } else {
                Ok(EngineConfig {
                    model: "mock".to_string(),
                    ..EngineConfig::default()
                })
            }
        }

        async fn generate(
            &self,
            _request: PreprocessedRequest,
            _ctx: crate::engine::GenerateContext,
        ) -> Result<
            BoxStream<'static, Result<crate::engine::LLMEngineOutput, DynamoError>>,
            DynamoError,
        > {
            unreachable!("not used in state machine tests")
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            self.cleanup_calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    fn worker_with(engine: Arc<dyn LLMEngine>) -> Worker {
        Worker::new(engine, WorkerConfig::default())
    }

    /// Prefill worker — the drain loop only runs for prefill (the framework
    /// skips aggregated/decode), so drain-ordering tests must use this.
    fn worker_with_prefill(engine: Arc<dyn LLMEngine>) -> Worker {
        Worker::new(
            engine,
            WorkerConfig {
                disaggregation_mode: DisaggregationMode::Prefill,
                ..WorkerConfig::default()
            },
        )
    }

    #[tokio::test]
    async fn shutdown_during_runtime_connection_distinguishes_signals_from_failure() {
        // Hold a real etcd connection before its first RPC can complete.
        let peer = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let etcd_url = format!("http://{}", peer.local_addr().unwrap());
        temp_env::async_with_vars(
            [
                ("DYN_DISCOVERY_BACKEND", Some("etcd")),
                ("DYN_REQUEST_PLANE", Some("tcp")),
                ("DYN_EVENT_PLANE", Some("zmq")),
                ("DYN_SYSTEM_PORT", None),
                ("NATS_SERVER", None),
                ("ETCD_ENDPOINTS", Some(etcd_url.as_str())),
                ("ETCD_STARTUP_CONNECT_TIMEOUT_SECONDS", Some("30")),
                ("ETCD_AUTH_USERNAME", None),
                ("ETCD_AUTH_PASSWORD", None),
                ("ETCD_AUTH_CA", None),
                ("ETCD_AUTH_CLIENT_CERT", None),
                ("ETCD_AUTH_CLIENT_KEY", None),
            ],
            async {
                for signal in [false, true] {
                    let runtime = Runtime::from_current().unwrap();
                    let shutdown = CancellationToken::new();
                    let (engine, cleanup_calls) = StateMockEngine::new(false);
                    let mut run = Box::pin(worker_with(engine.clone()).run_with_shutdown(
                        runtime.clone(), None, shutdown.clone(),
                    ));
                    let (_connection, _) = tokio::select! {
                        result = &mut run => panic!("worker completed before etcd replied: {result:?}"),
                        peer = tokio::time::timeout(Duration::from_secs(5), peer.accept()) => {
                            peer.unwrap().unwrap()
                        }
                    };
                    if signal {
                        // Exercise the same token as Worker's SIGTERM handler.
                        shutdown.cancel();
                    } else {
                        runtime.mark_shutting_down();
                    }
                    let result = tokio::time::timeout(Duration::from_secs(5), run)
                        .await
                        .expect("pending runtime connection is cancelled");
                    if signal {
                        result.expect("SIGTERM before engine start exits cleanly");
                    } else {
                        assert_eq!(
                            result.unwrap_err().error_type(),
                            ErrorType::Backend(BackendError::CannotConnect),
                        );
                    }
                    assert_eq!(engine.start_calls.load(Ordering::SeqCst), 0);
                    assert_eq!(cleanup_calls.load(Ordering::SeqCst), 0);
                    runtime.shutdown();
                }
            },
        )
        .await;
    }

    #[tokio::test]
    async fn start_engine_init_to_running_on_success() {
        let (engine, _) = StateMockEngine::new(false);
        let mut worker = worker_with(engine);
        let cfg = worker.start_engine(0).await.expect("start");
        assert_eq!(cfg.model, "mock");
        assert_eq!(worker.state, LifecycleState::Running);
    }

    #[tokio::test]
    async fn start_engine_init_to_start_failed_on_failure() {
        let (engine, _) = StateMockEngine::new(true);
        let mut worker = worker_with(engine);
        let res = worker.start_engine(0).await;
        assert!(res.is_err(), "start should fail");
        // start() may have allocated partial state before raising; the
        // state machine keeps cleanup() owed by parking in StartFailed.
        assert_eq!(worker.state, LifecycleState::StartFailed);
    }

    #[tokio::test]
    async fn cleanup_once_runs_engine_cleanup_after_failed_start() {
        // Regression: previously, cleanup_once short-circuited on
        // `Stopped` after a failed start and engines were forced to
        // wrap their own start() in try/except to release partial
        // state. The state machine now owns the call.
        let (engine, cleanup_calls) = StateMockEngine::new(true);
        let mut worker = worker_with(engine);
        let _ = worker.start_engine(0).await; // intentional failure

        worker.cleanup_once().await;
        assert_eq!(
            cleanup_calls.load(Ordering::SeqCst),
            1,
            "engine.cleanup() must run exactly once after a failed start \
             so engines don't have to re-implement the guard"
        );
        assert_eq!(worker.state, LifecycleState::Stopped);

        // And still idempotent: a second call doesn't re-enter cleanup.
        worker.cleanup_once().await;
        assert_eq!(cleanup_calls.load(Ordering::SeqCst), 1);
        assert_eq!(worker.state, LifecycleState::Stopped);
    }

    #[tokio::test]
    async fn cleanup_once_is_idempotent() {
        let (engine, cleanup_calls) = StateMockEngine::new(false);
        let mut worker = worker_with(engine);
        worker.start_engine(0).await.unwrap();

        worker.cleanup_once().await;
        worker.cleanup_once().await;
        worker.cleanup_once().await;

        // engine.cleanup() runs at most once even though cleanup_once was
        // called three times — guards against native double-teardown hangs.
        assert_eq!(cleanup_calls.load(Ordering::SeqCst), 1);
        assert_eq!(worker.state, LifecycleState::Stopped);
    }

    #[tokio::test]
    async fn cleanup_once_noops_when_never_started() {
        let (engine, cleanup_calls) = StateMockEngine::new(false);
        let mut worker = worker_with(engine);
        // Pre-start signal path: cleanup before start completes.
        worker.cleanup_once().await;
        assert_eq!(cleanup_calls.load(Ordering::SeqCst), 0);
        assert_eq!(worker.state, LifecycleState::Stopped);
    }

    // The pre-start shutdown path is handled in `run_inner` via a
    // `CancellationToken` cancellation check before `start_engine` is
    // called — not by flipping state to `Stopped` first. There is no
    // public path in the Worker that calls `start_engine` after state
    // was independently flipped to `Stopped`, so we don't test that
    // scenario at the state-machine level.

    // -------------------------------------------------------------------
    // Orchestrator step-ordering tests
    // -------------------------------------------------------------------

    use std::sync::Mutex as StdMutex;

    /// Serializes env-mutating drain tests in this module so cargo's parallel
    /// test threads don't race on `DYN_PREFILL_DRAIN_TIMEOUT_S`.
    static ENV_LOCK: StdMutex<()> = StdMutex::new(());

    /// Engine that records the order of `is_quiescent` and `cleanup` calls
    /// into a shared log so tests can assert on sequencing.
    struct OrderingMockEngine {
        log: Arc<StdMutex<Vec<&'static str>>>,
        is_quiescent_should_fail: bool,
    }

    impl OrderingMockEngine {
        fn new(is_quiescent_should_fail: bool) -> (Arc<Self>, Arc<StdMutex<Vec<&'static str>>>) {
            let log = Arc::new(StdMutex::new(Vec::new()));
            let eng = Arc::new(Self {
                log: log.clone(),
                is_quiescent_should_fail,
            });
            (eng, log)
        }
    }

    #[async_trait]
    impl LLMEngine for OrderingMockEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            self.log.lock().unwrap().push("start");
            Ok(EngineConfig {
                model: "mock".to_string(),
                ..EngineConfig::default()
            })
        }

        async fn generate(
            &self,
            _request: PreprocessedRequest,
            _ctx: crate::engine::GenerateContext,
        ) -> Result<
            BoxStream<'static, Result<crate::engine::LLMEngineOutput, DynamoError>>,
            DynamoError,
        > {
            unreachable!("not used in orchestrator tests")
        }

        async fn is_quiescent(&self) -> Result<Option<bool>, DynamoError> {
            self.log.lock().unwrap().push("is_quiescent");
            if self.is_quiescent_should_fail {
                Err(err(
                    ErrorType::Backend(BackendError::Unknown),
                    "synthetic is_quiescent failure",
                ))
            } else {
                Ok(Some(true))
            }
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            self.log.lock().unwrap().push("cleanup");
            Ok(())
        }
    }

    #[tokio::test]
    async fn shutdown_steps_run_drain_before_cleanup() {
        // Use the explicit-grace helper so we don't have to mutate the
        // process-global env var (which would race other parallel tests).
        let (engine, log) = OrderingMockEngine::new(false);
        let mut worker = worker_with_prefill(engine);
        worker.start_engine(0).await.unwrap();

        worker.run_engine_shutdown_steps_with_grace(0.0).await;

        let recorded = log.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec!["start", "is_quiescent", "cleanup"],
            "is_quiescent (drain) must run before cleanup"
        );
    }

    // ENV_LOCK must span the `.await` below: it serializes the env set/restore
    // window against other env-mutating drain tests, and the value must stay
    // pinned while the awaited drain loop reads it. No code reachable from the
    // await re-acquires ENV_LOCK, so there's no deadlock risk.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn shutdown_steps_drain_failure_does_not_block_cleanup() {
        // is_quiescent errors are treated as "not idle"; the drain loop keeps
        // polling until the budget expires, then cleanup still runs.
        let _guard = ENV_LOCK.lock().unwrap();
        let saved = std::env::var(DRAIN_TIMEOUT_ENV).ok();
        // SAFETY: tests in this mod serialize env access via ENV_LOCK.
        unsafe { std::env::set_var(DRAIN_TIMEOUT_ENV, "0") };

        let (engine, log) = OrderingMockEngine::new(true); // is_quiescent fails
        let mut worker = worker_with_prefill(engine);
        worker.start_engine(0).await.unwrap();

        worker.run_engine_shutdown_steps_with_grace(0.0).await;

        // is_quiescent ran at least once (and errored), then cleanup ran.
        let recorded = log.lock().unwrap().clone();
        assert!(recorded.starts_with(&["start", "is_quiescent"]));
        assert_eq!(recorded.last().copied(), Some("cleanup"));
        assert_eq!(worker.state, LifecycleState::Stopped);

        // SAFETY: see above.
        unsafe {
            match saved {
                Some(v) => std::env::set_var(DRAIN_TIMEOUT_ENV, v),
                None => std::env::remove_var(DRAIN_TIMEOUT_ENV),
            }
        }
    }

    #[tokio::test]
    async fn shutdown_steps_skip_drain_for_non_prefill() {
        // Drain is prefill-only: an aggregated (or decode) worker must go
        // straight to cleanup without ever polling is_quiescent, regardless of
        // what the engine would report. Guards the mode-gate invariant that
        // makes the `Ok(None)` default safe (only prefill workers drain).
        let (engine, log) = OrderingMockEngine::new(false);
        let mut worker = worker_with(engine); // WorkerConfig::default() => Aggregated
        worker.start_engine(0).await.unwrap();

        worker.run_engine_shutdown_steps_with_grace(0.0).await;

        let recorded = log.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec!["start", "cleanup"],
            "non-prefill workers must not poll is_quiescent (no drain)"
        );
    }

    // The "drain skipped when engine never started" scenario isn't
    // reachable through the public `Worker::run` flow — pre-start
    // shutdown returns from `run_inner` before `serve_with_orchestrator`
    // (and therefore `run_engine_shutdown_steps`) ever runs. So we don't
    // pin a contract for run_engine_shutdown_steps in the Stopped state.

    #[test]
    fn grace_period_default_when_unset() {
        assert_eq!(grace_period_secs_from(None), DEFAULT_GRACE_PERIOD_SECS);
    }

    #[test]
    fn grace_period_parses_valid_value() {
        assert_eq!(grace_period_secs_from(Some("2.5")), 2.5);
    }

    #[test]
    fn grace_period_clamps_negative_to_zero() {
        assert_eq!(grace_period_secs_from(Some("-1")), 0.0);
    }

    #[test]
    fn grace_period_falls_back_to_default_on_parse_error() {
        assert_eq!(
            grace_period_secs_from(Some("not-a-number")),
            DEFAULT_GRACE_PERIOD_SECS
        );
    }

    #[test]
    fn grace_period_treats_empty_as_unset() {
        assert_eq!(grace_period_secs_from(Some("")), DEFAULT_GRACE_PERIOD_SECS);
    }

    // -------------------------------------------------------------------
    // load_health_check_payload_from_env
    // -------------------------------------------------------------------

    #[test]
    fn health_check_payload_env_returns_object() {
        let got = load_health_check_payload(Some(r#"{"token_ids":[1]}"#)).unwrap();
        assert_eq!(got["token_ids"], serde_json::json!([1]));
    }

    #[test]
    fn health_check_payload_env_rejects_non_object() {
        assert!(load_health_check_payload(Some("[1,2,3]")).is_none());
    }

    // -------------------------------------------------------------------
    // stamp_canary_marker
    // -------------------------------------------------------------------

    #[test]
    fn stamp_canary_marker_injects_into_object() {
        let stamped = stamp_canary_marker(serde_json::json!({"token_ids": [1]})).unwrap();
        assert_eq!(
            stamped[crate::engine::HEALTH_CHECK_KEY],
            serde_json::json!(true)
        );
        assert_eq!(stamped["token_ids"], serde_json::json!([1]));
    }

    #[test]
    fn stamp_canary_marker_rejects_non_object() {
        assert!(stamp_canary_marker(serde_json::json!([1, 2, 3])).is_none());
        assert!(stamp_canary_marker(serde_json::json!(42)).is_none());
    }

    #[test]
    fn stamp_canary_marker_overrides_falsy_marker() {
        // An operator can't disarm the marker by setting it false in their override.
        let stamped =
            stamp_canary_marker(serde_json::json!({crate::engine::HEALTH_CHECK_KEY: false}))
                .unwrap();
        assert_eq!(
            stamped[crate::engine::HEALTH_CHECK_KEY],
            serde_json::json!(true)
        );
    }

    // -------------------------------------------------------------------
    // graceful_shutdown_timeout env-var parsing
    // -------------------------------------------------------------------

    fn expected_default_timeout_secs() -> u64 {
        if cfg!(debug_assertions) {
            dynamo_runtime::worker::DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_DEBUG
        } else {
            dynamo_runtime::worker::DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_RELEASE
        }
    }

    #[test]
    fn shutdown_timeout_default_when_unset() {
        assert_eq!(
            graceful_shutdown_timeout_secs(None, expected_default_timeout_secs()),
            expected_default_timeout_secs()
        );
    }

    #[test]
    fn shutdown_timeout_parses_valid_value() {
        assert_eq!(
            graceful_shutdown_timeout_secs(Some("42"), expected_default_timeout_secs()),
            42
        );
    }

    #[test]
    fn shutdown_timeout_falls_back_to_default_on_parse_error() {
        assert_eq!(
            graceful_shutdown_timeout_secs(Some("not-a-number"), expected_default_timeout_secs()),
            expected_default_timeout_secs()
        );
    }

    #[test]
    fn shutdown_timeout_treats_empty_as_unset() {
        assert_eq!(
            graceful_shutdown_timeout_secs(Some(""), expected_default_timeout_secs()),
            expected_default_timeout_secs()
        );
    }

    // -------------------------------------------------------------------
    // shutdown_deadline composition + budget interaction with the grace
    // sleep. Regression coverage for the bug where deadline == timeout
    // and grace == timeout (the debug default) starves drain + cleanup.
    // -------------------------------------------------------------------

    #[test]
    fn shutdown_deadline_adds_grace_to_timeout() {
        assert_eq!(
            shutdown_deadline(Duration::from_secs(5), 5.0),
            Duration::from_secs(10)
        );
        assert_eq!(
            shutdown_deadline(Duration::from_secs(30), 0.0),
            Duration::from_secs(30)
        );
        assert_eq!(
            shutdown_deadline(Duration::from_secs(2), 0.5),
            Duration::from_millis(2_500)
        );
    }

    #[test]
    fn shutdown_deadline_clamps_negative_grace() {
        assert_eq!(
            shutdown_deadline(Duration::from_secs(5), -1.0),
            Duration::from_secs(5)
        );
    }

    /// Regression: with the buggy deadline (timeout only, no grace
    /// reserve), a grace period at or above the timeout consumes the
    /// whole budget and drain + cleanup never get scheduled. This is
    /// the default-env debug failure mode — DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_DEBUG
    /// (5) equals DEFAULT_GRACE_PERIOD_SECS (5.0), and the unregister
    /// network call (~ms-scale) tips sleep past the deadline. We use
    /// grace > timeout to model that real-world latency deterministically
    /// in virtual time.
    #[tokio::test(start_paused = true)]
    async fn timeout_alone_starves_drain_cleanup_when_grace_meets_timeout() {
        let (engine, log) = OrderingMockEngine::new(false);
        let mut worker = worker_with(engine);
        worker.start_engine(0).await.unwrap();

        let timeout = Duration::from_secs(5);
        let grace = 5.1;

        // The pre-fix deadline (timeout, no grace reserve).
        let result =
            tokio::time::timeout(timeout, worker.run_engine_shutdown_steps_with_grace(grace)).await;
        assert!(
            result.is_err(),
            "buggy deadline must expire before drain/cleanup run"
        );

        let recorded = log.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec!["start"],
            "drain and cleanup must not have been observed"
        );
    }

    /// The fix: deadline = timeout + grace. Same scenario as above —
    /// grace exceeding the raw timeout — but drain and cleanup now both
    /// complete because the grace sleep is reserved on top of the
    /// timeout budget.
    #[tokio::test(start_paused = true)]
    async fn shutdown_deadline_reserves_grace_so_drain_cleanup_complete() {
        let (engine, log) = OrderingMockEngine::new(false);
        let mut worker = worker_with_prefill(engine);
        worker.start_engine(0).await.unwrap();

        let timeout = Duration::from_secs(5);
        let grace = 5.1;

        let deadline = shutdown_deadline(timeout, grace);
        let result =
            tokio::time::timeout(deadline, worker.run_engine_shutdown_steps_with_grace(grace))
                .await;
        assert!(
            result.is_ok(),
            "fixed deadline must allow drain + cleanup to finish"
        );

        let recorded = log.lock().unwrap().clone();
        assert_eq!(recorded, vec!["start", "is_quiescent", "cleanup"]);
    }

    // -------------------------------------------------------------------
    // RuntimeConfig env application
    // -------------------------------------------------------------------

    #[test]
    fn runtime_config_apply_to_env_writes_set_fields() {
        let cfg = RuntimeConfig {
            discovery_backend: Some("file".to_string()),
            request_plane: Some("tcp".to_string()),
            response_plane: Some("quic".to_string()),
            event_plane: Some("zmq".to_string()),
        };

        let mut applied = Vec::new();
        cfg.apply_with(|key, value| applied.push((key.to_string(), value.to_string())));
        assert_eq!(
            applied,
            vec![
                ("DYN_DISCOVERY_BACKEND".to_string(), "file".to_string()),
                ("DYN_REQUEST_PLANE".to_string(), "tcp".to_string()),
                ("DYN_RESPONSE_PLANE".to_string(), "quic".to_string()),
                ("DYN_EVENT_PLANE".to_string(), "zmq".to_string()),
            ]
        );
    }

    #[test]
    fn runtime_config_apply_to_env_leaves_unset_fields_untouched() {
        let cfg = RuntimeConfig {
            discovery_backend: Some("etcd".to_string()),
            request_plane: None,
            response_plane: None,
            event_plane: None,
        };

        let mut applied = Vec::new();
        cfg.apply_with(|key, value| applied.push((key.to_string(), value.to_string())));
        assert_eq!(
            applied,
            vec![("DYN_DISCOVERY_BACKEND".to_string(), "etcd".to_string())]
        );
    }
}

// Endpoint handoff and administrative-route lifecycle tests. Process-local
// lifecycle tests run by default; only NATS-backed cases require `integration`.
#[cfg(test)]
mod handoff_and_lifecycle_tests {
    use super::*;
    use crate::engine::PreprocessedRequest;
    use async_trait::async_trait;
    use dynamo_runtime::discovery::DiscoveryQuery;
    #[cfg(feature = "integration")]
    use dynamo_runtime::discovery::{DiscoveryInstance, DiscoverySpec};
    #[cfg(feature = "integration")]
    use dynamo_runtime::distributed_test_utils::create_test_drt_async;
    use futures::stream::BoxStream;
    use std::sync::Mutex as StdMutex;
    use tokio::sync::Notify;

    #[tokio::test]
    #[serial_test::serial]
    async fn encode_ingress_releases_outputs_while_inference_admission_is_full() {
        use crate::engine::{GenerateContext, LLMEngineOutput};
        use dynamo_frontend_protocols::worker::FinishReason;
        use dynamo_runtime::pipeline::{
            InstanceSelector, PushRouter, PushRouterOptions, RouterMode, SingleIn,
        };
        use dynamo_runtime::protocols::{annotated::Annotated, maybe_error::MaybeError};
        use futures::StreamExt;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct OnlyWorker;
        impl InstanceSelector for OnlyWorker {
            fn reads_active_requests(&self) -> bool {
                false
            }
            fn select_instance(
                &self,
                ids: &[u64],
                _: &dyn Fn(u64) -> u64,
                _: &dyn Fn(u64) -> Option<dynamo_runtime::component::DeviceType>,
                _: bool,
            ) -> Option<u64> {
                assert_eq!(ids.len(), 1);
                ids.first().copied()
            }
        }

        // The process-wide TCP listener must outlive every runtime that uses it.
        const CHILD: &str = "DYNAMO_ENCODE_INGRESS_TEST";
        let test_name = concat!(
            module_path!(),
            "::encode_ingress_releases_outputs_while_inference_admission_is_full"
        )
        .split_once("::")
        .unwrap()
        .1;
        if std::env::var(CHILD).as_deref() != Ok(test_name) {
            let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", test_name, "--nocapture"])
                .env(CHILD, test_name)
                .env("DYN_TCP_RPC_HOST", "127.0.0.1")
                .env("DYN_TCP_RPC_PORT", "0")
                .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
                .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
                .kill_on_drop(true);
            let output = tokio::time::timeout(Duration::from_secs(30), child.output())
                .await
                .expect("Encode admission subprocess must finish")
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{stdout}\n{stderr}");
            assert!(
                stdout.contains("test result: ok. 1 passed; 0 failed; 0 ignored;"),
                "Encode admission subprocess must run its test: {stdout}\n{stderr}"
            );
            return;
        }

        struct Producer(Arc<AtomicUsize>);

        #[async_trait]
        impl LLMEngine for Producer {
            async fn start(&self, _: u64) -> Result<EngineConfig, DynamoError> {
                Ok(EngineConfig::default())
            }

            fn is_cleanup_request(&self, _: &PreprocessedRequest) -> bool {
                true
            }

            async fn generate(
                &self,
                request: PreprocessedRequest,
                _: GenerateContext,
            ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError>
            {
                self.0.fetch_add(1, Ordering::SeqCst);
                if request.is_encoder_result_release() {
                    Ok(Box::pin(futures::stream::iter([Ok(
                        LLMEngineOutput::stop(),
                    )])))
                } else {
                    Ok(Box::pin(futures::stream::pending()))
                }
            }

            async fn cleanup(&self) -> Result<(), DynamoError> {
                Ok(())
            }
        }

        fn request() -> PreprocessedRequest {
            PreprocessedRequest::builder()
                .model("producer".to_string())
                .token_ids(Vec::new())
                .stop_conditions(Default::default())
                .sampling_options(Default::default())
                .output_options(Default::default())
                .build()
                .unwrap()
        }

        temp_env::async_with_vars(
            [
                ("DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT", Some("1")),
                ("DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT", Some("0")),
                (GRACE_PERIOD_ENV, Some("0")),
            ],
            async {
                let endpoint = test_local_endpoint().await;
                let calls = Arc::new(AtomicUsize::new(0));
                let mut worker = Worker::new(
                    Arc::new(Producer(calls.clone())),
                    WorkerConfig {
                        disaggregation_mode: DisaggregationMode::Encode,
                        ..WorkerConfig::default()
                    },
                );
                let engine_config = EngineConfig {
                    model: "producer".to_string(),
                    ..EngineConfig::default()
                };
                let shutdown = CancellationToken::new();
                let serve = tokio::spawn({
                    let shutdown = shutdown.clone();
                    let endpoint = endpoint.clone();
                    async move {
                        worker
                            .serve_with_orchestrator(&engine_config, endpoint, shutdown)
                            .await
                    }
                });
                let client = endpoint.client().await.unwrap();
                tokio::time::timeout(Duration::from_secs(5), async {
                    let mut instances = client.instance_source.as_ref().clone();
                    while instances.borrow_and_update().is_empty() {
                        instances.changed().await.unwrap();
                    }
                })
                .await
                .expect("Encode worker must register");
                let router =
                    PushRouter::<PreprocessedRequest, Annotated<LLMEngineOutput>>::from_client_with_options(
                        client,
                        RouterMode::RoundRobin,
                        PushRouterOptions {
                            selectors: Some(Arc::new(|_| Some(Arc::new(OnlyWorker)))),
                            ..Default::default()
                        },
                    )
                    .await
                    .unwrap();
                let (cleanup, held) = router
                    .select_and_dispatch_with_pinned_route(SingleIn::new(request()))
                    .await
                    .unwrap();
                let refused = router.round_robin(SingleIn::new(request())).await;
                let error = match refused {
                    Err(error) => error.downcast::<DynamoError>().unwrap(),
                    Ok(mut stream) => tokio::time::timeout(Duration::from_secs(5), stream.next())
                        .await
                        .expect("ordinary inference must be rejected")
                        .unwrap()
                        .err()
                        .expect("ordinary inference cannot bypass admission"),
                };
                assert_eq!(calls.load(Ordering::SeqCst), 1, "inference was admitted: {error}");
                let mut release = request();
                release.encoder_result = Some(serde_json::json!({"ref": "producer-owned"}));
                release.extra_args = Some(serde_json::json!({"release_encoder_result": true}));
                let mut stream = cleanup.dispatch(SingleIn::new(release)).await.unwrap();
                let ack = tokio::time::timeout(Duration::from_secs(5), stream.next())
                    .await
                    .expect("release must bypass the full Encode gate")
                    .unwrap();
                assert_eq!(ack.data.unwrap().finish_reason, Some(FinishReason::Stop));
                assert_eq!(calls.load(Ordering::SeqCst), 2);
                let refused = cleanup.dispatch(SingleIn::new(request())).await;
                let error = match refused {
                    Err(error) => error.downcast::<DynamoError>().unwrap(),
                    Ok(mut stream) => tokio::time::timeout(Duration::from_secs(5), stream.next())
                        .await
                        .expect("cleanup must not free the held inference permit")
                        .unwrap()
                        .err()
                        .expect("held inference still fills the gate"),
                };
                assert_eq!(calls.load(Ordering::SeqCst), 2, "inference was admitted: {error}");
                drop(stream);
                drop(held);
                shutdown.cancel();
                tokio::time::timeout(Duration::from_secs(10), serve)
                    .await
                    .expect("Encode worker must stop")
                    .unwrap()
                    .unwrap();
            },
        )
        .await;
    }

    /// Build a real serving `Endpoint` from a test DRT, mirroring how
    /// `run_inner` resolves namespace → component → endpoint.
    #[cfg(feature = "integration")]
    async fn test_endpoint() -> dynamo_runtime::component::Endpoint {
        let drt = create_test_drt_async().await;
        drt.namespace("handoff_ns")
            .unwrap()
            .component("handoff_comp")
            .unwrap()
            .endpoint("generate")
    }

    /// Build an endpoint with in-memory discovery and the local TCP request
    /// plane so lifecycle tests do not require an external NATS server.
    async fn test_local_endpoint() -> dynamo_runtime::component::Endpoint {
        let runtime = dynamo_runtime::Runtime::from_current().unwrap();
        let config = dynamo_runtime::distributed::DistributedConfig::process_local();
        let drt = dynamo_runtime::DistributedRuntime::new(runtime, config)
            .await
            .unwrap();
        drt.namespace("lifecycle_ns")
            .unwrap()
            .component("lifecycle_comp")
            .unwrap()
            .endpoint("generate")
    }

    /// Mock engine that records endpoint/control lifecycle calls, lets a test
    /// force `on_endpoint_ready` to fail, and advertises configurable
    /// control/update sets.
    struct HandoffMockEngine {
        log: Arc<StdMutex<Vec<&'static str>>>,
        endpoint_ready_should_fail: bool,
        controls: Vec<String>,
        updates: Vec<String>,
        readiness: Option<tokio::sync::watch::Receiver<bool>>,
    }

    impl HandoffMockEngine {
        fn new(
            endpoint_ready_should_fail: bool,
            controls: Vec<String>,
            updates: Vec<String>,
        ) -> (Arc<Self>, Arc<StdMutex<Vec<&'static str>>>) {
            let log = Arc::new(StdMutex::new(Vec::new()));
            let eng = Arc::new(Self {
                log: log.clone(),
                endpoint_ready_should_fail,
                controls,
                updates,
                readiness: None,
            });
            (eng, log)
        }

        /// A mock that reports `readiness` and advertises `controls`.
        fn with_readiness(
            controls: Vec<String>,
            readiness: tokio::sync::watch::Receiver<bool>,
        ) -> (Arc<Self>, Arc<StdMutex<Vec<&'static str>>>) {
            let log = Arc::new(StdMutex::new(Vec::new()));
            let eng = Arc::new(Self {
                log: log.clone(),
                endpoint_ready_should_fail: false,
                controls,
                updates: Vec::new(),
                readiness: Some(readiness),
            });
            (eng, log)
        }
    }

    #[async_trait]
    impl LLMEngine for HandoffMockEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig {
                model: "mock".to_string(),
                ..EngineConfig::default()
            })
        }

        async fn generate(
            &self,
            _request: PreprocessedRequest,
            _ctx: crate::engine::GenerateContext,
        ) -> Result<
            BoxStream<'static, Result<crate::engine::LLMEngineOutput, DynamoError>>,
            DynamoError,
        > {
            unreachable!("not used in handoff tests")
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }

        async fn supported_controls(&self) -> Result<Vec<String>, DynamoError> {
            self.log.lock().unwrap().push("supported_controls");
            Ok(self.controls.clone())
        }

        fn validate_engine_control(
            &self,
            control: &str,
            body: &serde_json::Value,
        ) -> Result<(), DynamoError> {
            self.log.lock().unwrap().push("validate_engine_control");
            if control == "pause_generation"
                && body.get("mode").and_then(serde_json::Value::as_str) == Some("malformed")
            {
                return Err(err(
                    ErrorType::Backend(BackendError::InvalidArgument),
                    "pause_generation mode must be abort, wait, or keep",
                ));
            }
            Ok(())
        }

        async fn engine_control(
            &self,
            control: String,
            body: serde_json::Value,
        ) -> Result<serde_json::Value, DynamoError> {
            self.log.lock().unwrap().push("engine_control");
            self.validate_engine_control(&control, &body)?;
            if control == "wake_up"
                && body
                    .get("tags")
                    .and_then(serde_json::Value::as_array)
                    .is_some_and(|tags| !tags.is_empty())
            {
                Ok(serde_json::json!({
                    "status": "partially_awake",
                    "is_sleeping": true,
                }))
            } else if control == "wake_up" {
                Ok(serde_json::json!({"status": "awake"}))
            } else {
                Ok(serde_json::json!({"status": "paused"}))
            }
        }

        async fn supported_updates(&self) -> Result<Vec<String>, DynamoError> {
            self.log.lock().unwrap().push("supported_updates");
            Ok(self.updates.clone())
        }

        async fn engine_update(
            &self,
            _update: String,
            _body: serde_json::Value,
        ) -> Result<serde_json::Value, DynamoError> {
            self.log.lock().unwrap().push("engine_update");
            Ok(serde_json::json!({"status": "updated"}))
        }

        async fn on_endpoint_ready(
            &self,
            _endpoint: dynamo_runtime::component::Endpoint,
        ) -> Result<(), DynamoError> {
            self.log.lock().unwrap().push("on_endpoint_ready");
            if self.endpoint_ready_should_fail {
                Err(err(
                    ErrorType::Backend(BackendError::Unknown),
                    "synthetic on_endpoint_ready failure",
                ))
            } else {
                Ok(())
            }
        }

        fn readiness(&self) -> Option<tokio::sync::watch::Receiver<bool>> {
            self.readiness.clone()
        }
    }

    /// Engine that overrides only the required methods, so it inherits the
    /// trait-default `on_endpoint_ready` / `supported_controls`.
    struct DefaultsEngine;

    #[async_trait]
    impl LLMEngine for DefaultsEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig::default())
        }

        async fn generate(
            &self,
            _request: PreprocessedRequest,
            _ctx: crate::engine::GenerateContext,
        ) -> Result<
            BoxStream<'static, Result<crate::engine::LLMEngineOutput, DynamoError>>,
            DynamoError,
        > {
            unreachable!("not used in handoff tests")
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    /// The trait default `on_endpoint_ready` is a no-op that succeeds against a
    /// real `Endpoint`.
    #[cfg(feature = "integration")]
    #[tokio::test]
    async fn default_on_endpoint_ready_is_noop() {
        let endpoint = test_endpoint().await;
        let engine = Arc::new(DefaultsEngine);
        engine
            .on_endpoint_ready(endpoint)
            .await
            .expect("default on_endpoint_ready must succeed");
    }

    /// `serve_with_orchestrator` runs `on_endpoint_ready` before
    /// `register_engine_controls` and `register_engine_updates`. Drive the same
    /// three production calls in that order and assert: (1) the handoff is
    /// observed before the engine is asked for its controls/updates, and (2) the
    /// advertised control lands under `control/<name>` and the advertised update
    /// under `update/<name>` in the DRT's engine-route registry, so
    /// `/engine/control/<name>` and `/engine/update/<name>` become routable.
    #[cfg(feature = "integration")]
    #[tokio::test]
    async fn handoff_precedes_registration_and_populates_namespaced_registry() {
        let endpoint = test_endpoint().await;
        let (engine, log) = HandoffMockEngine::new(
            false,
            vec!["start_profile".to_string()],
            vec!["load_lora".to_string()],
        );
        let worker = Worker::new(engine, WorkerConfig::default());

        // Mirror serve_with_orchestrator's handoff + registration calls exactly.
        worker
            .engine
            .on_endpoint_ready(endpoint.clone())
            .await
            .expect("handoff should succeed");
        worker
            .register_engine_controls(&endpoint)
            .await
            .expect("control registration should succeed");
        worker
            .register_engine_updates(&endpoint)
            .await
            .expect("update registration should succeed");
        worker.register_model_taint_update_route(&endpoint);

        let recorded = log.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec![
                "on_endpoint_ready",
                "supported_controls",
                "supported_updates"
            ],
            "endpoint handoff must happen before controls/updates are enumerated/registered"
        );
        let routes = endpoint.drt().engine_routes();
        assert!(
            routes.get("control/start_profile").is_some(),
            "advertised control must be registered under control/<name>"
        );
        assert!(
            routes.get("update/load_lora").is_some(),
            "advertised update must be registered under update/<name>"
        );
        assert!(
            routes.get(MODEL_TAINT_UPDATE_ROUTE).is_some(),
            "model taint updates must be registered for every common worker"
        );
        // Bare (unprefixed) keys must NOT be registered by the unified Worker.
        assert!(
            routes.get("start_profile").is_none(),
            "control must not be registered under its bare name"
        );
        assert!(
            routes.get("load_lora").is_none(),
            "update must not be registered under its bare name"
        );
    }

    /// Regression: malformed pause fields could unregister a serving worker
    /// before validation, removing healthy capacity; this test catches it at
    /// the engine-route/discovery boundary.
    #[tokio::test]
    async fn malformed_pause_does_not_execute_or_unregister_worker() {
        let endpoint = test_local_endpoint().await;
        endpoint.register_endpoint_instance().await.unwrap();
        let (engine, log) =
            HandoffMockEngine::new(false, vec!["pause_generation".to_string()], Vec::new());
        let worker = Worker::new(engine, WorkerConfig::default());
        worker
            .register_engine_controls(&endpoint)
            .await
            .expect("control registration should succeed");

        let callback = endpoint
            .drt()
            .engine_routes()
            .get("control/pause_generation")
            .unwrap();
        let response = callback(serde_json::json!({"mode": "malformed"}))
            .await
            .unwrap();

        assert!(control_response_is_error(&response));
        assert!(
            !log.lock().unwrap().contains(&"engine_control"),
            "malformed input must be rejected before engine execution"
        );
        let endpoint_id = endpoint.id();
        let instances = endpoint
            .drt()
            .discovery()
            .list(DiscoveryQuery::Endpoint {
                namespace: endpoint_id.namespace,
                component: endpoint_id.component,
                endpoint: endpoint_id.name,
            })
            .await
            .unwrap();
        assert_eq!(instances.len(), 1, "worker must remain in discovery");
    }

    /// Regression: known system URLs could reach an unstarted engine during
    /// startup or mutate it after shutdown began; this test catches both at the
    /// registered engine-route boundary.
    #[tokio::test]
    async fn administrative_routes_reject_outside_the_serving_lifecycle() {
        let endpoint = test_local_endpoint().await;
        let (engine, log) = HandoffMockEngine::new(
            false,
            vec!["start_profile".to_string()],
            vec!["load_lora".to_string()],
        );
        let worker = Worker::new(engine, WorkerConfig::default());
        worker.register_engine_controls(&endpoint).await.unwrap();
        worker.register_engine_updates(&endpoint).await.unwrap();
        let routes = endpoint.drt().engine_routes();
        let control = routes.get("control/start_profile").unwrap();
        let update = routes.get("update/load_lora").unwrap();

        for expected_state in ["starting", "shutting down"] {
            for callback in [&control, &update] {
                let response = callback(serde_json::json!({})).await.unwrap();
                assert!(control_response_is_error(&response));
                assert!(
                    response["message"]
                        .as_str()
                        .is_some_and(|message| message.contains(expected_state)),
                    "unexpected lifecycle response: {response}"
                );
            }
            if expected_state == "starting" {
                worker.begin_engine_route_shutdown().await;
            }
        }

        let recorded = log.lock().unwrap();
        assert!(!recorded.contains(&"engine_control"));
        assert!(!recorded.contains(&"engine_update"));
    }

    /// Regression: a tags-only wake could re-advertise a worker whose KV cache
    /// or scheduler remained asleep, sending generation traffic to an unusable
    /// engine; this test catches it at the discovery boundary.
    #[tokio::test]
    async fn partial_wake_does_not_register_the_serving_endpoint() {
        let endpoint = test_local_endpoint().await;
        let (engine, _) = HandoffMockEngine::new(false, vec!["wake_up".to_string()], Vec::new());
        let worker = Worker::new(engine, WorkerConfig::default());
        worker.register_engine_controls(&endpoint).await.unwrap();
        worker.activate_engine_routes().await;

        let callback = endpoint
            .drt()
            .engine_routes()
            .get("control/wake_up")
            .unwrap();
        let response = callback(serde_json::json!({"tags": ["weights"]}))
            .await
            .unwrap();
        assert_eq!(
            response,
            serde_json::json!({"status": "partially_awake", "is_sleeping": true})
        );

        let endpoint_id = endpoint.id();
        let instances = endpoint
            .drt()
            .discovery()
            .list(DiscoveryQuery::Endpoint {
                namespace: endpoint_id.namespace,
                component: endpoint_id.component,
                endpoint: endpoint_id.name,
            })
            .await
            .unwrap();
        assert!(
            instances.is_empty(),
            "partially awake worker must stay hidden"
        );
    }

    /// Regression: shutdown could unregister an endpoint while an in-flight
    /// resume later re-registered it, leaving a stale routable worker. The
    /// callback must be cancelled and release the lifecycle guard promptly.
    #[tokio::test]
    async fn shutdown_cancels_inflight_resume_before_final_unregister() {
        let endpoint = test_local_endpoint().await;
        endpoint.register_endpoint_instance().await.unwrap();
        let worker = Worker::new(Arc::new(DefaultsEngine), WorkerConfig::default());
        worker.activate_engine_routes().await;

        let entered = Arc::new(Notify::new());
        let callback: EngineRouteCallback = Arc::new({
            let entered = entered.clone();
            move |_| {
                let entered = entered.clone();
                Box::pin(async move {
                    entered.notify_one();
                    std::future::pending::<()>().await;
                    unreachable!("pending callback must be cancelled by shutdown")
                })
            }
        });
        let callback = wrap_engine_control_callback(
            "resume_generation".to_string(),
            callback,
            EngineKind::Llm(Arc::new(DefaultsEngine)),
            endpoint.clone(),
            worker.engine_route_lifecycle.clone(),
            worker.engine_route_mutation.clone(),
            worker.engine_route_shutdown.clone(),
        );
        let request = tokio::spawn(async move { callback(serde_json::json!({})).await.unwrap() });
        entered.notified().await;

        tokio::time::timeout(Duration::from_secs(1), worker.begin_engine_route_shutdown())
            .await
            .expect("shutdown must cancel the in-flight control");
        endpoint.unregister_endpoint_instance().await.unwrap();
        let response = request.await.unwrap();
        assert!(control_response_is_error(&response));

        let endpoint_id = endpoint.id();
        let instances = endpoint
            .drt()
            .discovery()
            .list(DiscoveryQuery::Endpoint {
                namespace: endpoint_id.namespace,
                component: endpoint_id.component,
                endpoint: endpoint_id.name,
            })
            .await
            .unwrap();
        assert!(
            instances.is_empty(),
            "shutdown must leave no stale endpoint"
        );
    }

    /// Regression: independent administrative calls could queue behind a slow
    /// discovery-mutating control when all routes shared one exclusive mutex,
    /// causing unbounded operator-visible latency; this test catches it at the
    /// registered route-callback boundary.
    #[tokio::test]
    async fn direct_control_does_not_wait_for_discovery_mutation() {
        let endpoint = test_local_endpoint().await;
        let worker = Worker::new(Arc::new(DefaultsEngine), WorkerConfig::default());
        worker.activate_engine_routes().await;

        let entered = Arc::new(Notify::new());
        let resume_callback: EngineRouteCallback = Arc::new({
            let entered = entered.clone();
            move |_| {
                let entered = entered.clone();
                Box::pin(async move {
                    entered.notify_one();
                    std::future::pending::<()>().await;
                    unreachable!("pending callback must be cancelled by shutdown")
                })
            }
        });
        let resume_callback = wrap_engine_control_callback(
            "resume_generation".to_string(),
            resume_callback,
            EngineKind::Llm(Arc::new(DefaultsEngine)),
            endpoint.clone(),
            worker.engine_route_lifecycle.clone(),
            worker.engine_route_mutation.clone(),
            worker.engine_route_shutdown.clone(),
        );
        let resume_request =
            tokio::spawn(async move { resume_callback(serde_json::json!({})).await.unwrap() });
        entered.notified().await;

        let direct_callback: EngineRouteCallback =
            Arc::new(|_| Box::pin(async { Ok(serde_json::json!({"status": "profiled"})) }));
        let direct_callback = wrap_engine_control_callback(
            "start_profile".to_string(),
            direct_callback,
            EngineKind::Llm(Arc::new(DefaultsEngine)),
            endpoint,
            worker.engine_route_lifecycle.clone(),
            worker.engine_route_mutation.clone(),
            worker.engine_route_shutdown.clone(),
        );
        let response = tokio::time::timeout(
            Duration::from_secs(1),
            direct_callback(serde_json::json!({})),
        )
        .await
        .expect("direct control must not wait for discovery mutation")
        .unwrap();
        assert_eq!(response, serde_json::json!({"status": "profiled"}));

        worker.begin_engine_route_shutdown().await;
        assert!(control_response_is_error(&resume_request.await.unwrap()));
    }

    async fn serving_instances(endpoint: &dynamo_runtime::component::Endpoint) -> usize {
        let endpoint_id = endpoint.id();
        endpoint
            .drt()
            .discovery()
            .list(DiscoveryQuery::Endpoint {
                namespace: endpoint_id.namespace,
                component: endpoint_id.component,
                endpoint: endpoint_id.name,
            })
            .await
            .unwrap()
            .len()
    }

    async fn wait_for_serving_instances(
        endpoint: &dynamo_runtime::component::Endpoint,
        expected: usize,
    ) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while serving_instances(endpoint).await != expected {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("discovery never reached {expected} serving instances"));
    }

    /// A serving worker with pause and resume controls, registered in discovery.
    async fn pausable_worker() -> (dynamo_runtime::component::Endpoint, Worker) {
        let endpoint = test_local_endpoint().await;
        endpoint.register_endpoint_instance().await.unwrap();
        let (engine, _) = HandoffMockEngine::new(
            false,
            vec![
                "pause_generation".to_string(),
                "resume_generation".to_string(),
            ],
            Vec::new(),
        );
        let worker = Worker::new(engine, WorkerConfig::default());
        worker.register_engine_controls(&endpoint).await.unwrap();
        worker.activate_engine_routes().await;
        (endpoint, worker)
    }

    async fn control_answer(
        endpoint: &dynamo_runtime::component::Endpoint,
        name: &str,
    ) -> serde_json::Value {
        let callback = endpoint
            .drt()
            .engine_routes()
            .get(&format!("control/{name}"))
            .unwrap();
        callback(serde_json::json!({})).await.unwrap()
    }

    async fn control(endpoint: &dynamo_runtime::component::Endpoint, name: &str) {
        let response = control_answer(endpoint, name).await;
        assert!(!control_response_is_error(&response), "{response}");
    }

    /// A serving worker whose engine reports readiness (`true` at first), with
    /// pause and resume controls, registered in discovery.
    struct ReadinessWorker {
        endpoint: dynamo_runtime::component::Endpoint,
        worker: Worker,
        ready: tokio::sync::watch::Sender<bool>,
        log: Arc<StdMutex<Vec<&'static str>>>,
    }

    async fn readiness_worker() -> ReadinessWorker {
        let endpoint = test_local_endpoint().await;
        endpoint.register_endpoint_instance().await.unwrap();
        let (ready, readiness) = tokio::sync::watch::channel(true);
        let (engine, log) = HandoffMockEngine::with_readiness(
            vec![
                "pause_generation".to_string(),
                "resume_generation".to_string(),
            ],
            readiness,
        );
        let worker = Worker::new(engine, WorkerConfig::default());
        worker.register_engine_controls(&endpoint).await.unwrap();
        worker.activate_engine_routes().await;
        ReadinessWorker {
            endpoint,
            worker,
            ready,
            log,
        }
    }

    /// Follow the engine's readiness as a serving worker does, and let the
    /// follower take the receiver and make its first pass before returning.
    async fn start_following(w: &ReadinessWorker) -> tokio::task::JoinHandle<()> {
        let endpoint = w.endpoint.clone();
        let lifecycle = w.worker.engine_route_lifecycle.clone();
        let mutation = w.worker.engine_route_mutation.clone();
        let shutdown = w.worker.engine_route_shutdown.clone();
        let following = tokio::spawn(async move {
            follow_engine_readiness(&endpoint, &lifecycle, &mutation, &shutdown).await
        });
        settle(&w.worker).await;
        following
    }

    /// Let the follower act on what was sent or asked, then wait behind it for
    /// the discovery lock (granted in order), so a check after this sees its
    /// pass.
    async fn settle(worker: &Worker) {
        yield_to_others().await;
        drop(worker.engine_route_mutation.lock().await);
    }

    /// Wait, with a time limit, until a gate step or a held callback is
    /// reached, so a regression fails the test instead of hanging it.
    async fn wait_entered(entered: &Notify) {
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("the call never reached its hold");
    }

    /// Join a task, with a time limit, so a regression fails the test
    /// instead of hanging it.
    async fn join<T>(task: tokio::task::JoinHandle<T>, what: &str) -> T {
        tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .unwrap_or_else(|_| panic!("{what} never finished"))
            .unwrap()
    }

    /// Begin shutting down engine routes, with a time limit.
    async fn shut_down(worker: &Worker) {
        tokio::time::timeout(Duration::from_secs(5), worker.begin_engine_route_shutdown())
            .await
            .expect("shutdown never finished");
    }

    async fn install_gate(worker: &Worker, steps: Vec<GateStep>) -> Arc<DiscoveryGate> {
        let gate = DiscoveryGate::new(steps);
        worker.engine_route_mutation.lock().await.discovery_gate = Some(gate.clone());
        gate
    }

    /// A `Hold` step (before the call) and its two notifies.
    fn hold() -> (GateStep, Arc<Notify>, Arc<Notify>) {
        let (entered, release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        let step = GateStep::Hold {
            entered: entered.clone(),
            release: release.clone(),
        };
        (step, entered, release)
    }

    /// A `HoldAfterCall` step (after the call took effect) and its two
    /// notifies.
    fn hold_after_call() -> (GateStep, Arc<Notify>, Arc<Notify>) {
        let (entered, release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        let step = GateStep::HoldAfterCall {
            entered: entered.clone(),
            release: release.clone(),
        };
        (step, entered, release)
    }

    /// A resume control whose engine call notifies `entered`, then waits for
    /// `release`, while it holds the discovery lock.
    fn held_resume(
        w: &ReadinessWorker,
        entered: Arc<Notify>,
        release: Arc<Notify>,
    ) -> EngineRouteCallback {
        let callback: EngineRouteCallback = Arc::new(move |_| {
            let (entered, release) = (entered.clone(), release.clone());
            Box::pin(async move {
                entered.notify_one();
                release.notified().await;
                Ok(serde_json::json!({"status": "resumed"}))
            })
        });
        wrap_engine_control_callback(
            "resume_generation".to_string(),
            callback,
            EngineKind::Llm(Arc::new(DefaultsEngine)),
            w.endpoint.clone(),
            w.worker.engine_route_lifecycle.clone(),
            w.worker.engine_route_mutation.clone(),
            w.worker.engine_route_shutdown.clone(),
        )
    }

    /// An endpoint whose discovery is the file store, which refuses to remove
    /// an instance that is not there.
    async fn file_store_endpoint(store: &std::path::Path) -> dynamo_runtime::component::Endpoint {
        let config = dynamo_runtime::distributed::DistributedConfig {
            discovery_backend: dynamo_runtime::distributed::DiscoveryBackend::KvStore(
                dynamo_runtime::storage::kv::Selector::File(store.to_path_buf()),
            ),
            ..dynamo_runtime::distributed::DistributedConfig::process_local()
        };
        let drt = dynamo_runtime::DistributedRuntime::new(
            dynamo_runtime::Runtime::from_current().unwrap(),
            config,
        )
        .await
        .unwrap();
        drt.namespace("lifecycle_ns")
            .unwrap()
            .component("lifecycle_comp")
            .unwrap()
            .endpoint("generate")
    }

    /// A worker paused through a control stays out of discovery when the engine
    /// reports ready again; only the resume control returns it.
    #[tokio::test]
    async fn engine_readiness_never_registers_a_control_paused_worker() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;

        control(&w.endpoint, "pause_generation").await;
        settle(&w.worker).await;
        assert_eq!(serving_instances(&w.endpoint).await, 0);
        // The engine withdraws readiness while paused, then reports it again
        // before the operator resumes.
        w.ready.send_replace(false);
        settle(&w.worker).await;
        w.ready.send_replace(true);
        settle(&w.worker).await;
        assert_eq!(
            serving_instances(&w.endpoint).await,
            0,
            "engine readiness must not undo a control pause"
        );

        control(&w.endpoint, "resume_generation").await;
        assert_eq!(serving_instances(&w.endpoint).await, 1);
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// While the engine takes no new requests, a resume control leaves the
    /// worker out of discovery; the engine's return registers it.
    #[tokio::test]
    async fn resume_waits_for_engine_readiness() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;

        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        control(&w.endpoint, "pause_generation").await;
        control(&w.endpoint, "resume_generation").await;
        assert_eq!(
            serving_instances(&w.endpoint).await,
            0,
            "a resume must not register an engine that takes no new requests"
        );

        w.ready.send_replace(true);
        wait_for_serving_instances(&w.endpoint, 1).await;
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// A follower already waiting for the discovery-mutation lock when shutdown
    /// begins never registers the worker, although readiness is back. (A
    /// serving `Worker` drops its follower before shutdown; this covers the
    /// lock and the shutdown token on their own.)
    #[tokio::test]
    async fn engine_readiness_registers_nothing_after_shutdown_begins() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;

        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        let held = w.worker.engine_route_mutation.lock().await;
        w.ready.send_replace(true);
        // The test runtime has one thread, so yielding runs the follower until
        // it waits for the held lock.
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
        assert!(!following.is_finished());
        let shutdown = w.worker.begin_engine_route_shutdown();
        tokio::pin!(shutdown);
        // Shutdown cancels engine routes, then waits for the held lock.
        tokio::time::timeout(Duration::from_millis(50), &mut shutdown)
            .await
            .expect_err("shutdown waits for the held lock");
        drop(held);
        tokio::time::timeout(Duration::from_secs(1), shutdown)
            .await
            .expect("shutdown must not wait for following");
        tokio::time::timeout(Duration::from_secs(1), following)
            .await
            .expect("following must stop once shutdown begins")
            .unwrap();
        assert_eq!(serving_instances(&w.endpoint).await, 0);
    }

    /// The test runtime has one thread, so yielding runs the other tasks until
    /// each waits, for example for a held lock.
    async fn yield_to_others() {
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
    }

    /// Wait for the discovery lock behind the tasks already waiting for it
    /// (the lock is granted in order), then count the serving instances.
    fn probe_discovery(
        worker: &Worker,
        endpoint: &dynamo_runtime::component::Endpoint,
    ) -> tokio::task::JoinHandle<usize> {
        let mutation = worker.engine_route_mutation.clone();
        let endpoint = endpoint.clone();
        tokio::spawn(async move {
            let _held = mutation.lock().await;
            serving_instances(&endpoint).await
        })
    }

    /// While the follower waits for the lock behind a control, readiness turns
    /// `true` and then `false`, and a resume waits behind the follower. The
    /// resume reads the latest value under the lock, so it leaves the endpoint
    /// out of discovery.
    #[tokio::test]
    async fn resume_waits_for_readiness_that_changed_while_following_waited() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        control(&w.endpoint, "pause_generation").await;
        settle(&w.worker).await;

        // The held lock stands for a control that is still running.
        let held = w.worker.engine_route_mutation.lock().await;
        w.ready.send_replace(true);
        yield_to_others().await;
        w.ready.send_replace(false);
        let resume = tokio::spawn({
            let endpoint = w.endpoint.clone();
            async move { control(&endpoint, "resume_generation").await }
        });
        yield_to_others().await;
        let probe = probe_discovery(&w.worker, &w.endpoint);
        yield_to_others().await;
        drop(held);
        join(resume, "the resume").await;
        assert_eq!(
            join(probe, "the probe").await,
            0,
            "a resume must not register an engine whose latest readiness is false"
        );

        w.ready.send_replace(true);
        wait_for_serving_instances(&w.endpoint, 1).await;
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// The follower applies the readiness it reads under the lock, not a value
    /// that changed while it waited for the lock.
    #[tokio::test]
    async fn engine_readiness_never_applies_a_value_that_changed_while_it_waited() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;

        let held = w.worker.engine_route_mutation.lock().await;
        w.ready.send_replace(false);
        yield_to_others().await;
        w.ready.send_replace(true);
        let probe = probe_discovery(&w.worker, &w.endpoint);
        yield_to_others().await;
        drop(held);
        assert_eq!(
            join(probe, "the probe").await,
            1,
            "following must not withdraw an engine whose latest readiness is true"
        );

        // Following still follows.
        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// Readiness that turns "not ready" and back before the follower runs
    /// wakes it once, and it applies the latest value: the endpoint stays.
    #[tokio::test]
    async fn readiness_that_returns_before_the_follower_runs_keeps_the_endpoint() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;

        let held = w.worker.engine_route_mutation.lock().await;
        w.ready.send_replace(false);
        w.ready.send_replace(true);
        yield_to_others().await; // the follower waits first
        let probe = probe_discovery(&w.worker, &w.endpoint);
        yield_to_others().await; // the probe waits second
        drop(held);
        assert_eq!(
            join(probe, "the probe").await,
            1,
            "following must apply the latest readiness, not one it replaced"
        );

        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// Several readiness changes before the follower runs end at the latest
    /// value, here "not ready", which withdraws the endpoint.
    #[tokio::test]
    async fn readiness_that_ends_not_ready_after_several_changes_withdraws() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;

        let held = w.worker.engine_route_mutation.lock().await;
        w.ready.send_replace(false);
        w.ready.send_replace(true);
        w.ready.send_replace(false);
        yield_to_others().await; // the follower waits first
        let probe = probe_discovery(&w.worker, &w.endpoint);
        yield_to_others().await; // the probe waits second
        drop(held);
        assert_eq!(
            join(probe, "the probe").await,
            0,
            "following must apply the latest readiness"
        );

        w.ready.send_replace(true);
        wait_for_serving_instances(&w.endpoint, 1).await;
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// After a resume left registering to the follower, several readiness
    /// changes in a row end at the latest value each time.
    #[tokio::test]
    async fn several_changes_after_a_deferred_resume_end_at_the_latest_value() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        // Neither control makes a discovery call: the endpoint is already
        // out, and the resume reads "not ready".
        control(&w.endpoint, "pause_generation").await;
        control(&w.endpoint, "resume_generation").await;
        assert_eq!(serving_instances(&w.endpoint).await, 0);

        for (values, expected) in [([true, false, true], 1), ([false, true, false], 0)] {
            let held = w.worker.engine_route_mutation.lock().await;
            for value in values {
                w.ready.send_replace(value);
            }
            yield_to_others().await; // the follower waits first
            let probe = probe_discovery(&w.worker, &w.endpoint);
            yield_to_others().await; // the probe waits second
            drop(held);
            assert_eq!(
                join(probe, "the probe").await,
                expected,
                "following must apply the latest of {values:?}"
            );
        }

        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// A resume that takes the discovery lock before the follower has seen
    /// "not ready" leaves the endpoint out; readiness returning registers it.
    #[tokio::test]
    async fn resume_before_the_follower_sees_not_ready_stays_out() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        control(&w.endpoint, "pause_generation").await;
        settle(&w.worker).await;
        assert_eq!(serving_instances(&w.endpoint).await, 0);

        // The held lock stands for a control that is still running.
        let held = w.worker.engine_route_mutation.lock().await;
        let resume = tokio::spawn({
            let endpoint = w.endpoint.clone();
            async move { control_answer(&endpoint, "resume_generation").await }
        });
        yield_to_others().await; // the resume waits first
        let probe = probe_discovery(&w.worker, &w.endpoint);
        yield_to_others().await; // the probe waits second
        w.ready.send_replace(false);
        yield_to_others().await; // the follower waits third
        drop(held);

        let answer = join(resume, "the resume").await;
        assert!(!control_response_is_error(&answer), "{answer}");
        assert_eq!(
            join(probe, "the probe").await,
            0,
            "a resume must not register an engine whose latest readiness is not SERVING"
        );

        w.ready.send_replace(true);
        wait_for_serving_instances(&w.endpoint, 1).await;
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// A resume while the endpoint is in discovery, before the follower has
    /// seen "not ready", leaves the endpoint out: it withdraws it itself.
    #[tokio::test]
    async fn a_resume_before_the_follower_sees_not_ready_withdraws_a_registered_endpoint() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;

        // The held lock stands for a control that is still running.
        let held = w.worker.engine_route_mutation.lock().await;
        let resume = tokio::spawn({
            let endpoint = w.endpoint.clone();
            async move { control_answer(&endpoint, "resume_generation").await }
        });
        yield_to_others().await; // the resume waits first
        let probe = probe_discovery(&w.worker, &w.endpoint);
        yield_to_others().await; // the probe waits second
        w.ready.send_replace(false);
        yield_to_others().await; // the follower waits third
        drop(held);

        let answer = join(resume, "the resume").await;
        assert!(!control_response_is_error(&answer), "{answer}");
        assert_eq!(
            join(probe, "the probe").await,
            0,
            "a resume must not keep an engine whose latest readiness is not SERVING in discovery"
        );

        w.ready.send_replace(true);
        wait_for_serving_instances(&w.endpoint, 1).await;
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// Readiness that turns "not ready" while a resume's engine call runs
    /// keeps the endpoint out: the resume reads it after the call.
    #[tokio::test]
    async fn readiness_lost_during_a_resume_keeps_the_endpoint_out() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        control(&w.endpoint, "pause_generation").await;
        settle(&w.worker).await;
        assert_eq!(serving_instances(&w.endpoint).await, 0);

        let (entered, release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        let resume = held_resume(&w, entered.clone(), release.clone());
        let resume = tokio::spawn(async move { resume(serde_json::json!({})).await.unwrap() });
        wait_entered(&entered).await; // the resume holds the lock, inside the engine call
        let probe = probe_discovery(&w.worker, &w.endpoint);
        yield_to_others().await; // the probe waits first
        w.ready.send_replace(false);
        yield_to_others().await; // the follower waits second
        release.notify_one();

        let answer = join(resume, "the resume").await;
        assert!(!control_response_is_error(&answer), "{answer}");
        assert_eq!(
            join(probe, "the probe").await,
            0,
            "a resume must not register an engine whose readiness turned NOT_SERVING during the resume call"
        );

        w.ready.send_replace(true);
        wait_for_serving_instances(&w.endpoint, 1).await;
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// Readiness that returns while the follower's unregister is in flight
    /// gets another pass, which registers the endpoint again.
    #[tokio::test]
    async fn readiness_back_during_an_unregister_ends_registered() {
        let w = readiness_worker().await;
        let (first, first_entered, first_release) = hold();
        let (second, second_entered, second_release) = hold();
        let gate = install_gate(&w.worker, vec![first, second]).await;
        let following = start_following(&w).await;

        w.ready.send_replace(false);
        wait_entered(&first_entered).await; // the unregister is in flight
        w.ready.send_replace(true);
        first_release.notify_one();
        wait_entered(&second_entered).await; // another pass started a register
        second_release.notify_one();
        settle(&w.worker).await;

        assert_eq!(gate.attempts(), [false, true]);
        assert_eq!(serving_instances(&w.endpoint).await, 1);
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// Readiness lost while the follower's register is in flight gets another
    /// pass, which withdraws the endpoint again.
    #[tokio::test]
    async fn readiness_lost_during_a_register_ends_withdrawn() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        let (first, first_entered, first_release) = hold();
        let (second, second_entered, second_release) = hold();
        let gate = install_gate(&w.worker, vec![first, second]).await;

        w.ready.send_replace(true);
        wait_entered(&first_entered).await; // the register is in flight
        w.ready.send_replace(false);
        // The register lands: for a moment the endpoint is in while readiness
        // is "not ready".
        first_release.notify_one();
        wait_entered(&second_entered).await; // another pass started an unregister
        second_release.notify_one();
        settle(&w.worker).await;

        assert_eq!(gate.attempts(), [true, false]);
        assert_eq!(serving_instances(&w.endpoint).await, 0);
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// Readiness lost while a resume's register is in flight: the resume
    /// answers OK, and the follower's next pass withdraws the endpoint.
    #[tokio::test]
    async fn readiness_lost_during_a_resume_register_ends_withdrawn() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        control(&w.endpoint, "pause_generation").await;
        settle(&w.worker).await;
        let (step, entered, release) = hold();
        let gate = install_gate(&w.worker, vec![step]).await;

        let resume = tokio::spawn({
            let endpoint = w.endpoint.clone();
            async move { control_answer(&endpoint, "resume_generation").await }
        });
        wait_entered(&entered).await; // the resume read "ready"; its register is in flight
        w.ready.send_replace(false);
        release.notify_one();

        let answer = join(resume, "the resume").await;
        assert!(!control_response_is_error(&answer), "{answer}");
        wait_for_serving_instances(&w.endpoint, 0).await;
        assert_eq!(gate.attempts(), [true, false]);
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// A follower change that fails leaves discovery as it was, and the
    /// follower makes it again after the retry interval.
    #[tokio::test]
    async fn a_failed_follower_change_is_retried_until_discovery_matches() {
        let w = readiness_worker().await;
        let gate = install_gate(&w.worker, vec![GateStep::Fail]).await;
        let following = start_following(&w).await;
        tokio::time::pause();

        w.ready.send_replace(false);
        settle(&w.worker).await;
        // Nothing went idle since the pause, so the retry timer has not fired.
        assert_eq!(gate.attempts(), [false]);
        assert_eq!(
            serving_instances(&w.endpoint).await,
            1,
            "a failed unregister leaves the endpoint where it was"
        );

        // Virtual time: the runtime goes idle and the clock jumps to the
        // follower's retry timer.
        tokio::time::sleep(READINESS_RETRY_INTERVAL).await;
        settle(&w.worker).await;
        assert_eq!(gate.attempts(), [false, false]);
        assert_eq!(serving_instances(&w.endpoint).await, 0);

        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// A follower unregister that failed leaves discovery unknown, so a pause
    /// right after still makes its own unregister call.
    #[tokio::test]
    async fn a_pause_after_a_failed_follower_change_still_unregisters() {
        let w = readiness_worker().await;
        let gate = install_gate(&w.worker, vec![GateStep::Fail]).await;
        let following = start_following(&w).await;
        tokio::time::pause();

        w.ready.send_replace(false);
        settle(&w.worker).await;
        assert_eq!(serving_instances(&w.endpoint).await, 1);

        // Nothing goes idle, so the retry timer cannot fire first.
        control(&w.endpoint, "pause_generation").await;
        assert_eq!(serving_instances(&w.endpoint).await, 0);
        settle(&w.worker).await;
        assert_eq!(
            gate.attempts(),
            [false, false],
            "the pause must make its own unregister call"
        );

        control(&w.endpoint, "resume_generation").await;
        assert_eq!(
            serving_instances(&w.endpoint).await,
            0,
            "the live readiness is still not SERVING"
        );
        w.ready.send_replace(true);
        wait_for_serving_instances(&w.endpoint, 1).await;
        assert_eq!(gate.attempts(), [false, false, true]);
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// A pause whose unregister fails answers the error and never reaches the
    /// engine. It holds nothing: the follower makes the call for the wanted
    /// state again, and readiness alone still moves the endpoint.
    #[tokio::test]
    async fn a_pause_whose_unregister_fails_does_not_run_and_changes_nothing() {
        let w = readiness_worker().await;
        let gate = install_gate(&w.worker, vec![GateStep::Fail]).await;
        let following = start_following(&w).await;

        let answer = control_answer(&w.endpoint, "pause_generation").await;
        assert!(control_response_is_error(&answer), "{answer}");
        assert!(
            answer["message"].as_str().is_some_and(|message| message
                .contains("failed to unregister endpoint before /engine/control/pause_generation")),
            "{answer}"
        );
        // The follower's pass that the pause asked for registers again,
        // because the failed call's outcome is unknown.
        settle(&w.worker).await;
        assert!(!w.log.lock().unwrap().contains(&"engine_control"));
        assert_eq!(serving_instances(&w.endpoint).await, 1);
        assert_eq!(gate.attempts(), [false, true]);

        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        // No hold was left behind: readiness alone returns the endpoint.
        w.ready.send_replace(true);
        wait_for_serving_instances(&w.endpoint, 1).await;
        assert_eq!(gate.attempts(), [false, true, false, true]);
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// A resume whose register fails answers with the error, and the
    /// follower, asked before the call, registers the endpoint at once.
    #[tokio::test]
    async fn a_resume_whose_register_fails_answers_the_error_and_following_retries() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        control(&w.endpoint, "pause_generation").await;
        settle(&w.worker).await;
        let gate = install_gate(&w.worker, vec![GateStep::Fail]).await;

        let answer = control_answer(&w.endpoint, "resume_generation").await;
        assert!(control_response_is_error(&answer), "{answer}");
        let message = answer["message"].as_str().unwrap_or_default();
        assert!(
            message.contains(
                "engine resumed but re-registration failed after /engine/control/resume_generation"
            ) && message.contains("retry /engine/control/resume_generation to rejoin discovery"),
            "{answer}"
        );
        // No readiness change and no retry timer: only the resume's request
        // for a pass registers the endpoint.
        wait_for_serving_instances(&w.endpoint, 1).await;
        assert_eq!(gate.attempts(), [true, true]);
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// Without readiness there is no follower: a resume whose register fails
    /// answers with the error, and retrying the resume registers, as before.
    #[tokio::test]
    async fn without_readiness_a_failed_resume_register_waits_for_a_retried_resume() {
        let (endpoint, worker) = pausable_worker().await;
        control(&endpoint, "pause_generation").await;
        let gate = install_gate(&worker, vec![GateStep::Fail]).await;

        let answer = control_answer(&endpoint, "resume_generation").await;
        assert!(control_response_is_error(&answer), "{answer}");
        assert_eq!(serving_instances(&endpoint).await, 0);
        control(&endpoint, "resume_generation").await;
        assert_eq!(serving_instances(&endpoint).await, 1);
        assert_eq!(gate.attempts(), [true, true]);
        worker.begin_engine_route_shutdown().await;
    }

    /// A follower change that took effect and then failed leaves discovery
    /// unknown, so the next pass makes its call even when readiness has
    /// already turned back.
    #[tokio::test]
    async fn a_change_that_took_effect_but_failed_is_made_again() {
        let w = readiness_worker().await;
        let gate = install_gate(&w.worker, vec![GateStep::FailAfterCall]).await;
        let following = start_following(&w).await;
        tokio::time::pause();

        w.ready.send_replace(false);
        settle(&w.worker).await; // the unregister took effect, then failed
        assert_eq!(serving_instances(&w.endpoint).await, 0);

        // Readiness returns before the retry timer, as when vLLM's readiness
        // watch reconnects. Nothing goes idle, so only the change wakes the
        // follower.
        w.ready.send_replace(true);
        settle(&w.worker).await;
        assert_eq!(gate.attempts(), [false, true]);
        assert_eq!(
            serving_instances(&w.endpoint).await,
            1,
            "a call whose outcome is unknown must be made again"
        );

        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// A resume that reads "not ready" while the endpoint is still in (the
    /// follower's unregister failed), and fails to withdraw it, answers OK;
    /// the follower, asked before the call, withdraws it at once.
    #[tokio::test]
    async fn a_resume_that_cannot_withdraw_a_lagging_endpoint_answers_ok_and_following_retries() {
        let w = readiness_worker().await;
        let gate = install_gate(&w.worker, vec![GateStep::Fail, GateStep::Fail]).await;
        let following = start_following(&w).await;
        tokio::time::pause();

        w.ready.send_replace(false);
        settle(&w.worker).await; // the follower's unregister failed; its timer is armed
        assert_eq!(serving_instances(&w.endpoint).await, 1);

        let answer = control_answer(&w.endpoint, "resume_generation").await;
        assert!(!control_response_is_error(&answer), "{answer}");
        assert_eq!(serving_instances(&w.endpoint).await, 1);
        // Nothing went idle, so the retry timer has not fired: only the
        // resume's request for a pass withdraws the endpoint.
        settle(&w.worker).await;
        assert_eq!(serving_instances(&w.endpoint).await, 0);
        assert_eq!(gate.attempts(), [false, false, false]);

        w.ready.send_replace(true);
        wait_for_serving_instances(&w.endpoint, 1).await;
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// Without readiness, a resume whose register took effect but failed
    /// leaves discovery unknown, so the next pause still unregisters.
    #[tokio::test]
    async fn without_readiness_a_pause_after_a_register_that_took_effect_but_failed_unregisters() {
        let (endpoint, worker) = pausable_worker().await;
        control(&endpoint, "pause_generation").await;
        let gate = install_gate(&worker, vec![GateStep::FailAfterCall]).await;

        let answer = control_answer(&endpoint, "resume_generation").await;
        assert!(control_response_is_error(&answer), "{answer}");
        assert_eq!(
            serving_instances(&endpoint).await,
            1,
            "the register took effect"
        );
        control(&endpoint, "pause_generation").await;
        assert_eq!(
            serving_instances(&endpoint).await,
            0,
            "a paused engine must not stay in discovery"
        );
        assert_eq!(gate.attempts(), [true, false]);
        worker.begin_engine_route_shutdown().await;
    }

    /// A second pause-type control while the endpoint is already out of
    /// discovery does not remove it again, so it also succeeds on a store that
    /// refuses to remove a missing instance.
    #[tokio::test]
    async fn two_pause_controls_in_a_row_on_a_file_store_both_succeed() {
        let store = tempfile::tempdir().unwrap();
        let endpoint = file_store_endpoint(store.path()).await;
        endpoint.register_endpoint_instance().await.unwrap();
        let (engine, log) = HandoffMockEngine::new(
            false,
            vec![
                "pause_generation".to_string(),
                "sleep".to_string(),
                "resume_generation".to_string(),
            ],
            Vec::new(),
        );
        let worker = Worker::new(engine, WorkerConfig::default());
        worker.register_engine_controls(&endpoint).await.unwrap();
        worker.activate_engine_routes().await;

        control(&endpoint, "pause_generation").await;
        wait_for_serving_instances(&endpoint, 0).await;
        control(&endpoint, "sleep").await;
        let engine_calls = log
            .lock()
            .unwrap()
            .iter()
            .filter(|call| **call == "engine_control")
            .count();
        assert_eq!(engine_calls, 2, "both controls reach the engine");
        control(&endpoint, "resume_generation").await;
        wait_for_serving_instances(&endpoint, 1).await;
        worker.begin_engine_route_shutdown().await;
        endpoint.drt().shutdown();
    }

    /// An engine that drops its readiness sender while ready stops the
    /// following and leaves the endpoint in; the controls still work, on the
    /// last value.
    #[tokio::test]
    async fn a_dropped_readiness_sender_while_ready_keeps_the_endpoint() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        let ReadinessWorker {
            endpoint,
            worker,
            ready,
            ..
        } = w;
        drop(ready);

        tokio::time::timeout(Duration::from_secs(1), following)
            .await
            .expect("following must stop once the sender drops")
            .unwrap();
        assert_eq!(serving_instances(&endpoint).await, 1);
        control(&endpoint, "pause_generation").await;
        assert_eq!(serving_instances(&endpoint).await, 0);
        control(&endpoint, "resume_generation").await;
        assert_eq!(serving_instances(&endpoint).await, 1);
        worker.begin_engine_route_shutdown().await;
    }

    /// A sender dropped while the endpoint is withdrawn leaves it out: the
    /// last value, "not ready", stays in force, so a resume does not register.
    #[tokio::test]
    async fn a_dropped_readiness_sender_while_withdrawn_keeps_the_endpoint_out() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        let ReadinessWorker {
            endpoint,
            worker,
            ready,
            ..
        } = w;
        drop(ready);

        tokio::time::timeout(Duration::from_secs(1), following)
            .await
            .expect("following must stop once the sender drops")
            .unwrap();
        control(&endpoint, "resume_generation").await;
        assert_eq!(serving_instances(&endpoint).await, 0);
        worker.begin_engine_route_shutdown().await;
    }

    /// A value sent right before the sender drops is still applied before the
    /// following stops.
    #[tokio::test]
    async fn a_value_sent_just_before_the_sender_drops_is_applied() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        let ReadinessWorker {
            endpoint,
            worker,
            ready,
            ..
        } = w;
        ready.send_replace(false);
        drop(ready);

        tokio::time::timeout(Duration::from_secs(1), following)
            .await
            .expect("following must stop once the sender drops")
            .unwrap();
        assert_eq!(serving_instances(&endpoint).await, 0);
        worker.begin_engine_route_shutdown().await;
    }

    /// A sender dropped right after a failed call does not end the following
    /// at once: the follower retries the call on its schedule, with the last
    /// value in force, and stops only once it succeeds.
    #[tokio::test]
    async fn a_dropped_readiness_sender_after_a_failed_call_retries_it_first() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        let gate = install_gate(&w.worker, vec![GateStep::Fail]).await;
        let ReadinessWorker {
            endpoint,
            worker,
            ready,
            ..
        } = w;
        ready.send_replace(false);
        settle(&worker).await; // the follower's unregister fails
        assert_eq!(gate.attempts(), [false]);
        assert_eq!(serving_instances(&endpoint).await, 1);
        drop(ready);

        join(following, "the follower").await;
        assert_eq!(
            gate.attempts(),
            [false, false],
            "the failed unregister must be retried before following stops"
        );
        assert_eq!(serving_instances(&endpoint).await, 0);
        shut_down(&worker).await;
    }

    /// Shutdown during the follower's register cancels it: nothing registers.
    #[tokio::test]
    async fn shutdown_during_a_follower_register_registers_nothing() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        w.ready.send_replace(false);
        wait_for_serving_instances(&w.endpoint, 0).await;
        let (step, entered, release) = hold();
        let gate = install_gate(&w.worker, vec![step]).await;

        w.ready.send_replace(true);
        wait_entered(&entered).await; // the register waits before discovery
        tokio::time::timeout(
            Duration::from_secs(1),
            w.worker.begin_engine_route_shutdown(),
        )
        .await
        .expect("shutdown must cancel the register in flight");
        tokio::time::timeout(Duration::from_secs(1), following)
            .await
            .expect("following must stop once shutdown begins")
            .unwrap();
        release.notify_one();
        yield_to_others().await;

        assert_eq!(gate.attempts(), [true]);
        assert_eq!(serving_instances(&w.endpoint).await, 0);
    }

    /// Shutdown during a resume's register cancels it: the resume answers
    /// that the worker is shutting down, and nothing registers.
    #[tokio::test]
    async fn shutdown_during_a_resume_register_registers_nothing() {
        let (endpoint, worker) = pausable_worker().await;
        control(&endpoint, "pause_generation").await;
        let (step, entered, release) = hold();
        let gate = install_gate(&worker, vec![step]).await;

        let resume = tokio::spawn({
            let endpoint = endpoint.clone();
            async move { control_answer(&endpoint, "resume_generation").await }
        });
        wait_entered(&entered).await; // the register waits before discovery
        tokio::time::timeout(Duration::from_secs(1), worker.begin_engine_route_shutdown())
            .await
            .expect("shutdown must cancel the register in flight");
        let answer = join(resume, "the resume").await;
        assert!(control_response_is_error(&answer), "{answer}");
        assert!(
            answer["message"]
                .as_str()
                .is_some_and(|message| message.contains("shutting down")),
            "{answer}"
        );
        release.notify_one();
        yield_to_others().await;

        assert_eq!(gate.attempts(), [true]);
        assert_eq!(serving_instances(&endpoint).await, 0);
    }

    /// A pause whose client goes away after its unregister took effect holds
    /// nothing: the follower registers the endpoint again, and the engine
    /// call never ran.
    #[tokio::test]
    async fn a_pause_dropped_after_its_unregister_took_effect_returns_the_endpoint() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        let (step, entered, _release) = hold_after_call();
        let gate = install_gate(&w.worker, vec![step]).await;

        let pause = tokio::spawn({
            let endpoint = w.endpoint.clone();
            async move { control_answer(&endpoint, "pause_generation").await }
        });
        wait_entered(&entered).await; // the unregister took effect
        assert_eq!(serving_instances(&w.endpoint).await, 0);
        pause.abort(); // as the HTTP server does when the client disconnects
        settle(&w.worker).await;

        assert!(pause.await.unwrap_err().is_cancelled());
        assert_eq!(
            serving_instances(&w.endpoint).await,
            1,
            "a dropped pause must not leave the endpoint out while the engine serves"
        );
        assert_eq!(gate.attempts(), [false, true]);
        assert!(!w.log.lock().unwrap().contains(&"engine_control"));
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// A resume whose client goes away while its register waits has already
    /// cleared its hold: the follower, asked before the call, registers the
    /// endpoint.
    #[tokio::test]
    async fn a_resume_dropped_before_its_register_leaves_following_to_register() {
        let w = readiness_worker().await;
        let following = start_following(&w).await;
        control(&w.endpoint, "pause_generation").await;
        settle(&w.worker).await;
        let (step, entered, _release) = hold();
        let gate = install_gate(&w.worker, vec![step]).await;

        let resume = tokio::spawn({
            let endpoint = w.endpoint.clone();
            async move { control_answer(&endpoint, "resume_generation").await }
        });
        wait_entered(&entered).await; // the register waits before discovery
        resume.abort(); // as the HTTP server does when the client disconnects
        settle(&w.worker).await;

        assert!(resume.await.unwrap_err().is_cancelled());
        assert_eq!(
            serving_instances(&w.endpoint).await,
            1,
            "a dropped resume must leave registering to the follower"
        );
        assert_eq!(gate.attempts(), [true, true]);
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// The trait default reports no readiness, so the `Worker` follows nothing
    /// for an engine that does not opt in.
    #[test]
    fn llm_engine_reports_no_readiness_by_default() {
        assert!(
            EngineKind::Llm(Arc::new(DefaultsEngine))
                .readiness()
                .is_none()
        );
    }

    /// Assemble a worker whose engine supplies no health-check payload — the
    /// `LLMEngine` trait default — over the in-memory discovery runtime, and
    /// hand back the health handle the runtime's health route reads. With no
    /// payload there is no canary target, so the route resolves to whichever of
    /// the remaining branches the caller's environment selects.
    async fn payload_free_serving_worker() -> (
        dynamo_runtime::component::Endpoint,
        Arc<parking_lot::Mutex<dynamo_runtime::SystemHealth>>,
        Worker,
        EngineConfig,
    ) {
        let endpoint = test_local_endpoint().await;
        let system_health = endpoint.drt().system_health();
        let worker = Worker::new(Arc::new(DefaultsEngine), WorkerConfig::default());
        let engine_config = EngineConfig {
            model: "payload-free-mock".to_string(),
            ..EngineConfig::default()
        };
        (endpoint, system_health, worker, engine_config)
    }

    async fn health_reaches(
        system_health: &Arc<parking_lot::Mutex<dynamo_runtime::SystemHealth>>,
        expected: bool,
    ) -> bool {
        for _ in 0..600 {
            if system_health.lock().get_health_status().0 == expected {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        false
    }

    /// `DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS` as the operator renders it on a
    /// worker base container. Selects the endpoint-health branch of
    /// `SystemHealth::get_health_status`; absent, the process-wide fallback
    /// branch runs instead, which is the shape a failover engine container gets.
    const WORKER_CONTAINER_ENDPOINT_HEALTH: &str = r#"["generate"]"#;

    /// Read the runtime's health route the way an orchestrator probe does, and
    /// return the two things a probe acts on: the HTTP status and the `status`
    /// field of the body.
    async fn probe_health_route(client: &reqwest::Client, url: &str) -> (u16, String) {
        let response = client
            .get(url)
            .send()
            .await
            .expect("health route must answer");
        let status = response.status().as_u16();
        let body: serde_json::Value = response
            .json()
            .await
            .expect("health route must return a JSON body");
        let reported = body["status"].as_str().unwrap_or_default().to_string();
        (status, reported)
    }

    async fn health_route_reaches(client: &reqwest::Client, url: &str, expected: u16) -> bool {
        for _ in 0..600 {
            if probe_health_route(client, url).await.0 == expected {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        false
    }

    /// Run `case` under each health-route shape the operator renders, so a
    /// readiness write that lands on only one layer of the cascade fails here.
    async fn with_each_health_route_shape<F, Fut>(case: F)
    where
        F: Fn() -> Fut,
        Fut: std::future::Future<Output = ()>,
    {
        use dynamo_runtime::config::environment_names::runtime::system::DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS;

        for endpoint_health in [None, Some(WORKER_CONTAINER_ENDPOINT_HEALTH)] {
            temp_env::async_with_vars(
                [(DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS, endpoint_health)],
                case(),
            )
            .await;
        }
    }

    /// A pause control leaves the endpoint out of discovery, so readiness must
    /// be withdrawn with it and restored only once a resume control has
    /// re-registered.
    #[tokio::test]
    #[serial_test::serial]
    async fn engine_controls_track_readiness_with_discovery() {
        with_each_health_route_shape(engine_controls_track_readiness_case).await;
    }

    async fn engine_controls_track_readiness_case() {
        let endpoint = test_local_endpoint().await;
        let system_health = endpoint.drt().system_health();
        let (engine, _) = HandoffMockEngine::new(
            false,
            vec!["sleep".to_string(), "wake_up".to_string()],
            Vec::new(),
        );
        let worker = Worker::new(engine, WorkerConfig::default());
        worker.register_engine_controls(&endpoint).await.unwrap();
        worker.activate_engine_routes().await;
        endpoint.register_endpoint_instance().await.unwrap();
        set_worker_health(&endpoint, HealthStatus::Ready);

        let routes = endpoint.drt().engine_routes();
        let response = routes.get("control/sleep").unwrap()(serde_json::json!({}))
            .await
            .unwrap();
        assert_eq!(response, serde_json::json!({"status": "paused"}));
        assert!(
            !system_health.lock().get_health_status().0,
            "an unregistered worker must not keep reporting ready"
        );

        let response = routes.get("control/wake_up").unwrap()(serde_json::json!({}))
            .await
            .unwrap();
        assert_eq!(response, serde_json::json!({"status": "awake"}));
        assert!(
            system_health.lock().get_health_status().0,
            "a re-registered worker must report ready again"
        );

        worker.begin_engine_route_shutdown().await;
    }

    /// A resume that withdraws the endpoint before following starts can be
    /// followed by the start-up Ready write. The follower's first pass then
    /// sets health from what discovery holds.
    #[tokio::test]
    #[serial_test::serial]
    async fn the_first_following_pass_sets_health_from_discovery() {
        with_each_health_route_shape(first_following_pass_health_case).await;
    }

    async fn first_following_pass_health_case() {
        let w = readiness_worker().await;
        let system_health = w.endpoint.drt().system_health();
        w.ready.send_replace(false);
        control(&w.endpoint, "resume_generation").await;
        assert_eq!(serving_instances(&w.endpoint).await, 0);
        // Stands for the start-up health write, which comes after the resume.
        set_worker_health(&w.endpoint, HealthStatus::Ready);
        assert!(system_health.lock().get_health_status().0);

        let following = start_following(&w).await;
        assert!(
            health_reaches(&system_health, false).await,
            "a withdrawn worker must not keep reporting ready"
        );
        assert_eq!(serving_instances(&w.endpoint).await, 0);
        shut_down(&w.worker).await;
        join(following, "the follower").await;
    }

    /// The canary-backed row: with verification enabled and a target registered,
    /// a resume must not publish endpoint readiness on the worker's say-so. This
    /// is the one configuration where writing `Ready` straight to the endpoint
    /// layer would differ from deferring to `set_endpoint_registered`.
    #[tokio::test]
    #[serial_test::serial]
    async fn resume_defers_to_the_canary_when_a_target_is_registered() {
        temp_env::async_with_vars(
            [("DYN_HEALTH_CHECK_ENABLED", Some("true"))],
            resume_defers_to_the_canary_case(),
        )
        .await;
    }

    async fn resume_defers_to_the_canary_case() {
        let endpoint = test_local_endpoint().await;
        let system_health = endpoint.drt().system_health();
        assert!(
            system_health.lock().health_check_enabled(),
            "this case is only meaningful with canary verification enabled"
        );
        let instance = dynamo_runtime::component::Instance {
            component: endpoint.component().name().to_string(),
            endpoint: endpoint.name().to_string(),
            namespace: "lifecycle_ns".to_string(),
            instance_id: 1,
            transport: dynamo_runtime::component::TransportType::Tcp("127.0.0.1:0".to_string()),
            device_type: None,
            request_plane_codec: None,
        };
        system_health.lock().register_health_check_target(
            endpoint.name(),
            instance,
            serde_json::json!({}),
        );

        let (engine, _) = HandoffMockEngine::new(
            false,
            vec!["sleep".to_string(), "wake_up".to_string()],
            Vec::new(),
        );
        let worker = Worker::new(engine, WorkerConfig::default());
        worker.register_engine_controls(&endpoint).await.unwrap();
        worker.activate_engine_routes().await;
        endpoint.register_endpoint_instance().await.unwrap();

        // The worker asserting readiness must not override an unverified canary.
        set_worker_health(&endpoint, HealthStatus::Ready);
        assert!(
            !system_health.lock().get_health_status().0,
            "a canary-backed endpoint must wait for verification, not the worker"
        );

        // Stand in for a successful canary probe.
        system_health
            .lock()
            .set_endpoint_health_status(endpoint.name(), HealthStatus::Ready);
        assert!(system_health.lock().get_health_status().0);

        let routes = endpoint.drt().engine_routes();
        routes.get("control/sleep").unwrap()(serde_json::json!({}))
            .await
            .unwrap();
        assert!(
            !system_health.lock().get_health_status().0,
            "a paused worker must not keep reporting ready"
        );

        routes.get("control/wake_up").unwrap()(serde_json::json!({}))
            .await
            .unwrap();
        assert!(
            !system_health.lock().get_health_status().0,
            "resume must leave readiness to the canary while a target is registered"
        );

        system_health
            .lock()
            .set_endpoint_health_status(endpoint.name(), HealthStatus::Ready);
        assert!(
            system_health.lock().get_health_status().0,
            "the canary's verification is what restores readiness"
        );

        worker.begin_engine_route_shutdown().await;
    }

    #[derive(Default)]
    struct LostEngineState {
        lost: CancellationToken,
        cleanup_calls: std::sync::atomic::AtomicUsize,
    }

    impl LostEngineState {
        fn config() -> EngineConfig {
            EngineConfig {
                model: "lost-mock".to_string(),
                ..EngineConfig::default()
            }
        }

        fn cleanup(&self) {
            self.cleanup_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }

        async fn engine_lost(&self) -> DynamoError {
            self.lost.cancelled().await;
            DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::EngineShutdown))
                .message("synthetic engine loss")
                .build()
        }
    }

    async fn lost_engine_stops_the_worker(worker: Worker, engine: &LostEngineState) {
        let runtime = dynamo_runtime::Runtime::from_current().unwrap();
        let config = dynamo_runtime::distributed::DistributedConfig::process_local();
        let drt = DistributedRuntime::new(runtime, config).await.unwrap();
        let query = DiscoveryQuery::Endpoint {
            namespace: worker.config.namespace.clone(),
            component: worker.config.component.clone(),
            endpoint: worker.config.endpoint.clone(),
        };
        let shutdown = CancellationToken::new();
        let run = tokio::spawn(worker.run_with_drt(drt.clone(), shutdown.clone()));
        tokio::time::timeout(Duration::from_secs(30), async {
            while drt
                .discovery()
                .list(query.clone())
                .await
                .unwrap()
                .is_empty()
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("worker registers its endpoint");

        engine.lost.cancel();
        let error = tokio::time::timeout(Duration::from_secs(30), run)
            .await
            .expect("a lost engine stops the worker")
            .unwrap()
            .expect_err("a lost engine fails the worker");
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::EngineShutdown)
        );
        assert!(
            error.to_string().contains("synthetic engine loss"),
            "{error}"
        );
        assert!(
            drt.discovery().list(query).await.unwrap().is_empty(),
            "a lost engine must leave no endpoint"
        );
        assert_eq!(
            engine
                .cleanup_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        assert!(shutdown.is_cancelled(), "engine loss uses the SIGTERM path");
    }

    struct LostEngine(Arc<LostEngineState>);

    #[async_trait]
    impl LLMEngine for LostEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(LostEngineState::config())
        }

        async fn generate(
            &self,
            _request: PreprocessedRequest,
            _ctx: crate::engine::GenerateContext,
        ) -> Result<
            BoxStream<'static, Result<crate::engine::LLMEngineOutput, DynamoError>>,
            DynamoError,
        > {
            unreachable!("not used in engine-loss tests")
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            self.0.cleanup();
            Ok(())
        }

        async fn engine_lost(&self) -> DynamoError {
            self.0.engine_lost().await
        }
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn connection_loss_before_registration_never_advertises_the_worker() {
        temp_env::async_with_vars([(GRACE_PERIOD_ENV, Some("0"))], async {
            let store = tempfile::tempdir().unwrap();
            let endpoint = file_store_endpoint(store.path()).await;
            let drt = endpoint.drt().clone();
            let state = Arc::new(LostEngineState::default());
            let mut worker =
                Worker::new(Arc::new(LostEngine(state.clone())), WorkerConfig::default());
            worker.connection_scoped = true;
            // Hold the readiness decision until the worker has observed engine loss.
            let hold = worker.engine_route_mutation.clone().lock_owned().await;
            let stop = CancellationToken::new();
            let task =
                tokio::spawn(worker.drive(drt.runtime().clone(), Some(drt.clone()), stop.clone()));
            tokio::time::timeout(Duration::from_secs(5), async {
                while drt.engine_routes().get(MODEL_TAINT_UPDATE_ROUTE).is_none() {
                    tokio::task::yield_now().await;
                }
                state.lost.cancel();
                stop.cancelled().await;
            })
            .await
            .unwrap();
            drop(hold);
            let outcome = tokio::time::timeout(Duration::from_secs(15), task)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert!(matches!(outcome, ConnectionExit::EngineLost { .. }));
            // Registration creates the bucket even if cleanup immediately removes the entry.
            assert!(!store.path().join("v1/instances").exists());
            assert!(
                drt.discovery()
                    .list(DiscoveryQuery::AllModels)
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(
                state
                    .cleanup_calls
                    .load(std::sync::atomic::Ordering::SeqCst),
                1
            );
        })
        .await;
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn connection_teardown_distinguishes_missing_endpoint_from_failed_removal() {
        temp_env::async_with_vars([(GRACE_PERIOD_ENV, Some("0"))], async {
            for failed in [false, true] {
                let store = tempfile::tempdir().unwrap();
                let endpoint = file_store_endpoint(store.path()).await;
                let drt = endpoint.drt().clone();
                let state = Arc::new(LostEngineState::default());
                let worker = Worker::new(
                    Arc::new(LostEngine(state.clone())),
                    WorkerConfig {
                        namespace: endpoint.id().namespace,
                        component: endpoint.id().component,
                        ..Default::default()
                    },
                );
                let task = tokio::spawn(async move {
                    worker
                        .run_connection(drt, &CancellationToken::new(), false)
                        .await
                });
                wait_for_serving_instances(&endpoint, 1).await;
                if failed {
                    // Make the discovery bucket inaccessible while leaving the record intact.
                    std::fs::rename(
                        store.path().join("v1/instances"),
                        store.path().join("offline"),
                    )
                    .unwrap();
                } else {
                    endpoint.unregister_endpoint_instance().await.unwrap();
                }
                state.lost.cancel();
                let outcome = tokio::time::timeout(Duration::from_secs(15), task)
                    .await
                    .unwrap()
                    .unwrap();
                if failed {
                    assert!(
                        outcome
                            .unwrap_err()
                            .to_string()
                            .contains("stop primary endpoint")
                    );
                } else {
                    assert!(matches!(outcome, Ok(ConnectionExit::EngineLost { .. })));
                }
                assert_eq!(
                    state
                        .cleanup_calls
                        .load(std::sync::atomic::Ordering::SeqCst),
                    1
                );
                assert!(
                    endpoint
                        .drt()
                        .discovery()
                        .list(DiscoveryQuery::AllModels)
                        .await
                        .unwrap()
                        .is_empty()
                );
            }
        })
        .await;
    }

    #[tokio::test]
    async fn connection_teardown_reports_failed_kv_source_removal() {
        let store = tempfile::tempdir().unwrap();
        let endpoint = file_store_endpoint(store.path()).await;
        let mut publisher = crate::kv_publisher::KvEventPublisher::new_with_local_indexer(
            endpoint.clone(),
            4,
            None,
            true,
            0,
            None,
        )
        .unwrap();
        tokio::time::timeout(Duration::from_secs(5), publisher.ready())
            .await
            .unwrap()
            .unwrap();
        std::fs::rename(
            store.path().join("v1/event_sources"),
            store.path().join("offline"),
        )
        .unwrap();
        let result = tokio::time::timeout(Duration::from_secs(5), publisher.stop_and_wait())
            .await
            .unwrap();
        assert!(result.is_err());
        assert!(
            endpoint
                .drt()
                .discovery()
                .list(DiscoveryQuery::AllEndpoints)
                .await
                .unwrap()
                .is_empty()
        );
    }

    /// A lost engine withdraws the serving worker, runs cleanup, and makes the
    /// worker return the engine's error.
    #[tokio::test]
    #[serial_test::serial]
    async fn lost_engine_withdraws_the_worker_and_returns_its_error() {
        let state = Arc::new(LostEngineState::default());
        let worker = Worker::new(Arc::new(LostEngine(state.clone())), WorkerConfig::default());
        lost_engine_stops_the_worker(worker, &state).await;
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn lost_raw_engine_withdraws_the_worker_and_returns_its_error() {
        struct LostRawEngine(Arc<LostEngineState>);

        #[async_trait]
        impl RawEngine for LostRawEngine {
            async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
                Ok(LostEngineState::config())
            }

            async fn generate(
                &self,
                _request: serde_json::Value,
                _ctx: crate::engine::GenerateContext,
            ) -> Result<BoxStream<'static, Result<serde_json::Value, DynamoError>>, DynamoError>
            {
                unreachable!("not used in engine-loss tests")
            }

            async fn cleanup(&self) -> Result<(), DynamoError> {
                self.0.cleanup();
                Ok(())
            }

            async fn engine_lost(&self) -> DynamoError {
                self.0.engine_lost().await
            }
        }

        let state = Arc::new(LostEngineState::default());
        let config = WorkerConfig {
            model_input: ModelInput::Text,
            endpoint_types: "images".to_string(),
            ..WorkerConfig::default()
        };
        let worker = Worker::new_raw(Arc::new(LostRawEngine(state.clone())), config);
        lost_engine_stops_the_worker(worker, &state).await;
    }

    /// Ensures a payload-free Rust backend publishes readiness while it is
    /// serviceable and withdraws it again on shutdown.
    #[tokio::test]
    #[serial_test::serial]
    async fn shutdown_returns_the_serving_worker_to_not_ready() {
        with_each_health_route_shape(shutdown_returns_the_serving_worker_to_not_ready_case).await;
    }

    async fn shutdown_returns_the_serving_worker_to_not_ready_case() {
        let (endpoint, system_health, mut worker, engine_config) =
            payload_free_serving_worker().await;

        let shutdown = CancellationToken::new();
        let serve = tokio::spawn({
            let shutdown = shutdown.clone();
            async move {
                worker
                    .serve_with_orchestrator(&engine_config, endpoint, shutdown)
                    .await
            }
        });

        let became_ready = health_reaches(&system_health, true).await;
        shutdown.cancel();
        let outcome = tokio::time::timeout(Duration::from_secs(120), serve)
            .await
            .expect("serve loop must finish after shutdown");
        assert!(
            became_ready,
            "shutdown case needs a ready worker to start from; serve loop returned {outcome:?}"
        );
        assert!(
            !system_health.lock().get_health_status().0,
            "worker must report not ready again after the shutdown path runs"
        );
    }

    /// An orchestrator probes the runtime's `/health` route over HTTP, not
    /// `SystemHealth::get_health_status`. This drives the same serve path with
    /// the system status server running and asserts the served route moves from
    /// `503 notready` to `200 ready` and back, so the wiring between this
    /// crate's readiness writes and the route a probe reads is covered too.
    #[tokio::test]
    #[serial_test::serial]
    async fn the_health_route_follows_the_serving_worker() {
        use dynamo_runtime::config::environment_names::runtime::system::{
            DYN_SYSTEM_HOST, DYN_SYSTEM_PORT,
        };

        with_each_health_route_shape(|| {
            // Port 0 takes whatever port is free, and loopback keeps the
            // server off the host's other interfaces.
            temp_env::async_with_vars(
                [
                    (DYN_SYSTEM_HOST, Some("127.0.0.1")),
                    (DYN_SYSTEM_PORT, Some("0")),
                ],
                the_health_route_follows_the_serving_worker_case(),
            )
        })
        .await;
    }

    async fn the_health_route_follows_the_serving_worker_case() {
        let (endpoint, _system_health, mut worker, engine_config) =
            payload_free_serving_worker().await;
        let health_url = {
            let server = endpoint
                .drt()
                .system_status_server_info()
                .expect("DYN_SYSTEM_PORT=0 must start the system status server");
            format!("http://{}/health", server.socket_addr)
        };
        let client = reqwest::Client::new();

        assert_eq!(
            probe_health_route(&client, &health_url).await,
            (503, "notready".to_string()),
            "a worker that has not begun serving must fail the readiness probe"
        );

        let shutdown = CancellationToken::new();
        let serve = tokio::spawn({
            let shutdown = shutdown.clone();
            async move {
                worker
                    .serve_with_orchestrator(&engine_config, endpoint, shutdown)
                    .await
            }
        });

        let served_ready = health_route_reaches(&client, &health_url, 200).await;
        shutdown.cancel();
        let outcome = tokio::time::timeout(Duration::from_secs(120), serve)
            .await
            .expect("serve loop must finish after shutdown");
        assert!(
            served_ready,
            "health route must pass the probe while the worker is serving; serve loop returned {outcome:?}"
        );
        assert_eq!(
            probe_health_route(&client, &health_url).await,
            (503, "notready".to_string()),
            "health route must fail the probe again after the shutdown path runs"
        );
    }

    #[cfg(feature = "integration")]
    #[tokio::test]
    async fn engine_update_cannot_replace_model_taint_route() {
        let endpoint = test_endpoint().await;
        let (engine, _) = HandoffMockEngine::new(
            false,
            Vec::new(),
            vec!["load_lora".to_string(), "model_taints".to_string()],
        );
        let worker = Worker::new(engine, WorkerConfig::default());

        let error = worker.register_engine_updates(&endpoint).await.unwrap_err();

        assert!(
            error
                .to_string()
                .contains("conflicts with reserved Dynamo route")
        );
        let routes = endpoint.drt().engine_routes();
        assert!(
            routes.get("update/load_lora").is_none(),
            "validation must happen before any engine update is registered"
        );
        assert!(routes.get(MODEL_TAINT_UPDATE_ROUTE).is_none());
    }

    #[cfg(feature = "integration")]
    #[tokio::test]
    async fn model_taint_update_route_updates_registered_base_model() {
        let endpoint = test_endpoint().await;
        let endpoint_id = endpoint.id();
        endpoint
            .drt()
            .discovery()
            .register(DiscoverySpec::Model {
                namespace: endpoint_id.namespace.clone(),
                component: endpoint_id.component.clone(),
                endpoint: endpoint_id.name.clone(),
                card_json: serde_json::json!({
                    "display_name": "mock",
                    "runtime_config": {
                        "taints": ["old", "dynamo.topology/zone=west"],
                        "topology_domains": {"zone": "west"},
                    },
                }),
                model_suffix: None,
            })
            .await
            .unwrap();

        let worker = Worker::new(Arc::new(DefaultsEngine), WorkerConfig::default());
        worker.register_model_taint_update_route(&endpoint);
        worker.activate_engine_routes().await;
        let callback = endpoint
            .drt()
            .engine_routes()
            .get(MODEL_TAINT_UPDATE_ROUTE)
            .unwrap();

        let response = callback(serde_json::json!({
            "taints": ["capacity/fast", "capacity/fast"]
        }))
        .await
        .unwrap();
        assert_eq!(
            response,
            serde_json::json!({"status": "ok", "taints": ["capacity/fast"]})
        );

        let models = endpoint
            .drt()
            .discovery()
            .list(DiscoveryQuery::EndpointModels {
                namespace: endpoint_id.namespace,
                component: endpoint_id.component,
                endpoint: endpoint_id.name,
            })
            .await
            .unwrap();
        let [DiscoveryInstance::Model { card_json, .. }] = models.as_slice() else {
            panic!("expected one registered model");
        };
        let taints = card_json["runtime_config"]["taints"].as_array().unwrap();
        assert!(taints.contains(&serde_json::json!("capacity/fast")));
        assert!(taints.contains(&serde_json::json!("dynamo.topology/zone=west")));
        assert!(!taints.contains(&serde_json::json!("old")));
    }

    /// A failing `on_endpoint_ready` aborts startup: the `?` in
    /// `serve_with_orchestrator` propagates the error before
    /// `register_engine_controls`/`register_engine_updates` run, so nothing is
    /// registered.
    #[cfg(feature = "integration")]
    #[tokio::test]
    async fn failed_handoff_is_fatal_and_skips_registration() {
        let endpoint = test_endpoint().await;
        let (engine, log) = HandoffMockEngine::new(
            true,
            vec!["start_profile".to_string()],
            vec!["load_lora".to_string()],
        );
        let worker = Worker::new(engine, WorkerConfig::default());

        let result = worker.engine.on_endpoint_ready(endpoint.clone()).await;
        assert!(result.is_err(), "failed handoff must surface as an error");

        // Production code returns here via `?`; we do NOT call
        // register_engine_controls/register_engine_updates. Confirm nothing
        // was registered.
        let recorded = log.lock().unwrap().clone();
        assert_eq!(recorded, vec!["on_endpoint_ready"]);
        let routes = endpoint.drt().engine_routes();
        assert!(
            routes.get("control/start_profile").is_none(),
            "no controls should be registered after a fatal handoff"
        );
        assert!(
            routes.get("update/load_lora").is_none(),
            "no updates should be registered after a fatal handoff"
        );
        assert!(
            routes.get(MODEL_TAINT_UPDATE_ROUTE).is_none(),
            "model taint updates must not be registered after a fatal handoff"
        );
    }
}
