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

/// Runtime host for an engine (an [`LLMEngine`] or a [`RawEngine`]).
///
/// `run()` creates the distributed runtime, calls `engine.start()`,
/// registers the model, serves the endpoint, and calls
/// `engine.cleanup()` on shutdown (guaranteed once `start()` succeeded).
pub struct Worker {
    engine: EngineKind,
    config: WorkerConfig,
    state: LifecycleState,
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

    async fn run_with_shutdown(
        mut self,
        runtime: Runtime,
        drt: Option<DistributedRuntime>,
        shutdown_token: CancellationToken,
    ) -> Result<(), DynamoError> {
        // Mirror `dynamo_runtime::Worker::execute`'s shutdown deadline:
        // once a signal arrives, the orchestrator + cleanup must finish
        // within `DYN_WORKER_GRACEFUL_SHUTDOWN_TIMEOUT` seconds (plus the
        // grace-period sleep, which is a fixed wait rather than a hang
        // risk), otherwise we exit(911). Healthy long-running workers
        // never hit this — the timer only starts after `shutdown_token`
        // is cancelled. A lost engine starts the same shutdown.
        let engine = self.engine.clone();
        let outcome = {
            let inner_fut = self.run_inner(runtime.clone(), drt, &shutdown_token);
            tokio::pin!(inner_fut);

            let (finished, lost) = tokio::select! {
                biased;
                result = &mut inner_fut => (Some(result), None),
                _ = shutdown_token.cancelled() => (None, None),
                error = engine.engine_lost() => (None, Some(error)),
            };
            match finished {
                Some(result) => result,
                None => {
                    if let Some(error) = &lost {
                        tracing::error!(%error, "Engine lost; shutting down the worker");
                        shutdown_token.cancel();
                    }
                    runtime.mark_shutting_down();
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
                    match lost {
                        Some(error) => {
                            if let Err(stopped) = result {
                                tracing::warn!(error = %stopped, "Worker shutdown failed");
                            }
                            Err(error)
                        }
                        None => result,
                    }
                }
            }
        };

        // Final safety net: guarantee engine.cleanup() runs if start()
        // succeeded. No-op if cleanup already ran via the orchestrator.
        runtime.mark_shutting_down();
        self.cleanup_once().await;

        outcome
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

        let component = drt
            .namespace(&self.config.namespace)
            .and_then(|ns| ns.component(&self.config.component))
            .map_err(|e| {
                err(
                    ErrorType::Backend(BackendError::CannotConnect),
                    format!("component: {e}"),
                )
            })?;
        let endpoint = component.endpoint(&self.config.endpoint);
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
        let worker_id = drt.connection_id();
        let engine_start = std::time::Instant::now();
        let engine_config = self.start_engine(worker_id).await?;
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
        let kv_sources = self.engine.kv_event_sources().await?;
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
    ) -> Result<(), DynamoError> {
        let controls = self.engine.supported_controls().await?;
        if controls.is_empty() {
            tracing::debug!("engine returned no management controls");
            return Ok(());
        }

        let registry = endpoint.drt().engine_routes();
        let control_count = controls.len();
        for control_name in controls {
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
        Ok(())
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
    ) -> Result<(), DynamoError> {
        let updates = self.engine.supported_updates().await?;
        if updates.is_empty() {
            tracing::debug!("engine returned no management updates");
            return Ok(());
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
        for update_name in updates {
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
        Ok(())
    }

    async fn activate_engine_routes(&self) {
        // Every control that passes the lifecycle gate, and the follower,
        // decide on the engine's live readiness: install it before the routes
        // open. The engine is asked once.
        let readiness = self.engine.readiness();
        self.engine_route_mutation.lock().await.readiness = readiness;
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

    /// Full graceful-shutdown orchestrator: discovery unregister →
    /// grace period → engine drain → cleanup. Shared by every shutdown path —
    /// pre-serve (mid-start signal) and the serve loop's signal arm.
    async fn orchestrator_steps(&mut self, endpoint: &dynamo_runtime::component::Endpoint) {
        endpoint.drt().runtime().mark_shutting_down();
        if let Err(e) = endpoint.unregister_endpoint_instance().await {
            tracing::warn!(error = %e, "discovery unregister failed");
        } else {
            tracing::info!("Endpoint unregistered from discovery");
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
        self.engine.on_endpoint_ready(endpoint.clone()).await?;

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

        self.register_engine_controls(&endpoint).await?;
        self.register_engine_updates(&endpoint).await?;
        self.register_model_taint_update_route(&endpoint);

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

        let start_fut = builder.start_with_registration();
        tokio::pin!(start_fut);
        let primary_endpoint = tokio::select! {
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
            _ = shutdown.cancelled() => {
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
            if let Err(error) = primary_endpoint.shutdown().await {
                tracing::warn!(%error, "primary endpoint shutdown failed");
            }
            self.orchestrator_steps(&endpoint).await;
            return Ok(());
        }

        // Administrative routes are registered above, but remain gated until
        // the exact primary discovery instance is callable.
        self.activate_engine_routes().await;

        let rl_endpoint = if let Some(rl_config) = rl_config {
            match crate::rl::serve_endpoint(&endpoint, rl_config).await {
                Ok(endpoint) => Some(endpoint),
                Err(error) => {
                    self.begin_engine_route_shutdown().await;
                    set_worker_health(&endpoint, HealthStatus::NotReady);
                    if let Err(shutdown_error) = primary_endpoint.shutdown().await {
                        tracing::warn!(%shutdown_error, "primary endpoint shutdown failed");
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
                tracing::warn!(%error, "RL discovery endpoint shutdown failed");
            }
            if let Err(error) = primary_endpoint.shutdown().await {
                tracing::warn!(%error, "primary endpoint shutdown failed");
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
        set_worker_health(&endpoint, HealthStatus::Ready);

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

        let serve_fut = primary_endpoint.wait();
        tokio::pin!(serve_fut);

        let serve_result = tokio::select! {
            biased;
            result = &mut serve_fut => {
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
            tracing::warn!(%error, "RL discovery endpoint shutdown failed");
        }

        self.orchestrator_steps(&endpoint).await;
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
mod tests;

// Endpoint handoff and administrative-route lifecycle tests. Process-local
// lifecycle tests run by default; only NATS-backed cases require `integration`.
#[cfg(test)]
mod handoff_and_lifecycle_tests;
