// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo backend for TensorRT-LLM's OpenEngine (`openengine.v1`) gRPC server.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use dynamo_backend_common::args::{StructuralTagFlag, resolve_structural_tag};
use dynamo_backend_common::{
    AsyncEngineContext, ComponentSnapshot, DisaggregationMode, DynamoError, EngineConfig,
    GenerateContext, KvEventSource, LLMEngine, LLMEngineOutput, LLMEngineOutputExt,
    MetricsBindings, MetricsCtx, PreprocessedRequest, WorkerConfig, usage,
};
use dynamo_sidecar_common::{GrpcEndpoint, GrpcTransportConfig, startup_deadline};
use futures::stream::BoxStream;
use tokio::sync::OnceCell;
use tokio::task::JoinHandle;
use tokio::time::{Instant, timeout};
use tokio_util::sync::CancellationToken;

use crate::client::{self, ModelInfo, TrtllmClient};
use crate::convert::{
    ResponseState, build_generate_request_with_routing, validate_remote_media_urls,
};
use crate::model::ConfiguredModel;
use crate::proto as pb;

/// TensorRT-LLM 1.4.0rc2's default `CacheTransceiverConfig.kv_transfer_timeout_ms`, in seconds.
pub const DEFAULT_DECODE_CANCEL_DRAIN_TIMEOUT_SECS: u64 = 60;

const ALREADY_STARTED: &str = "TensorRT-LLM sidecar has already started";
const LOAD_POLL_INTERVAL: Duration = Duration::from_millis(100);
const MAX_INITIAL_LOAD_AGE: Duration = Duration::from_secs(5);
const METRICS_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(3);

/// Routing health limits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RoutingSupervision {
    pub(crate) metadata_poll_interval: Duration,
    /// Separate from the interval so tests can poll quickly without timing out RPCs.
    pub(crate) metadata_poll_timeout: Duration,
    pub(crate) metadata_recovery_limit: Duration,
    pub(crate) load_staleness_limit: Duration,
}

impl RoutingSupervision {
    pub(crate) const PRODUCTION: Self = Self {
        metadata_poll_interval: Duration::from_secs(5),
        metadata_poll_timeout: Duration::from_secs(5),
        metadata_recovery_limit: Duration::from_secs(30),
        load_staleness_limit: Duration::from_secs(30),
    };
}

/// Short limits so failure-path tests do not wait out [`RoutingSupervision::PRODUCTION`].
#[cfg(test)]
impl Default for RoutingSupervision {
    fn default() -> Self {
        Self {
            metadata_poll_interval: Duration::from_millis(25),
            metadata_poll_timeout: Duration::from_secs(5),
            metadata_recovery_limit: Duration::from_secs(1),
            load_staleness_limit: Duration::from_millis(500),
        }
    }
}

struct RoutingState {
    instance_id: String,
    node: Option<crate::node::NodeMetadata>,
    dp_size: u32,
    dp_targeting: bool,
    heartbeat_timeout: Option<Duration>,
    sources: Vec<pb::KvEventSource>,
    initial_snapshots: Vec<ComponentSnapshot>,
}

/// Terminal output emitted when a request is cancelled, carrying the usage
/// accumulated so far.
fn cancelled(state: &ResponseState) -> LLMEngineOutput {
    LLMEngineOutput::cancelled().with_usage(usage(state.prompt_tokens(), state.completion_tokens()))
}

async fn drain_expired(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

/// Abort a cancelled handoff decode request TensorRT-LLM never answered. The
/// adapter sends no abort before a first token, so this is the engine's only one.
/// Shutdown interrupts the abort.
async fn abort_undrained_decode(
    client: &TrtllmClient,
    request_id: &str,
    timeout: Duration,
    shutdown: impl std::future::Future<Output = ()>,
) {
    tracing::warn!(
        request_id,
        ?timeout,
        "Cancelled TensorRT-LLM decode request produced no first token before the drain deadline; forcing abort"
    );
    tokio::select! {
        biased;
        _ = shutdown => {}
        result = client.abort(request_id.to_string()) => {
            if let Err(error) = result {
                // Escaped: the message embeds the engine's gRPC status text.
                tracing::warn!(
                    request_id,
                    error = %error.to_string().escape_debug(),
                    "TensorRT-LLM Control.Abort failed"
                );
            }
        }
    }
}

pub struct TrtllmEngine {
    endpoint: GrpcEndpoint,
    transport: GrpcTransportConfig,
    model: ConfiguredModel,
    /// Disaggregation role this worker plays. Selects the `context_only` /
    /// `kv.session` divergence in `convert`.
    mode: DisaggregationMode,
    subagent_affinity_auth_key: Option<String>,
    allow_remote_media_urls: bool,
    /// Connection and model information may be discovered in the cancellable sidecar bootstrap.
    connection: OnceCell<(TrtllmClient, ModelInfo)>,
    started: OnceCell<()>,
    routing: OnceCell<RoutingState>,
    supervision: RoutingSupervision,
    metrics_task: Arc<Mutex<Option<JoinHandle<()>>>>,
    cancel: CancellationToken,
    load_failed: CancellationToken,
    /// Cancelled once TensorRT-LLM stops serving after `start`, with the reason set first.
    lost: CancellationToken,
    lost_reason: Arc<std::sync::OnceLock<String>>,
    /// How long a cancelled handoff decode request waits for headers and its
    /// first token before the sidecar aborts it.
    decode_cancel_drain_timeout: Duration,
}

/// What [`TrtllmEngine::connect`] needs beyond what TensorRT-LLM reports about
/// itself.
#[derive(Clone, Debug)]
pub struct TrtllmEngineOptions {
    /// TensorRT-LLM's OpenEngine gRPC server.
    pub endpoint: GrpcEndpoint,
    pub transport: GrpcTransportConfig,
    /// Hugging Face model ID or local path used for tokenization and templates.
    pub model_path: String,
    /// Model maximum sequence length (input + output). Used to register the
    /// context length and to derive a default `max_tokens` when a request
    /// omits one. It takes precedence over the context length
    /// `Control.GetModelInfo` reports; that report is used only when this is
    /// unset, and a disagreement is logged at WARN.
    pub context_length: Option<u32>,
    /// Shared secret for signed parent-session routing hints sent to OpenEngine.
    pub subagent_affinity_auth_key: Option<String>,
    /// An explicit structural-tag setting. When unset, structural tags are off.
    pub structural_tag: Option<StructuralTagFlag>,
    /// Whether a request may carry `http://` or `https://` media URLs. The
    /// sidecar sets it from `DYN_MM_ALLOW_REMOTE_URLS`, the shared media
    /// policy's variable.
    pub allow_remote_media_urls: bool,
    /// How long a cancelled handoff decode request waits for headers and its
    /// first token before the engine sends `Control.Abort`.
    pub decode_cancel_drain_timeout: Duration,
    /// The caller's worker settings, including its disaggregation role, which
    /// TensorRT-LLM does not report. [`TrtllmEngine::connect`] sets
    /// `model_name` to `model_path`, clears `served_model_name`, turns
    /// `enable_kv_routing` on, and replaces a disaggregated role's `component`
    /// with that role's. `structural_tag` comes from the option above, not
    /// from this field.
    pub worker: WorkerConfig,
}

impl TrtllmEngineOptions {
    /// Options for TensorRT-LLM's OpenEngine server at `endpoint` serving
    /// `model_path`, with default transport and worker settings.
    pub fn new(endpoint: GrpcEndpoint, model_path: String) -> Self {
        Self {
            endpoint,
            transport: GrpcTransportConfig::default(),
            model_path,
            context_length: None,
            subagent_affinity_auth_key: None,
            structural_tag: None,
            allow_remote_media_urls: true,
            decode_cancel_drain_timeout: Duration::from_secs(
                DEFAULT_DECODE_CANCEL_DRAIN_TIMEOUT_SECS,
            ),
            worker: WorkerConfig::default(),
        }
    }

    /// Reject settings this engine cannot serve, before contacting
    /// TensorRT-LLM.
    pub fn validate(&self) -> Result<(), DynamoError> {
        self.transport.validate()?;
        if self.model_path.trim().is_empty() {
            return Err(client::invalid_argument("model-path must not be empty"));
        }
        if self.subagent_affinity_auth_key.as_deref() == Some("") {
            return Err(client::invalid_argument(
                "subagent-affinity-auth-key must not be empty",
            ));
        }
        if self.worker.disaggregation_mode.is_encode() {
            return Err(client::invalid_argument(
                "encode mode is not supported by the TensorRT-LLM sidecar",
            ));
        }
        if self.worker.route_to_encoder {
            return Err(client::invalid_argument(
                "route-to-encoder is not supported by the TensorRT-LLM sidecar",
            ));
        }
        Ok(())
    }
}

impl TrtllmEngine {
    pub(crate) fn new(
        endpoint: GrpcEndpoint,
        transport: GrpcTransportConfig,
        model: ConfiguredModel,
        mode: DisaggregationMode,
    ) -> Self {
        Self {
            endpoint,
            transport,
            model,
            mode,
            subagent_affinity_auth_key: None,
            allow_remote_media_urls: true,
            connection: OnceCell::new(),
            started: OnceCell::new(),
            routing: OnceCell::new(),
            supervision: RoutingSupervision::PRODUCTION,
            metrics_task: Arc::new(Mutex::new(None)),
            cancel: CancellationToken::new(),
            load_failed: CancellationToken::new(),
            lost: CancellationToken::new(),
            lost_reason: Arc::default(),
            decode_cancel_drain_timeout: Duration::from_secs(
                DEFAULT_DECODE_CANCEL_DRAIN_TIMEOUT_SECS,
            ),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_decode_cancel_drain_timeout(mut self, timeout: Duration) -> Self {
        self.decode_cancel_drain_timeout = timeout;
        self
    }

    /// Shorten supervision so failure-path tests do not wait out production limits.
    #[cfg(test)]
    pub(crate) fn with_supervision(mut self, supervision: RoutingSupervision) -> Self {
        self.supervision = supervision;
        self
    }

    /// Fence a restarted native engine before continuing with stale discovery.
    async fn monitor_routing(&self) -> anyhow::Result<()> {
        tokio::select! {
            _ = self.load_failed.cancelled() => {
                anyhow::bail!(
                    "Routing load remained unavailable for {} seconds; withdrawing worker",
                    self.supervision.load_staleness_limit.as_secs_f64()
                )
            }
            result = async {
                let mut ticks = tokio::time::interval(self.supervision.metadata_poll_interval);
                ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                loop {
                    ticks.tick().await;
                    if let (Some((client, _)), Some(routing)) = (self.connection.get(), self.routing.get())
                        && let Some(node) = &routing.node
                    {
                        return crate::headless::monitor_engine(client, node, &routing.sources, self.supervision).await;
                    }
                }
            } => result,
        }
    }

    /// Build the engine and the worker configuration that serves it without
    /// contacting TensorRT-LLM; `start` discovers the model.
    pub(crate) fn from_options(
        options: TrtllmEngineOptions,
    ) -> Result<(Self, WorkerConfig), DynamoError> {
        options.validate()?;
        let TrtllmEngineOptions {
            endpoint,
            transport,
            model_path,
            context_length,
            subagent_affinity_auth_key,
            structural_tag,
            allow_remote_media_urls,
            decode_cancel_drain_timeout,
            worker: base,
        } = options;
        let mode = base.disaggregation_mode;
        let model = ConfiguredModel {
            source: model_path,
            // Absent unless `--context-length` supplied one; `start` falls back
            // to the server's `Control.GetModelInfo` report.
            context_length,
            kv_cache_block_size: None,
            total_kv_blocks: None,
            max_num_seqs: None,
            max_num_batched_tokens: None,
            data_parallel_size: None,
            data_parallel_start_rank: None,
        };
        let mut engine = Self::new(endpoint, transport, model.clone(), mode);
        engine.subagent_affinity_auth_key = subagent_affinity_auth_key;
        engine.allow_remote_media_urls = allow_remote_media_urls;
        engine.decode_cancel_drain_timeout = decode_cancel_drain_timeout;
        // Off by default: TensorRT-LLM's xgrammar rejects several tag formats (NVIDIA/TensorRT-LLM#19913).
        let structural_tag = resolve_structural_tag(structural_tag.as_ref(), false);
        let config = WorkerConfig {
            component: mode.registration_component(&base.component).to_string(),
            model_name: model.source.clone(),
            served_model_name: None,
            structural_tag,
            // Framework wiring is available; discovered source declarations
            // independently decide whether any event or metrics work starts.
            enable_kv_routing: true,
            route_to_encoder: false,
            ..base
        };
        Ok((engine, config))
    }

    /// Build the engine and the worker configuration that serves it, then
    /// connect to TensorRT-LLM and wait for its model information, up to
    /// `transport.startup_deadline`.
    ///
    /// This does not ask which node `options.endpoint` is, and an engine
    /// connected to a follower fails in `start`. For an engine that can span
    /// nodes, use [`TrtllmNode::connect`](crate::TrtllmNode::connect).
    pub async fn connect(
        options: TrtllmEngineOptions,
    ) -> Result<(Self, WorkerConfig), DynamoError> {
        Self::bootstrap(Self::from_options(options)?).await
    }

    pub(crate) async fn bootstrap(
        (engine, config): (Self, WorkerConfig),
    ) -> Result<(Self, WorkerConfig), DynamoError> {
        // Worker deliberately lets engine.start() finish before cleanup. Discover
        // here so signals can cancel a stalled remote connection without waiting
        // for that worker shutdown deadline. Dropping discovery only drops gRPC
        // clients; it does not leave a partially loaded in-process engine.
        engine
            .connection
            .get_or_try_init(|| engine.discover())
            .await?;
        Ok((engine, config))
    }

    async fn discover(&self) -> Result<(TrtllmClient, ModelInfo), DynamoError> {
        tracing::info!(
            endpoint = %self.endpoint,
            connections = self.transport.connections.get(),
            "connecting to TensorRT-LLM gRPC"
        );
        // One deadline for the whole startup path. `GrpcChannelPool::connect`
        // derives its own from the same duration, so taking this before
        // connecting is what stops the two stages spending a full budget each.
        let deadline = startup_deadline(self.transport.startup_deadline)?;
        let client = TrtllmClient::connect(&self.endpoint, self.transport).await?;
        if self.subagent_affinity_auth_key.is_some() && !client.supports_subagent_affinity().await?
        {
            return Err(client::invalid_argument(
                "OpenEngine does not advertise signed subagent affinity; upgrade or configure the server",
            ));
        }

        let info = client
            .wait_for_model_info(
                &self.model.source,
                self.model.context_length,
                deadline,
                self.transport.retry_interval,
            )
            .await?;
        Ok((client, info))
    }
}

#[async_trait]
impl LLMEngine for TrtllmEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        if self.started.initialized() {
            return Err(client::engine_shutdown(ALREADY_STARTED));
        }
        // `connect` has already discovered the engine. Only this crate's tests,
        // which build with `new` or `from_options`, discover here.
        let (client, info) = self.connection.get_or_try_init(|| self.discover()).await?;
        let limits = &info.limits;
        self.started
            .set(())
            .map_err(|_| client::engine_shutdown(ALREADY_STARTED))?;
        let mut model = self.model.clone();
        model.context_length = limits.context_length;
        {
            let routing_deadline = startup_deadline(self.transport.startup_deadline)?;
            let routing_discovery = async {
                let server = client.server_info().await?.unwrap_or_default();
                let node = crate::node::NodeMetadata::from_info(Some(&server))?;
                if node.as_ref().is_some_and(|node| !node.leader) {
                    return Err(client::protocol_error(
                        "Follower endpoint cannot serve inference; connect a multi-node engine with TrtllmNode::connect",
                    ));
                }
                let metadata = server.extra.unwrap_or_default().fields;
                let dp_targeting = matches!(
                    metadata
                        .get("trtllm_supports_dp_rank_targeting")
                        .and_then(|value| value.kind.as_ref()),
                    Some(prost_types::value::Kind::BoolValue(true))
                );
                let heartbeat_timeout =
                    kv_heartbeat_timeout(metadata.get("kv_event_heartbeat_interval_ms"));
                let mut sources = client.kv_event_sources().await?;
                let events_enabled = !sources.is_empty();
                let load = client.get_load(true).await?;
                let load_enabled = load.used_kv_blocks.is_some()
                    || load.total_kv_blocks.is_some()
                    || !load.ranks.is_empty();
                let parallelism = server.parallelism.unwrap_or_default();
                let dp_size = parallelism.data_parallel_size.unwrap_or(1).max(1);
                let capacity = server.capacity.unwrap_or_default();
                model.kv_cache_block_size = capacity.kv_block_size.filter(|value| *value > 0);
                model.total_kv_blocks = capacity.total_kv_blocks.filter(|value| *value > 0);
                model.max_num_seqs = capacity.max_running_requests.filter(|value| *value > 0);
                model.max_num_batched_tokens =
                    capacity.max_batched_tokens.filter(|value| *value > 0);
                model.data_parallel_size = Some(dp_size);
                model.data_parallel_start_rank =
                    Some(parallelism.data_parallel_start_rank.unwrap_or(0));
                if (events_enabled || load_enabled)
                    && (model.kv_cache_block_size.is_none() || model.total_kv_blocks.is_none())
                {
                    return Err(client::protocol_error(
                        "KV routing requires positive kv_block_size and total_kv_blocks",
                    ));
                }

                if dp_size > 1 && !dp_targeting {
                    return Err(client::protocol_error(
                        "Multi-rank OpenEngine requires advertised DP rank targeting",
                    ));
                }
                if events_enabled {
                    validate_kv_sources(&sources, dp_size)?;
                }
                if let Some(node) = &node {
                    node.select_local_sources(&mut sources)?;
                }
                sources.sort_by_key(|source| source.data_parallel_rank);
                let initial_snapshots = if load_enabled {
                    load_snapshots(load, dp_size)?
                } else {
                    Vec::new()
                };
                tracing::info!(
                    events_enabled,
                    load_enabled,
                    dp_targeting,
                    dp_size,
                    "Discovered OpenEngine routing capabilities"
                );
                Ok::<RoutingState, DynamoError>(RoutingState {
                    instance_id: server.instance_id,
                    node,
                    dp_size,
                    dp_targeting,
                    heartbeat_timeout,
                    sources,
                    initial_snapshots,
                })
            };
            let routing = tokio::time::timeout_at(routing_deadline, routing_discovery)
                .await
                .map_err(|_| {
                    client::protocol_error(
                        "KV routing discovery exceeded the gRPC startup deadline",
                    )
                })??;
            self.routing
                .set(routing)
                .map_err(|_| client::engine_shutdown(ALREADY_STARTED))?;
        }
        tracing::info!(
            endpoint = %self.endpoint,
            connections = client.connection_count(),
            model = %model.source,
            context_length = ?limits.context_length,
            max_output_tokens = ?limits.max_output_tokens,
            "TensorRT-LLM gRPC is ready"
        );
        let mut config = model.engine_config();
        if info.has_complete_media_capability
            && let Some(media) = limits.supported_media
        {
            let mut modalities = vec!["text"];
            for (name, supported) in [
                ("image", media.image),
                ("video", media.video),
                ("audio", media.audio),
            ] {
                if supported {
                    modalities.push(name);
                }
            }
            config.runtime_data.insert(
                dynamo_model_card::local_model::runtime_config::SUPPORTED_INPUT_MODALITIES.into(),
                serde_json::json!(modalities),
            );
        }

        config.served_model_name = Some(info.served_model_name.clone());
        if let Some(node) = self.routing.get().and_then(|routing| routing.node.as_ref()) {
            config.runtime_data.insert(
                crate::node::NODE_METADATA_KEY.to_string(),
                serde_json::to_value(node)
                    .map_err(|error| client::protocol_error(error.to_string()))?,
            );
        }
        let (stop, lost) = (self.cancel.child_token(), self.lost.clone());
        let reason = Arc::clone(&self.lost_reason);
        let (health, open_timeout) = (
            client.health_channel(),
            self.transport.connect_attempt_timeout,
        );
        tokio::spawn(async move {
            tokio::select! {
                _ = stop.cancelled() => {}
                why = client::watch_liveness(health, open_timeout) => {
                    let _ = reason.set(why);
                    lost.cancel();
                }
            }
        });
        Ok(config)
    }

    async fn generate(
        &self,
        request: PreprocessedRequest,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
        let (client, info) = self
            .connection
            .get()
            .filter(|_| self.started.initialized())
            .ok_or_else(|| client::engine_shutdown("TensorRT-LLM sidecar is not started"))?;
        let request_id = ctx.id().to_string();
        // A single-rank engine needs no hint, even when it advertises the
        // capability. Suppress it and the associated anonymous conversation ID
        // to avoid retaining one-shot per-conversation cache state.
        let use_dp_targeting = self
            .routing
            .get()
            .is_some_and(|routing| routing.dp_targeting && routing.dp_size > 1);
        let target_dp_rank = request.routing.as_ref().and_then(|routing| {
            if self.mode.is_prefill() {
                routing.prefill_dp_rank.or(routing.dp_rank)
            } else {
                routing.dp_rank
            }
        });
        if let Some(rank) = target_dp_rank {
            let dp_size = self.routing.get().map_or(1, |routing| routing.dp_size);
            if rank >= dp_size {
                return Err(client::invalid_argument(format!(
                    "data-parallel rank {rank} is outside the engine range 0..{dp_size}",
                )));
            }
        }
        let target_dp_rank = target_dp_rank.filter(|_| use_dp_targeting);
        let parent_affinity = if self.mode.is_prefill() && self.subagent_affinity_auth_key.is_some()
        {
            request.agent_context.as_ref().and_then(|agent| {
                agent
                    .parent_session_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|parent| !parent.is_empty() && *parent != agent.session_id.trim())
                    .map(str::to_owned)
            })
        } else {
            None
        };
        if parent_affinity.is_some()
            && request
                .agent_context
                .as_ref()
                .is_none_or(|agent| agent.session_id.trim().is_empty())
        {
            return Err(client::invalid_argument(
                "subagent affinity requires a stable child session ID",
            ));
        }
        let mut state = ResponseState::new(&request, self.mode);
        // A decode request that took a handoff has KV transferred into it, and
        // the transceiver releases those blocks when the engine finishes the
        // request -- not when the client goes away. Dropping the stream on
        // cancellation would strand the prefill worker's blocks. Defer only
        // until the first token proves the transfer landed; deferring past
        // that would let a cancelled request generate its whole budget with no
        // consumer. A decode-mode request without a handoff ran locally and
        // has nothing to strand.
        let needs_cancellation_deferral = self.mode.is_decode() && request.prefill_result.is_some();
        let stopped_ctx = ctx.inner_arc();
        // Hoisted: `stopped()` is an async-trait method, so re-creating it per
        // streamed chunk costs a boxed future and a waker registration on every
        // token.
        let mut request_cancellation = Box::pin(async move { stopped_ctx.stopped().await });
        let shutdown = self.cancel.child_token();
        let mut shutdown_cancellation = Box::pin(async move { shutdown.cancelled().await });

        // The same deferral applies here, not just to the streaming loop below.
        // `generate` sends the request and then awaits response headers, so
        // losing this race can drop a request the engine has already accepted
        // and begun pulling KV for; and an already-stopped context would skip
        // the dispatch entirely, leaving the prefill worker's blocks with no
        // decode leg to claim them. Both strand exactly what the deferral
        // exists to protect. Shutdown still wins -- the process is going away.
        // One deadline, set at the first deferred cancellation, bounds the header
        // and first-token waits; a silent engine then gets `Control.Abort`.
        let drain_timeout = self.decode_cancel_drain_timeout;
        let mut drain_deadline: Option<Instant> = None;
        // Scoped so the dispatch, and its borrow of `request_id`, ends here.
        let stream = {
            let dispatch = async {
                validate_remote_media_urls(&request, self.allow_remote_media_urls)?;
                let proto_request = build_generate_request_with_routing(
                    request,
                    &request_id,
                    &self.model.source,
                    Some(info.limits),
                    self.mode,
                    use_dp_targeting,
                )?;
                client
                    .generate(
                        proto_request,
                        target_dp_rank,
                        parent_affinity
                            .as_deref()
                            .zip(self.subagent_affinity_auth_key.as_deref()),
                    )
                    .await
            };
            tokio::pin!(dispatch);
            loop {
                tokio::select! {
                    biased;
                    _ = &mut request_cancellation, if drain_deadline.is_none() => {
                        if !needs_cancellation_deferral {
                            break None;
                        }
                        drain_deadline = Some(Instant::now() + drain_timeout);
                    }
                    _ = &mut shutdown_cancellation => break None,
                    _ = drain_expired(drain_deadline) => {
                        abort_undrained_decode(
                            client,
                            &request_id,
                            drain_timeout,
                            &mut shutdown_cancellation,
                        )
                        .await;
                        break None;
                    }
                    result = &mut dispatch => break Some(result?),
                }
            }
        };
        let Some(mut stream) = stream else {
            let output = cancelled(&state);
            return Ok(Box::pin(futures::stream::once(async move { Ok(output) })));
        };
        let abort_client = needs_cancellation_deferral.then(|| client.clone());

        Ok(Box::pin(async_stream::stream! {
            let mut is_transfer_settled = false;
            loop {
                if drain_deadline.is_some() && is_transfer_settled {
                    yield Ok(cancelled(&state));
                    break;
                }
                tokio::select! {
                    biased;
                    _ = &mut request_cancellation, if drain_deadline.is_none() => {
                        if needs_cancellation_deferral && !is_transfer_settled {
                            drain_deadline = Some(Instant::now() + drain_timeout);
                            continue;
                        }
                        yield Ok(cancelled(&state));
                        break;
                    }
                    _ = &mut shutdown_cancellation => {
                        yield Ok(cancelled(&state));
                        break;
                    }
                    _ = drain_expired(drain_deadline), if drain_deadline.is_some() => {
                        if let Some(client) = &abort_client {
                            abort_undrained_decode(
                            client,
                            &request_id,
                            drain_timeout,
                            &mut shutdown_cancellation,
                        )
                        .await;
                        }
                        yield Ok(cancelled(&state));
                        break;
                    }
                    message = stream.message() => {
                        match message {
                            Ok(Some(response)) => match state.convert(response) {
                                Ok(Some(output)) => {
                                    is_transfer_settled |= !output.token_ids.is_empty();
                                    let terminal = output.finish_reason.is_some();
                                    yield Ok(output);
                                    if terminal {
                                        break;
                                    }
                                }
                                Ok(None) => {}
                                Err(error) => {
                                    yield Err(error);
                                    break;
                                }
                            },
                            Ok(None) => {
                                yield Err(client::stream_incomplete(
                                    "TensorRT-LLM Generate ended before a terminal response",
                                ));
                                break;
                            }
                            Err(status) => {
                                yield Err(client::stream_status_to_dynamo("Generate", status));
                                break;
                            }
                        }
                    }
                }
            }
        }))
    }

    async fn abort(&self, ctx: Arc<dyn AsyncEngineContext>) {
        let Some((client, _)) = self.connection.get().filter(|_| self.started.initialized()) else {
            return;
        };
        if let Err(error) = client.abort(ctx.id().to_string()).await {
            // Escaped: the message embeds the engine's gRPC status text, and
            // this site logs at the default level, so raw newlines from the
            // peer would let it forge what look like separate log records.
            tracing::warn!(
                request_id = ctx.id(),
                error = %error.to_string().escape_debug(),
                "TensorRT-LLM Control.Abort failed"
            );
        }
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.cancel.cancel();
        let task = self
            .metrics_task
            .lock()
            .expect("metrics task mutex poisoned")
            .take();
        if let Some(task) = task {
            let mut task = task;
            if timeout(METRICS_SHUTDOWN_TIMEOUT, &mut task).await.is_err() {
                task.abort();
            }
        }
        tracing::info!("TensorRT-LLM sidecar shutdown complete");
        Ok(())
    }

    async fn engine_lost(&self) -> DynamoError {
        let reason = tokio::select! {
            _ = self.lost.cancelled() => {
                self.lost_reason.get().map_or("unknown", String::as_str).to_owned()
            }
            // Routing supervision only returns on a failure.
            result = self.monitor_routing() => match result {
                Err(error) => format!("{error:#}"),
                Ok(()) => "routing supervision stopped".to_owned(),
            },
        };
        let instance_id = self
            .routing
            .get()
            .map_or("unknown", |routing| routing.instance_id.as_str());
        client::engine_shutdown(format!(
            "TensorRT-LLM engine lost: {reason} (instance {instance_id})"
        ))
    }

    async fn kv_event_sources(&self) -> Result<Vec<KvEventSource>, DynamoError> {
        let routing = self
            .routing
            .get()
            .ok_or_else(|| client::engine_shutdown("TensorRT-LLM sidecar is not started"))?;
        routing
            .sources
            .iter()
            .map(|source| to_kv_event_source(source, routing.heartbeat_timeout))
            .collect()
    }

    async fn setup_metrics(&self, _ctx: MetricsCtx<'_>) -> Result<MetricsBindings, DynamoError> {
        let routing = self
            .routing
            .get()
            .ok_or_else(|| client::engine_shutdown("TensorRT-LLM sidecar is not started"))?;
        if routing.initial_snapshots.is_empty() {
            return Ok(MetricsBindings::default());
        }
        let client = self
            .connection
            .get()
            .ok_or_else(|| client::engine_shutdown("TensorRT-LLM sidecar is not started"))?
            .0
            .clone();
        let dp_size = routing.dp_size;
        let initial = routing.initial_snapshots.clone();
        let cancel = self.cancel.clone();
        let task_slot = Arc::clone(&self.metrics_task);
        let load_failed = self.load_failed.clone();
        let load_staleness_limit = self.supervision.load_staleness_limit;

        let bindings = MetricsBindings {
            dp_ranks: (0..dp_size).collect(),
            on_publisher_ready: Some(Box::new(move |publisher| {
                for snapshot in initial {
                    publisher.publish(snapshot.dp_rank, snapshot);
                }
                let task = tokio::spawn(async move {
                    let mut interval = tokio::time::interval(LOAD_POLL_INTERVAL);
                    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                    let mut warned = false;
                    let mut deadline = tokio::time::Instant::now() + load_staleness_limit;
                    loop {
                        tokio::select! {
                            biased;
                            _ = cancel.cancelled() => break,
                            _ = tokio::time::sleep_until(deadline) => {
                                load_failed.cancel();
                                break;
                            }
                            _ = interval.tick() => {
                                let load = tokio::select! {
                                    biased;
                                    _ = cancel.cancelled() => break,
                                    _ = tokio::time::sleep_until(deadline) => {
                                        load_failed.cancel();
                                        break;
                                    }
                                    load = client.get_load(true) => load,
                                };
                                match load.and_then(|load| {
                                    load_snapshots(load, dp_size)
                                }) {
                                    Ok(snapshots) => {
                                        warned = false;
                                        deadline = tokio::time::Instant::now() + load_staleness_limit;
                                        for snapshot in snapshots {
                                            publisher.publish(snapshot.dp_rank, snapshot);
                                        }
                                    }
                                    Err(error) if !warned => {
                                        warned = true;
                                        tracing::warn!(%error, "GetLoad poll failed; suppressing repeated warnings");
                                    }
                                    Err(error) => tracing::debug!(%error, "GetLoad poll failed"),
                                }
                            }
                        }
                    }
                });
                *task_slot.lock().expect("metrics task mutex poisoned") = Some(task);
                Ok(())
            })),
        };
        Ok(bindings)
    }
}

pub(crate) fn validate_kv_sources(
    sources: &[pb::KvEventSource],
    dp_size: u32,
) -> Result<(), DynamoError> {
    let mut ranks = HashSet::new();
    for source in sources {
        let rank = validate_kv_source(source, dp_size)?;
        if !ranks.insert(rank) {
            return Err(client::protocol_error(format!(
                "GetKvEventSources returned duplicate rank {rank}",
            )));
        }
    }
    if ranks.len() != dp_size as usize {
        return Err(client::protocol_error(format!(
            "GetKvEventSources returned {} sources for {dp_size} data-parallel ranks",
            ranks.len(),
        )));
    }
    Ok(())
}

pub(crate) fn validate_kv_source(
    source: &pb::KvEventSource,
    dp_size: u32,
) -> Result<u32, DynamoError> {
    if source.transport != "zmq" || source.encoding != "msgpack" {
        return Err(client::protocol_error(
            "KV routing requires ZMQ sources with msgpack encoding",
        ));
    }
    if source.schema_version != Some(1) {
        return Err(client::protocol_error(
            "GetKvEventSources returned an unsupported schema_version",
        ));
    }
    let rank = source
        .data_parallel_rank
        .ok_or_else(|| client::protocol_error("GetKvEventSources omitted data_parallel_rank"))?;
    if rank >= dp_size {
        return Err(client::protocol_error(format!(
            "GetKvEventSources returned invalid rank {rank}",
        )));
    }
    let endpoint = source
        .endpoint_addr
        .as_ref()
        .ok_or_else(|| client::protocol_error("GetKvEventSources omitted endpoint_addr"))?;
    if endpoint.protocol != "tcp"
        || endpoint.host.trim().is_empty()
        || matches!(endpoint.host.as_str(), "*" | "0.0.0.0" | "::")
        || endpoint.port == 0
    {
        return Err(client::protocol_error(
            "GetKvEventSources returned an invalid TCP endpoint",
        ));
    }
    Ok(rank)
}

pub(crate) fn kv_heartbeat_timeout(value: Option<&prost_types::Value>) -> Option<Duration> {
    match value.and_then(|value| value.kind.as_ref()) {
        Some(prost_types::value::Kind::NumberValue(ms))
            if ms.is_finite() && *ms > 0.0 && *ms <= u32::MAX as f64 =>
        {
            Some(Duration::from_millis(*ms as u64 * 3))
        }
        _ => None,
    }
}

pub(crate) fn to_kv_event_source(
    source: &pb::KvEventSource,
    heartbeat_timeout: Option<Duration>,
) -> Result<KvEventSource, DynamoError> {
    let endpoint = source
        .endpoint_addr
        .as_ref()
        .ok_or_else(|| client::protocol_error("GetKvEventSources omitted endpoint_addr"))?;
    let host = if endpoint.host.contains(':') {
        format!("[{}]", endpoint.host)
    } else {
        endpoint.host.clone()
    };
    Ok(KvEventSource::Zmq {
        heartbeat_timeout,
        image_token_id: None,
        endpoint: format!("tcp://{host}:{}", endpoint.port),
        topic: source.topic.clone(),
        dp_rank: source.data_parallel_rank.ok_or_else(|| {
            client::protocol_error("GetKvEventSources omitted data_parallel_rank")
        })?,
        idempotent_stores: false,
    })
}

fn load_snapshots(load: pb::LoadInfo, dp_size: u32) -> Result<Vec<ComponentSnapshot>, DynamoError> {
    let timestamp = load
        .timestamp_unix_nanos
        .ok_or_else(|| client::protocol_error("GetLoad omitted timestamp_unix_nanos"))?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| client::protocol_error(error.to_string()))?
        .as_nanos();
    let timestamp = u128::from(timestamp);
    let future_tolerance = Duration::from_secs(1).as_nanos();
    if now.saturating_sub(timestamp) > MAX_INITIAL_LOAD_AGE.as_nanos()
        || timestamp.saturating_sub(now) > future_tolerance
    {
        return Err(client::protocol_error("GetLoad returned a stale snapshot"));
    }
    let mut ranks = HashSet::new();
    let mut snapshots = Vec::with_capacity(load.ranks.len());
    for rank in load.ranks {
        let dp_rank = rank
            .data_parallel_rank
            .ok_or_else(|| client::protocol_error("GetLoad rank omitted data_parallel_rank"))?;
        let used = rank
            .used_kv_blocks
            .ok_or_else(|| client::protocol_error("GetLoad rank omitted used_kv_blocks"))?;
        let total = rank
            .total_kv_blocks
            .filter(|value| *value > 0)
            .ok_or_else(|| {
                client::protocol_error("GetLoad rank omitted positive total_kv_blocks")
            })?;
        if dp_rank >= dp_size || !ranks.insert(dp_rank) || used > total {
            return Err(client::protocol_error(format!(
                "GetLoad returned invalid rank {dp_rank} counters",
            )));
        }
        snapshots.push(ComponentSnapshot {
            kv_used_blocks: used,
            kv_total_blocks: total,
            gpu_cache_usage: used as f32 / total as f32,
            kv_cache_hit_rate: None,
            dp_rank,
        });
    }
    if ranks.len() != dp_size as usize {
        return Err(client::protocol_error(format!(
            "GetLoad returned {} snapshots for {dp_size} data-parallel ranks",
            ranks.len(),
        )));
    }
    Ok(snapshots)
}

#[cfg(test)]
mod tests;
