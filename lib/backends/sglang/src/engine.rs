// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo backend for SGLang's native `sglang.api.v1` gRPC server and its
//! native HTTP encoder.

use std::collections::HashMap;
use std::net::IpAddr;
use std::num::NonZeroUsize;
use std::sync::Arc;

use async_trait::async_trait;
use dynamo_backend_common::structural_tag::{StructuralTagFlag, resolve_structural_tag};
use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig};
use dynamo_backend_common::{
    AsyncEngineContext, DisaggregationMode, DynamoError, EngineConfig, GenerateContext,
    KvEventSource, LLMEngine, LLMEngineOutput, LLMEngineOutputExt, LlmRegistration, ModelInput,
    PreprocessedRequest, WorkerConfig, usage,
};
use dynamo_model_card::local_model::runtime_config::{
    DISAGG_PREFILL_CANCEL_ANYTIME_V1, TOKEN_BUDGET_RUNTIME_KEY,
    TOOL_CALL_STRUCTURAL_TAG_REASONING_GATE_RUNTIME_KEY, TokenBudget,
};
use futures::stream::BoxStream;
use serde_json::Value;
use tokio::sync::OnceCell;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::client::{self, AbortRpc, Client, GRPC_SERVICE, Pool, Retry, WORKER_GROUP_KEY};
use crate::discovery::{self, EngineInfo, sglang_eagle_enabled};
use crate::encoder::{self, Encoder};
use crate::listeners::{Listener, NodeListeners};
use crate::native_http::{self, NativeHttp};
use crate::node::{self, NodeInfo, NodeTable};
use crate::proto as pb;
use crate::protocol::{FrameOutput, ResponseConverter, Target, build_generate_request};

pub struct SglangEngine {
    endpoint: GrpcEndpoint,
    transport: GrpcTransportConfig,
    disaggregation_mode: DisaggregationMode,
    decode_allocation_policy: String,
    defer_decode_handoff: bool,
    bootstrap_host: Option<String>,
    service: NativeService,
    /// Media requests must carry an encoder result, which SGLang then consumes.
    route_to_encoder: bool,
    native_http_max_event_bytes: usize,
    state: OnceCell<StartedState>,
    cancel: CancellationToken,
    /// Cancelled once SGLang is lost after `start`, with the reason set first.
    lost: CancellationToken,
    lost_reason: Arc<std::sync::OnceLock<String>>,
}

enum NativeService {
    /// The node's listeners, as the endpoint's listener reported them at
    /// bootstrap.
    Language(NodeTable),
    Encoder(Box<Encoder>),
}

struct StartedState {
    listeners: NodeListeners,
    kv_event_sources: Vec<DiscoveredKvEventSource>,
    combined_token_limit: Option<u32>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct DiscoveredKvEventSource {
    endpoint: String,
    topic: String,
    dp_rank: u32,
}

/// Default for [`SglangEngineOptions::native_http_max_event_bytes`].
pub const DEFAULT_NATIVE_HTTP_MAX_EVENT_BYTES: NonZeroUsize =
    NonZeroUsize::new(512 * 1024 * 1024).unwrap();

/// The bootstrap host of a prefill engine when neither
/// [`SglangEngineOptions::bootstrap_host`] nor SGLang names a routable one.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum BootstrapHostFallback {
    /// This process's routable address, then the endpoint's host when it is
    /// routable. For a process that runs beside SGLang, as the sidecar does.
    #[default]
    LocalAddress,
    /// The host `endpoint` dials, as it is given. For a process on another
    /// host, whose own address is not SGLang's. The caller dials SGLang at an
    /// address its decode engines can reach: a loopback or Unix-socket
    /// endpoint advertises loopback, which reaches SGLang only from its own
    /// host.
    EndpointHost,
}

/// What an encode worker serves. SGLang's native HTTP encoder reports no
/// metadata, so the caller names its model. Set only when
/// [`SglangEngineOptions::worker`] has the encode role.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SglangEncoderOptions {
    /// The model the encoder loaded. Required for an encode worker.
    pub model_path: Option<String>,
    /// The tokenizer the language workers register with, when it is not
    /// `model_path`.
    pub tokenizer_path: Option<String>,
    /// The model name the language workers serve under.
    pub served_model_name: Option<String>,
    /// The encoder URL its language workers dial, when they cannot reach
    /// [`SglangEngineOptions::endpoint`] as it is given.
    pub advertise_endpoint: Option<String>,
}

impl SglangEncoderOptions {
    fn is_set(&self) -> bool {
        self.model_path.is_some()
            || self.tokenizer_path.is_some()
            || self.served_model_name.is_some()
            || self.advertise_endpoint.is_some()
    }
}

/// What [`SglangEngine::connect`] needs beyond what SGLang reports about itself.
#[derive(Clone, Debug)]
pub struct SglangEngineOptions {
    /// A listener of the SGLang node this engine serves. For an encode
    /// worker, the native encoder's HTTP listener.
    pub endpoint: GrpcEndpoint,
    pub transport: GrpcTransportConfig,
    /// Reachable host that decode engines use to connect to a prefill engine's
    /// disaggregation bootstrap port. By default it is derived from SGLang's
    /// concrete `host`, then `dist_init_addr`, then `bootstrap_host_fallback`.
    pub bootstrap_host: Option<String>,
    pub bootstrap_host_fallback: BootstrapHostFallback,
    /// Maximum size, in bytes, of one event line in SGLang's native
    /// `/generate` stream. Each in-flight request may buffer up to this much.
    pub native_http_max_event_bytes: NonZeroUsize,
    /// An explicit structural-tag setting. When unset, structural tags are on.
    pub structural_tag: Option<StructuralTagFlag>,
    /// The model of an encode worker. Left at its default for a language
    /// worker.
    pub encoder: SglangEncoderOptions,
    /// The caller's worker settings. [`SglangEngine::connect`] replaces
    /// `disaggregation_mode`, `model_name` and `served_model_name` with what
    /// SGLang reports, sets `model_input` to `Tokens`, and replaces a
    /// disaggregated role's `component` with that role's. A parser the caller
    /// set is kept; one left unset is SGLang's. `structural_tag` comes from
    /// the option above, not from this field.
    ///
    /// The encode role is the caller's to set, since the native encoder
    /// reports none: `disaggregation_mode` then stays `Encode`, and the model
    /// comes from `encoder`. `route_to_encoder` is kept on an aggregated
    /// language worker, which then takes media only as an encoder result.
    pub worker: WorkerConfig,
}

impl SglangEngineOptions {
    /// Options for the SGLang listener at `endpoint`, with default transport
    /// and worker settings.
    pub fn new(endpoint: GrpcEndpoint) -> Self {
        Self {
            endpoint,
            transport: GrpcTransportConfig::default(),
            bootstrap_host: None,
            bootstrap_host_fallback: BootstrapHostFallback::default(),
            native_http_max_event_bytes: DEFAULT_NATIVE_HTTP_MAX_EVENT_BYTES,
            structural_tag: None,
            encoder: SglangEncoderOptions::default(),
            worker: WorkerConfig::default(),
        }
    }

    /// Reject settings this engine cannot serve, before contacting SGLang.
    pub fn validate(&self) -> Result<(), DynamoError> {
        self.transport.validate()?;
        if !self.worker.disaggregation_mode.is_encode() {
            if self.encoder.is_set() {
                return Err(client::invalid_argument(
                    "the --encoder-* options require --disaggregation-mode encode",
                ));
            }
            return Ok(());
        }
        if self.worker.route_to_encoder {
            return Err(client::invalid_argument(
                "--route-to-encoder is not meaningful on an encode worker",
            ));
        }
        self.encoder_model_path().map(|_| ())
    }

    /// The model an encode worker serves, which the native encoder does not
    /// report.
    fn encoder_model_path(&self) -> Result<&str, DynamoError> {
        self.encoder
            .model_path
            .as_deref()
            .filter(|path| !path.trim().is_empty())
            .ok_or_else(|| {
                client::invalid_argument(
                    "--disaggregation-mode encode requires --encoder-model-path",
                )
            })
    }
}

impl SglangEngine {
    /// Ask SGLang what it serves, then build the engine and the worker
    /// configuration that serves it. Waits for SGLang to answer, up to
    /// `transport.startup_deadline`.
    pub async fn connect(
        options: SglangEngineOptions,
    ) -> Result<(Self, WorkerConfig), DynamoError> {
        options.validate()?;
        // The native encoder serves HTTP only, so it has no discovery RPCs.
        if options.worker.disaggregation_mode.is_encode() {
            return Self::from_encoder_options(options);
        }
        let discovery = client::bootstrap_discover(&options.endpoint, &options.transport).await?;
        Self::from_discovered(options, discovery)
    }

    /// An encode worker for SGLang's native HTTP encoder at `endpoint`. The
    /// encoder reports no metadata, so the model comes from the options.
    fn from_encoder_options(
        options: SglangEngineOptions,
    ) -> Result<(Self, WorkerConfig), DynamoError> {
        let model_path = options.encoder_model_path()?.to_string();
        let SglangEngineOptions {
            endpoint,
            transport,
            native_http_max_event_bytes,
            structural_tag,
            encoder,
            worker,
            ..
        } = options;
        let nonblank = |value: Option<String>| value.filter(|value| !value.trim().is_empty());
        let tokenizer = nonblank(encoder.tokenizer_path).unwrap_or_else(|| model_path.clone());
        let served_model_name = nonblank(encoder.served_model_name);
        let service = Encoder::new(
            &endpoint,
            encoder.advertise_endpoint.as_deref(),
            model_path,
            served_model_name.clone(),
            transport.connect_attempt_timeout,
        )?;
        // A loopback address here reaches only language workers on this host.
        tracing::info!(
            %endpoint,
            advertised = service.advertised(),
            model = %tokenizer,
            "sglang sidecar configured for a native HTTP encoder"
        );

        let disaggregation_mode = DisaggregationMode::Encode;
        let config = WorkerConfig {
            component: disaggregation_mode
                .registration_component(&worker.component)
                .to_string(),
            disaggregation_mode,
            model_name: tokenizer,
            served_model_name,
            model_input: ModelInput::Tokens,
            structural_tag: resolve_structural_tag(structural_tag.as_ref(), true),
            route_to_encoder: false,
            ..worker
        };

        Ok((
            Self {
                endpoint,
                transport,
                disaggregation_mode,
                decode_allocation_policy: "early".to_string(),
                defer_decode_handoff: false,
                bootstrap_host: None,
                service: NativeService::Encoder(Box::new(service)),
                route_to_encoder: false,
                native_http_max_event_bytes: native_http_max_event_bytes.get(),
                state: OnceCell::new(),
                cancel: CancellationToken::new(),
                lost: CancellationToken::new(),
                lost_reason: Arc::default(),
            },
            config,
        ))
    }

    /// A language worker, whose role and identity SGLang reports.
    fn from_discovered(
        options: SglangEngineOptions,
        discovery: EngineInfo,
    ) -> Result<(Self, WorkerConfig), DynamoError> {
        let SglangEngineOptions {
            endpoint,
            transport,
            bootstrap_host,
            bootstrap_host_fallback,
            native_http_max_event_bytes,
            structural_tag,
            encoder: _,
            worker,
        } = options;
        let disaggregation_mode = discovery.disaggregation_mode;
        let decode_allocation_policy = discovery.normalized_decode_allocation_policy().to_string();
        let defer_decode_handoff =
            disaggregation_mode.is_prefill() && discovery.defers_decode_handoff();
        let route_to_encoder = worker.route_to_encoder;
        if route_to_encoder && disaggregation_mode != DisaggregationMode::Aggregated {
            return Err(client::invalid_argument(
                "--route-to-encoder requires an aggregated SGLang worker; split prefill/decode \
                 with an external encoder is not supported",
            ));
        }
        let bootstrap_host = if disaggregation_mode.is_prefill() {
            resolve_bootstrap_host(
                bootstrap_host.as_deref(),
                bootstrap_host_fallback,
                &endpoint,
                &discovery,
            )?
        } else {
            None
        };
        if disaggregation_mode.is_prefill() {
            discovery_bootstrap_port(&discovery)?;
        }
        tracing::info!(
            %endpoint,
            mode = ?disaggregation_mode,
            defer_decode_handoff,
            model = %discovery.model_path,
            listeners = discovery.table.len(),
            "sglang sidecar bootstrapped native gRPC discovery"
        );

        let config = WorkerConfig {
            component: disaggregation_mode
                .registration_component(&worker.component)
                .to_string(),
            disaggregation_mode,
            model_name: discovery.tokenizer_path.clone(),
            served_model_name: discovery.served_model_name.clone(),
            model_input: ModelInput::Tokens,
            reasoning_parser: worker
                .reasoning_parser
                .or_else(|| discovery.reasoning_parser.clone()),
            tool_call_parser: worker
                .tool_call_parser
                .or_else(|| discovery.tool_call_parser.clone()),
            structural_tag: resolve_structural_tag(structural_tag.as_ref(), true),
            route_to_encoder,
            ..worker
        };

        Ok((
            Self {
                endpoint,
                transport,
                disaggregation_mode,
                decode_allocation_policy,
                defer_decode_handoff,
                bootstrap_host,
                service: NativeService::Language(discovery.table),
                route_to_encoder,
                native_http_max_event_bytes: native_http_max_event_bytes.get(),
                state: OnceCell::new(),
                cancel: CancellationToken::new(),
                lost: CancellationToken::new(),
                lost_reason: Arc::default(),
            },
            config,
        ))
    }

    /// Report the engine lost once `serving` resolves with the reason.
    fn monitor(&self, serving: impl Future<Output = String> + Send + 'static) {
        let (stop, lost) = (self.cancel.child_token(), self.lost.clone());
        let reason = Arc::clone(&self.lost_reason);
        tokio::spawn(async move {
            tokio::select! {
                _ = stop.cancelled() => {}
                why = serving => {
                    let _ = reason.set(why);
                    lost.cancel();
                }
            }
        });
    }

    /// Connect to the listener for `dp_rank` and wait until it is healthy,
    /// then discover it. Errors name the listener.
    async fn start_listener(
        &self,
        endpoint: &GrpcEndpoint,
        dp_rank: u32,
        table: &NodeTable,
        deadline: Instant,
    ) -> Result<(Pool, EngineInfo), DynamoError> {
        async {
            let pool = Pool::connect(endpoint, &self.transport, deadline).await?;
            let mut control = pool.control_client();
            self.await_ready(&control, deadline, dp_rank, endpoint)
                .await?;
            let info = discovery::engine_info(client::discover(&mut control, deadline).await?)?;
            if info.disaggregation_mode != self.disaggregation_mode {
                return Err(client::invalid_argument(format!(
                    "SGLang role changed since bootstrap: registered as {:?}, now reports {:?}",
                    self.disaggregation_mode, info.disaggregation_mode
                )));
            }
            if self.disaggregation_mode.is_prefill()
                && info.normalized_decode_allocation_policy() != self.decode_allocation_policy
            {
                return Err(client::invalid_argument(format!(
                    "SGLang decode allocation policy changed since bootstrap: was {:?}, now reports {:?}",
                    self.decode_allocation_policy,
                    info.normalized_decode_allocation_policy()
                )));
            }
            if info.dp_rank != dp_rank || info.table.listeners != table.listeners {
                return Err(client::invalid_argument(
                    "SGLang's node listener table changed since bootstrap",
                ));
            }
            Ok((pool, info))
        }
        .await
        .map_err(|error: DynamoError| {
            DynamoError::builder()
                .error_type(error.error_type())
                .message(format!(
                    "SGLang listener for DP rank {dp_rank} at {endpoint}: {}",
                    error.message()
                ))
                .build()
        })
    }

    async fn await_ready(
        &self,
        client: &Client,
        deadline: Instant,
        dp_rank: u32,
        endpoint: &GrpcEndpoint,
    ) -> Result<(), DynamoError> {
        client::retry_until(
            self.transport.retry_interval,
            deadline,
            &format!("SGLang listener for DP rank {dp_rank} at {endpoint} is not healthy yet"),
            || {
                let mut client = client.clone();
                async move {
                    match client::health_check(&mut client, deadline).await {
                        Ok(true) => Retry::Stop(Ok(())),
                        Ok(false) => Retry::Again("SGLang reported unhealthy".to_string()),
                        Err(error) => Retry::Again(format!("HealthCheck RPC failed: {error}")),
                    }
                }
            },
            |reason| {
                client::engine_shutdown(format!(
                    "SGLang did not become healthy within {:?}: {reason}",
                    self.transport.startup_deadline
                ))
            },
        )
        .await
    }

    /// Each listener's native HTTP, when every listener's is ready; native
    /// `/generate` then reaches the request's own listener. Otherwise the
    /// sidecar serves gRPC only and warns.
    async fn native_http(
        &self,
        started: &[(Pool, EngineInfo)],
        endpoints: &[GrpcEndpoint],
        deadline: Instant,
    ) -> Result<Option<Vec<NativeHttp>>, DynamoError> {
        let mut native = Vec::with_capacity(started.len());
        for ((pool, info), endpoint) in started.iter().zip(endpoints) {
            let Some(http) = NativeHttp::discover(
                endpoint,
                info,
                AbortRpc::new(pool.control_client()),
                self.transport.connect_attempt_timeout,
                self.native_http_max_event_bytes,
            )?
            else {
                return Ok(None);
            };
            native.push(http);
        }
        let ready = native
            .iter()
            .map(|http| http.await_ready(deadline, self.transport.retry_interval));
        if let Err(error) = futures::future::try_join_all(ready).await {
            tracing::warn!(
                %error,
                "SGLang native HTTP generation is unavailable; continuing with gRPC"
            );
            return Ok(None);
        }
        let checks = native
            .iter()
            .map(|http| http.check_language_only(self.route_to_encoder, deadline));
        futures::future::try_join_all(checks).await?;
        Ok(Some(native))
    }
}

#[async_trait]
impl LLMEngine for SglangEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        if self.state.initialized() {
            return Err(client::engine_shutdown("sglang sidecar already started"));
        }
        let mode = self.disaggregation_mode;
        let table = match &self.service {
            NativeService::Language(table) => table,
            NativeService::Encoder(encoder) => {
                let config = encoder.start(&self.transport).await?;
                self.monitor(encoder.watch_serving());
                return Ok(config);
            }
        };

        // Every listener, concurrently, under one startup deadline: a node
        // registers only when all of its ranks can serve.
        let deadline = client::startup_deadline(self.transport.startup_deadline)?;
        let endpoints = (0..table.len())
            .map(|index| node::listener_endpoint(&self.endpoint, table, index))
            .collect::<Result<Vec<_>, _>>()?;
        let started = futures::future::try_join_all(table.listeners.iter().zip(&endpoints).map(
            |(entry, endpoint)| self.start_listener(endpoint, entry.dp_rank, table, deadline),
        ))
        .await?;
        let infos: Vec<_> = started.iter().map(|(_, info)| info).collect();
        let node = NodeInfo::from_listeners(table, &infos, mode)?;

        let mut config = build_engine_config(
            &node,
            mode,
            self.bootstrap_host.clone(),
            node.bootstrap_ports[0],
        )?;
        // Before native HTTP readiness, which may spend the rest of the
        // startup deadline: the worker group's DNS lookup needs some of it.
        let kv_event_sources = discover_kv_event_sources(&node, &mut config, deadline).await?;
        let native_http = self.native_http(&started, &endpoints, deadline).await?;
        if self.route_to_encoder {
            encoder::require_encoder_result(&mut config);
        }
        if native_http.is_some() {
            config
                .runtime_data
                .insert("sglang_generate".into(), true.into());
            config.runtime_data.insert(
                dynamo_model_card::local_model::runtime_config::GENERATE_ENGINE_INFO_RUNTIME_KEY
                    .into(),
                generate_engine_info(&node.engine),
            );
        }
        let mut native_http = native_http.map(Vec::into_iter);
        let listeners = started
            .into_iter()
            .zip(endpoints)
            .zip(&node.bootstrap_ports)
            .map(|(((pool, info), endpoint), bootstrap_port)| {
                let native_http = native_http.as_mut().and_then(Iterator::next);
                Listener {
                    dp_rank: info.dp_rank,
                    endpoint,
                    pool,
                    native_http,
                    bootstrap_port: *bootstrap_port,
                }
            })
            .collect::<Vec<_>>();
        let connection_count: usize = listeners.iter().map(|listener| listener.pool.len()).sum();
        let listeners = NodeListeners::new(node.start_rank, node.global_dp_size, listeners)?;
        let serving = listeners.watch_serving(self.transport.connect_attempt_timeout);

        let kv_event_source_count = kv_event_sources.len();
        let combined_token_limit = combined_token_limit(&node.engine);
        if lacks_draft_reserve(&node.engine) {
            tracing::warn!(
                "SGLang runs EAGLE speculative decoding but reports no draft-token reserve \
                 (GetServerInfo.num_reserved_tokens); it predates the api.v1 discovery fields \
                 listed in lib/sidecar/sglang/README.md, so no token budget is published"
            );
        }
        if combined_token_limit.is_none() {
            tracing::warn!("requests without max_tokens keep SGLang's 128-token default");
        }
        self.state
            .set(StartedState {
                listeners,
                kv_event_sources,
                combined_token_limit,
            })
            .map_err(|_| client::engine_shutdown("sglang sidecar already started"))?;
        tracing::info!(
            model = %config.model,
            mode = ?mode,
            dp_ranks = ?(node.start_rank..node.start_rank + node.size),
            dp_size = node.global_dp_size,
            listeners = ?table.listeners,
            bootstrap_ports = ?node.bootstrap_ports,
            connections = connection_count,
            kv_event_sources = kv_event_source_count,
            "sglang sidecar started"
        );
        self.monitor(serving);
        Ok(config)
    }

    async fn generate(
        &self,
        mut request: PreprocessedRequest,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
        if let NativeService::Encoder(encoder) = &self.service {
            return encoder.encode(request, ctx, self.cancel.child_token());
        }
        let state = self
            .state
            .get()
            .ok_or_else(|| client::engine_shutdown("generate called before start"))?;
        let encode = encoder::validate_consumer(&request, ctx.id(), self.route_to_encoder)?;
        let mode = self.disaggregation_mode;
        let listeners = &state.listeners;
        let dispatch = listeners.select(&request, mode)?;
        let listener = &listeners.listeners[dispatch.index];
        let dispatched = match encode {
            // The encode worker addressed its parts to this rid, and SGLang
            // registers with the encoder under its rid.
            Some(suffix) => listeners.dispatch_as(ctx.inner_arc(), dispatch.index, suffix),
            None => listeners.dispatch(ctx.inner_arc(), dispatch.index),
        };
        tracing::debug!(
            request_id = %ctx.id(),
            rid = dispatched.rid(),
            dp_rank = listener.dp_rank,
            listener = %listener.endpoint,
            "dispatching to SGLang listener"
        );
        let target = Target {
            bootstrap_host: self.bootstrap_host.as_deref(),
            bootstrap_port: listener.bootstrap_port,
            prefill_rank: dispatch.prefill_rank,
            global_dp_size: listeners.global_dp_size,
        };
        if let Some(native_request) =
            native_http::request(&request, dispatched.rid(), mode, target)?
        {
            let native_http = listener.native_http.clone().ok_or_else(|| {
                client::invalid_argument(
                    "native SGLang Generate is unavailable because no ready incremental HTTP endpoint was discovered",
                )
            })?;
            let stream = native_http.generate(native_request, ctx, self.cancel.child_token());
            return Ok(dispatched.attach(stream));
        }
        if request.stop_conditions.max_tokens.is_none() {
            request.stop_conditions.max_tokens = omitted_max_tokens_default(
                state.combined_token_limit,
                request.token_ids.len(),
                request.stop_conditions.min_tokens,
            );
        }
        let channel = listener.pool.stream_channel();
        let max_message_size = listener.pool.max_message_size;

        let prompt_tokens = request.token_ids.len() as u32;
        let return_tokens_as_ids = request
            .output_options
            .return_tokens_as_token_ids
            .unwrap_or(false);
        let (grpc_request, rendezvous) =
            build_generate_request(&request, dispatched.rid(), mode, target)?;
        let is_prefill = mode.is_prefill();
        let defer_decode_handoff = self.defer_decode_handoff;
        let mut prefill_handoff = if is_prefill { rendezvous } else { None };
        let cancel = self.cancel.child_token();
        let mut converter = ResponseConverter::new(
            is_prefill,
            return_tokens_as_ids,
            request.stop_conditions,
            prompt_tokens,
        );

        Ok(dispatched.attach(Box::pin(async_stream::stream! {
            if ctx.is_stopped() || cancel.is_cancelled() {
                yield Ok(LLMEngineOutput::cancelled().with_usage(usage(prompt_tokens, 0)));
                return;
            }
            let shutdown = cancel.clone();
            let stopped_ctx = ctx.inner_arc();
            let mut request_cancellation = Box::pin(async move { stopped_ctx.stopped().await });
            let mut shutdown_cancellation = Box::pin(async move { cancel.cancelled().await });

            let opened = tokio::select! {
                biased;
                _ = &mut request_cancellation => None,
                _ = &mut shutdown_cancellation => None,
                response = client::generate(channel, grpc_request, max_message_size) => Some(response),
            };
            let Some(opened) = opened else {
                yield Ok(LLMEngineOutput::cancelled().with_usage(usage(prompt_tokens, 0)));
                return;
            };
            let mut stream = match opened {
                Ok(response) => response.into_inner(),
                Err(status) => {
                    yield Err(client::stream_status_to_dynamo("Generate", status));
                    return;
                }
            };
            if is_prefill {
                if prefill_handoff.is_none() {
                    yield Err(client::protocol_error(
                        "SGLang gRPC prefill request is missing disaggregated params",
                    ));
                    return;
                }
                if !defer_decode_handoff
                    && let Some(output) = take_handoff_output(&mut prefill_handoff)
                {
                    // Publish the handoff only after the gRPC transport opens the
                    // response stream so decode can rendezvous while prefill runs.
                    yield Ok(output);
                }
            }

            loop {
                tokio::select! {
                    biased;
                    _ = &mut request_cancellation => {
                        yield Ok(LLMEngineOutput::cancelled().with_usage(converter.usage()));
                        break;
                    }
                    _ = &mut shutdown_cancellation => {
                        yield Ok(LLMEngineOutput::cancelled().with_usage(converter.usage()));
                        break;
                    }
                    message = stream.message() => {
                        let item = match message {
                            Ok(Some(item)) => item,
                            Ok(None) => {
                                yield Err(client::engine_shutdown(
                                    "SGLang closed Generate before a finished response",
                                ));
                                break;
                            }
                            Err(status) => {
                                let status = dynamo_backend_common::transport::v14::response_status(status, max_message_size);
                                yield Err(client::stream_status_to_dynamo("Generate", status));
                                break;
                            }
                        };
                        match item.item {
                            Some(pb::generate_stream_item::Item::PrefillStarted(_)) => {
                                if is_prefill
                                    && let Some(output) = take_handoff_output(&mut prefill_handoff)
                                {
                                    yield Ok(output);
                                }
                            }
                            Some(pb::generate_stream_item::Item::Frame(frame)) => {
                                match converter.frame(frame) {
                                    Ok(FrameOutput::Skip) => {}
                                    Ok(FrameOutput::Delta(output)) => yield Ok(output),
                                    Ok(FrameOutput::Terminal(output)) => {
                                        if is_prefill
                                            && let Some(handoff_output) =
                                                take_handoff_output(&mut prefill_handoff)
                                        {
                                            yield Ok(handoff_output);
                                        }
                                        yield Ok(output);
                                        break;
                                    }
                                    Err(error) => {
                                        yield Err(error);
                                        break;
                                    }
                                }
                            }
                            // SGLang ends a request's stream after its error item.
                            Some(pb::generate_stream_item::Item::Error(error)) => {
                                let is_cancelled = ctx.is_stopped() || shutdown.is_cancelled();
                                yield converter.stream_error(&error, is_cancelled);
                                break;
                            }
                            None => {
                                yield Err(client::protocol_error(
                                    "SGLang Generate stream item has neither a frame nor an error",
                                ));
                                break;
                            }
                        }
                    }
                }
            }
        })))
    }

    /// An encode worker's release of an earlier encode runs no inference.
    fn is_cleanup_request(&self, request: &PreprocessedRequest) -> bool {
        self.disaggregation_mode.is_encode() && request.is_encoder_result_release()
    }

    /// Aborts the request by its dispatch's rid, on the listener that runs
    /// it, whether it was opened through gRPC or native HTTP.
    async fn abort(&self, ctx: Arc<dyn AsyncEngineContext>) {
        let Some(state) = self.state.get() else {
            return;
        };
        state
            .listeners
            .abort(&ctx, self.transport.connect_attempt_timeout)
            .await;
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.cancel.cancel();
        tracing::info!("sglang sidecar shutdown complete");
        Ok(())
    }

    async fn engine_lost(&self) -> DynamoError {
        self.lost.cancelled().await;
        let reason = self.lost_reason.get().map_or("unknown", String::as_str);
        client::engine_shutdown(format!("SGLang engine lost: {reason}"))
    }

    async fn kv_event_sources(&self) -> Result<Vec<KvEventSource>, DynamoError> {
        if self.disaggregation_mode.is_encode() {
            return Ok(Vec::new());
        }
        let state = self
            .state
            .get()
            .ok_or_else(|| client::engine_shutdown("sglang sidecar is not started"))?;
        Ok(state
            .kv_event_sources
            .iter()
            .map(|source| KvEventSource::Zmq {
                heartbeat_timeout: None,
                endpoint: source.endpoint.clone(),
                topic: source.topic.clone(),
                dp_rank: source.dp_rank,
                image_token_id: None,
                idempotent_stores: true,
            })
            .collect())
    }
}

pub(crate) fn discovery_bootstrap_port(discovery: &EngineInfo) -> Result<Option<u16>, DynamoError> {
    discovery
        .disaggregation_bootstrap_port
        .map(|port| {
            u16::try_from(port).map_err(|_| {
                client::protocol_error(format!(
                    "SGLang disaggregation_bootstrap_port is out of range: {port}"
                ))
            })
        })
        .transpose()
        .and_then(|port| {
            port.filter(|port| *port != 0).map_or_else(
                || {
                    Err(client::protocol_error(
                        "prefill SGLang server did not report disaggregation_bootstrap_port",
                    ))
                },
                |port| Ok(Some(port)),
            )
        })
}

fn resolve_bootstrap_host(
    explicit: Option<&str>,
    fallback: BootstrapHostFallback,
    endpoint: &GrpcEndpoint,
    discovery: &EngineInfo,
) -> Result<Option<String>, DynamoError> {
    match fallback {
        BootstrapHostFallback::LocalAddress => {
            let local_host = dynamo_runtime::utils::local_ip_for_advertise();
            resolve_bootstrap_host_with_local(explicit, endpoint.as_str(), discovery, &local_host)
        }
        BootstrapHostFallback::EndpointHost => Ok(Some(
            explicit_or_reported_bootstrap_host(explicit, discovery)
                .unwrap_or_else(|| endpoint.authority_host().to_string()),
        )),
    }
}

/// The caller's bootstrap host, then a routable one SGLang reports: its
/// `host`, then its `dist_init_addr`.
fn explicit_or_reported_bootstrap_host(
    explicit: Option<&str>,
    discovery: &EngineInfo,
) -> Option<String> {
    if let Some(host) = explicit.filter(|host| !host.trim().is_empty()) {
        return Some(host.trim().to_string());
    }
    let from_server = discovery
        .host
        .as_deref()
        .filter(|host| is_routable_host(host));
    if let Some(host) = from_server {
        return Some(host.trim().to_string());
    }
    discovery
        .dist_init_addr
        .as_deref()
        .and_then(host_from_address)
        .filter(|host| is_routable_host(host))
}

fn resolve_bootstrap_host_with_local(
    explicit: Option<&str>,
    endpoint: &str,
    discovery: &EngineInfo,
    local_host: &str,
) -> Result<Option<String>, DynamoError> {
    if let Some(host) = explicit_or_reported_bootstrap_host(explicit, discovery) {
        return Ok(Some(host));
    }
    if is_routable_host(local_host) {
        return Ok(Some(local_host.to_string()));
    }
    let from_endpoint = url::Url::parse(endpoint)
        .ok()
        .and_then(|url| url.host_str().map(str::to_string))
        .filter(|host| is_routable_host(host));
    from_endpoint.map(Some).ok_or_else(|| {
        client::invalid_argument(
            "could not derive a routable prefill bootstrap host; set `bootstrap_host` (`--bootstrap-host` on the sidecar)",
        )
    })
}

fn host_from_address(address: &str) -> Option<String> {
    let candidate = if address.contains("://") {
        address.to_string()
    } else {
        format!("tcp://{address}")
    };
    url::Url::parse(&candidate)
        .ok()
        .and_then(|url| url.host_str().map(str::to_string))
}

fn is_routable_host(host: &str) -> bool {
    let host = host.trim().trim_matches(&['[', ']'][..]);
    if host.is_empty()
        || host.eq_ignore_ascii_case("localhost")
        || host.to_ascii_lowercase().ends_with(".localhost")
    {
        return false;
    }
    host.parse::<IpAddr>()
        .map(|address| !address.is_loopback() && !address.is_unspecified())
        .unwrap_or(true)
}

/// The KV-event publishers of every listener of the node. Each must publish
/// at the registered block size; the worker group is published for
/// multi-node deployments.
async fn discover_kv_event_sources(
    node: &NodeInfo,
    config: &mut EngineConfig,
    deadline: Instant,
) -> Result<Vec<DiscoveredKvEventSource>, DynamoError> {
    let metadata = &node.kv_events;
    let llm = config
        .llm
        .as_ref()
        .ok_or_else(|| client::invalid_argument("KV sources require LLM registration"))?;
    metadata
        .validate_registration(llm.kv_cache_block_size)
        .map_err(|error| client::invalid_argument(error.to_string()))?;
    if let Some(group_id) = metadata
        .worker_group_id(deadline)
        .await
        .map_err(|error| client::invalid_argument(error.to_string()))?
    {
        config
            .runtime_data
            .insert(WORKER_GROUP_KEY.into(), group_id.into());
    }
    let sources: Vec<_> = metadata
        .kv_event_sources
        .iter()
        .map(|source| DiscoveredKvEventSource {
            endpoint: source.endpoint.clone(),
            topic: source.topic.clone(),
            dp_rank: source.dp_rank,
        })
        .collect();
    if !sources.is_empty() {
        tracing::info!(
            sources = sources.len(),
            "discovered SGLang ZMQ KV-event sources"
        );
    }
    Ok(sources)
}

/// Context length minus the speculative draft-token reserve, which SGLang
/// counts against the context once `max_new_tokens` is set. `None` when the
/// reserve is unknown.
fn combined_token_limit(discovery: &EngineInfo) -> Option<u32> {
    discovery
        .context_length?
        .checked_sub(discovery.num_reserved_tokens?)
}

/// EAGLE reserves at least one draft-token slot per request, so a server that
/// reports none predates the field and the reserve is unknown.
fn lacks_draft_reserve(discovery: &EngineInfo) -> bool {
    sglang_eagle_enabled(discovery.speculative_algorithm.as_deref())
        && discovery.num_reserved_tokens.is_none()
}

/// SGLang holds a request's grammar until its reasoning parser sees the end of thinking.
fn sglang_gates_reasoning(discovery: &EngineInfo) -> bool {
    discovery.reasoning_parser.is_some() && !discovery.skip_tokenizer_init
}

/// SGLang rejects token overflow unless `allow_auto_truncate` is set.
fn sglang_token_budget(discovery: &EngineInfo) -> Option<TokenBudget> {
    let truncates = discovery.allow_auto_truncate;
    Some(TokenBudget {
        combined_limit: combined_token_limit(discovery)?,
        reject_prompt_overflow: !truncates,
        reject_total_overflow: !truncates,
    })
}

/// SGLang's gRPC bridge turns an unset `max_new_tokens` into its 128-token
/// default, so ask for the room left in the context. Leave it unset when that
/// room cannot hold `min_tokens`, and SGLang clamps the request itself.
fn omitted_max_tokens_default(
    combined_token_limit: Option<u32>,
    prompt_len: usize,
    min_tokens: Option<u32>,
) -> Option<u32> {
    combined_token_limit?
        .checked_sub(u32::try_from(prompt_len).ok()?)
        .filter(|remaining| *remaining >= min_tokens.unwrap_or(0).max(1))
}

/// What the frontend's SGLang format needs to continue migrated requests.
/// All listeners of a node share one engine launch, so one listener's
/// settings describe them all.
fn generate_engine_info(engine: &EngineInfo) -> serde_json::Value {
    let preferred = engine
        .preferred_sampling_params
        .as_deref()
        .filter(|json| !json.is_empty())
        .map(|json| {
            // An unparsable value stays a string, and the frontend refuses to migrate.
            serde_json::from_str::<serde_json::Value>(json).unwrap_or_else(|_| json.into())
        });
    serde_json::json!({
        "preferred_sampling_params": preferred,
        "skip_tokenizer_init": engine.skip_tokenizer_init,
        "combined_token_limit": combined_token_limit(engine),
    })
}

/// The node's one worker registration: the start listener's identity and
/// limits, the least KV capacity of any listener, and DP ranks
/// `[start_rank, start_rank + size)`.
fn build_engine_config(
    node: &NodeInfo,
    mode: DisaggregationMode,
    bootstrap_host: Option<String>,
    bootstrap_port: Option<u16>,
) -> Result<EngineConfig, DynamoError> {
    let discovery = &node.engine;
    let page_size = discovery.page_size;
    let kv_cache_block_size = page_size.map(|size| size.saturating_mul(discovery.dcp_size));
    let max_total_tokens = discovery.max_total_num_tokens;
    let total_kv_blocks = match (max_total_tokens, page_size) {
        (Some(tokens), Some(page_size)) if page_size > 0 => {
            Some(tokens.saturating_add(u64::from(page_size) - 1) / u64::from(page_size))
        }
        _ => None,
    };
    let max_num_seqs = discovery.max_num_seqs;
    let max_num_batched_tokens = discovery.max_prefill_tokens.or(max_total_tokens);

    if mode.is_prefill() && (bootstrap_host.is_none() || bootstrap_port.is_none()) {
        return Err(client::protocol_error(
            "prefill SGLang discovery did not provide a usable bootstrap address",
        ));
    }

    let enable_eagle = sglang_eagle_enabled(discovery.speculative_algorithm.as_deref());

    let mut runtime_data = HashMap::new();
    runtime_data.insert(
        "grpc_service".to_string(),
        Value::String(GRPC_SERVICE.to_string()),
    );
    if let Some(total_tokens) = discovery.native_offloading_capacity {
        runtime_data.insert(
            "native_offloading_capacity".to_string(),
            serde_json::json!({"total_tokens": total_tokens}),
        );
    }
    if sglang_gates_reasoning(discovery) {
        runtime_data.insert(
            TOOL_CALL_STRUCTURAL_TAG_REASONING_GATE_RUNTIME_KEY.to_string(),
            Value::Bool(true),
        );
    }
    if let Some(token_budget) = sglang_token_budget(discovery) {
        runtime_data.insert(
            TOKEN_BUDGET_RUNTIME_KEY.to_string(),
            serde_json::to_value(token_budget).expect("token budget is serializable"),
        );
    }
    if mode.is_prefill() || mode.is_decode() {
        runtime_data.insert(
            DISAGG_PREFILL_CANCEL_ANYTIME_V1.to_string(),
            Value::Bool(true),
        );
    }

    Ok(EngineConfig {
        model: discovery.model_path.clone(),
        served_model_name: discovery.served_model_name.clone(),
        model_aliases: Vec::new(),
        runtime_data,
        llm: Some(LlmRegistration {
            context_length: discovery.context_length,
            kv_cache_block_size,
            total_kv_blocks,
            max_num_seqs,
            max_num_batched_tokens,
            max_gpu_lora_count: None,
            data_parallel_size: Some(node.size),
            data_parallel_start_rank: Some(node.start_rank),
            enable_eagle,
            bootstrap_host: mode.is_prefill().then_some(bootstrap_host).flatten(),
            // With several DP ranks or deferred decode handoff, register no port:
            // the frontend then takes the bootstrap address from the prefill stream.
            bootstrap_port: (mode.is_prefill()
                && node.global_dp_size <= 1
                && !discovery.defers_decode_handoff())
            .then_some(bootstrap_port)
            .flatten(),
        }),
    })
}

fn take_handoff_output(prefill_handoff: &mut Option<Value>) -> Option<LLMEngineOutput> {
    prefill_handoff.take().map(|handoff| LLMEngineOutput {
        disaggregated_params: Some(Box::new(handoff)),
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use std::time::Duration;
    use tokio::time::Instant;

    use std::num::NonZeroUsize;

    use dynamo_backend_common::structural_tag::StructuralTagFlag;
    use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig};
    use dynamo_backend_common::{BackendError, DynamoError, ErrorType, ModelInput, WorkerConfig};
    use dynamo_model_card::local_model::runtime_config::{StructuralTagConfig, StructuralTagScope};
    use serde_json::json;

    use super::{
        BootstrapHostFallback, DisaggregationMode, DiscoveredKvEventSource, EngineConfig,
        EngineInfo, SglangEncoderOptions, SglangEngine, SglangEngineOptions, WORKER_GROUP_KEY,
        combined_token_limit, discovery_bootstrap_port, lacks_draft_reserve,
        omitted_max_tokens_default, resolve_bootstrap_host, resolve_bootstrap_host_with_local,
        sglang_eagle_enabled,
    };
    use crate::discovery;
    use crate::node::node_of;
    use crate::proto as pb;

    /// The registration of one listener's node.
    fn build_engine_config(
        info: &EngineInfo,
        mode: DisaggregationMode,
        bootstrap_host: Option<String>,
        bootstrap_port: Option<u16>,
    ) -> Result<EngineConfig, DynamoError> {
        super::build_engine_config(
            &node_of(std::slice::from_ref(info), DisaggregationMode::Aggregated)?,
            mode,
            bootstrap_host,
            bootstrap_port,
        )
    }

    async fn discover_kv_event_sources(
        info: &EngineInfo,
        config: &mut EngineConfig,
        deadline: Instant,
    ) -> Result<Vec<DiscoveredKvEventSource>, DynamoError> {
        super::discover_kv_event_sources(
            &node_of(std::slice::from_ref(info), DisaggregationMode::Aggregated)?,
            config,
            deadline,
        )
        .await
    }

    /// The discovery RPC responses of one engine.
    struct Reported {
        model: pb::GetModelInfoResponse,
        server: pb::GetServerInfoResponse,
        deployment: pb::DeploymentInfo,
    }

    fn try_discovery(update: impl FnOnce(&mut Reported)) -> Result<EngineInfo, DynamoError> {
        let mut reported = Reported {
            model: pb::GetModelInfoResponse {
                model_path: "model".into(),
                tokenizer_path: "tokenizer".into(),
                ..Default::default()
            },
            server: pb::GetServerInfoResponse {
                incremental_streaming_output: true,
                ..Default::default()
            },
            deployment: pb::DeploymentInfo {
                nnodes: 1,
                dp_size: 1,
                dcp_size: 1,
                ..Default::default()
            },
        };
        update(&mut reported);
        let Reported {
            model,
            mut server,
            deployment,
        } = reported;
        server.deployment_info = Some(deployment);
        discovery::engine_info(discovery::parse_discovery(model, server, Vec::new())?)
    }

    /// The engine's view of discovery responses that `update` rewrites.
    fn discovery(update: impl FnOnce(&mut Reported)) -> EngineInfo {
        try_discovery(update).unwrap()
    }

    #[test]
    fn generate_engine_info_advertises_the_launch_settings() {
        let info = discovery(|reported| {
            reported.model.preferred_sampling_params = Some(r#"{"max_new_tokens": 9}"#.into());
            reported.server.skip_tokenizer_init = true;
            reported.server.max_context_length = 4096;
            reported.server.num_reserved_tokens = 4;
        });
        assert_eq!(
            super::generate_engine_info(&info),
            json!({
                "preferred_sampling_params": {"max_new_tokens": 9},
                "skip_tokenizer_init": true,
                "combined_token_limit": 4092,
            })
        );
        for (raw, advertised) in [("", json!(null)), ("not json", json!("not json"))] {
            let info = discovery(|reported| {
                reported.model.preferred_sampling_params = Some(raw.into());
            });
            assert_eq!(
                super::generate_engine_info(&info)["preferred_sampling_params"],
                advertised
            );
        }
    }

    fn options() -> SglangEngineOptions {
        let endpoint = GrpcEndpoint::parse("worker.example:30001", "--grpc-endpoint").unwrap();
        SglangEngineOptions {
            transport: GrpcTransportConfig {
                connections: NonZeroUsize::new(3).unwrap(),
                connect_attempt_timeout: Duration::from_secs(7),
                retry_interval: Duration::from_secs(2),
                startup_deadline: Duration::from_secs(11),
                ..GrpcTransportConfig::default()
            },
            worker: WorkerConfig {
                namespace: "test-namespace".into(),
                component: "custom-component".into(),
                endpoint: "tokens".into(),
                endpoint_types: "completions".into(),
                custom_jinja_template: Some("template.jinja".into()),
                exclude_tools_when_tool_choice_none: false,
                enable_rl: true,
                ..WorkerConfig::default()
            },
            ..SglangEngineOptions::new(endpoint)
        }
    }

    #[test]
    fn worker_preserves_options_and_uses_discovered_identity_and_role() {
        for (mode, component) in [("aggregated", "custom-component"), ("decode", "backend")] {
            let mut options = options();
            // SGLang's reported role wins over the caller's.
            options.worker.disaggregation_mode = DisaggregationMode::Prefill;
            let mut discovery = discovery(|reported| {
                reported.server.disaggregation_mode = mode.into();
            });
            discovery.served_model_name = Some("public-model".into());
            let (engine, config) = SglangEngine::from_discovered(options, discovery).unwrap();

            assert_eq!(config.namespace, "test-namespace");
            assert_eq!(config.component, component);
            assert_eq!(config.endpoint, "tokens");
            assert_eq!(config.endpoint_types, "completions");
            assert_eq!(
                config.custom_jinja_template.as_deref(),
                Some(std::path::Path::new("template.jinja"))
            );
            assert_eq!(config.model_name, "tokenizer");
            assert_eq!(config.served_model_name.as_deref(), Some("public-model"));
            assert!(matches!(config.model_input, ModelInput::Tokens));
            assert!(!config.exclude_tools_when_tool_choice_none);
            assert!(!config.route_to_encoder);
            assert!(config.enable_rl);
            assert_eq!(
                config.disaggregation_mode.as_str(),
                if mode == "aggregated" {
                    "agg"
                } else {
                    "decode"
                }
            );
            assert_eq!(engine.disaggregation_mode, config.disaggregation_mode);
            assert_eq!(engine.endpoint.as_str(), "http://worker.example:30001");
            assert_eq!(engine.transport.connections.get(), 3);
            assert_eq!(engine.transport.connect_attempt_timeout.as_secs(), 7);
            assert_eq!(engine.transport.retry_interval.as_secs(), 2);
            assert_eq!(engine.transport.startup_deadline.as_secs(), 11);
            assert!(engine.bootstrap_host.is_none());
            assert!(
                matches!(&engine.service, super::NativeService::Language(table) if table.len() == 1)
            );
            assert!(!engine.state.initialized());
        }
    }

    #[test]
    fn worker_parsers_prefer_cli_then_discovery() {
        for (cli_reasoning, cli_tools, expected_reasoning, expected_tools) in [
            (
                Some("cli-reasoning"),
                Some("cli-tools"),
                "cli-reasoning",
                "cli-tools",
            ),
            (Some("cli-reasoning"), None, "cli-reasoning", "native-tools"),
            (None, None, "native-reasoning", "native-tools"),
        ] {
            let mut options = options();
            options.worker.reasoning_parser = cli_reasoning.map(str::to_string);
            options.worker.tool_call_parser = cli_tools.map(str::to_string);
            let (_, config) = SglangEngine::from_discovered(
                options,
                discovery(|reported| {
                    reported.model.reasoning_parser = Some("native-reasoning".into());
                    reported.model.tool_call_parser = Some("native-tools".into());
                }),
            )
            .unwrap();
            assert_eq!(config.reasoning_parser.as_deref(), Some(expected_reasoning));
            assert_eq!(config.tool_call_parser.as_deref(), Some(expected_tools));
        }
        for native in [Some(String::new()), None] {
            let (_, config) = SglangEngine::from_discovered(
                options(),
                discovery(|reported| {
                    reported.model.reasoning_parser = native.clone();
                    reported.model.tool_call_parser = native;
                }),
            )
            .unwrap();
            assert!(config.reasoning_parser.is_none());
            assert!(config.tool_call_parser.is_none());
        }
    }

    #[test]
    fn structural_tags_are_on_unless_the_caller_says_otherwise() {
        let resolved = |flag: Option<StructuralTagFlag>| {
            let mut options = options();
            options.structural_tag = flag;
            let (_, config) = SglangEngine::from_discovered(options, discovery(|_| {})).unwrap();
            config.structural_tag
        };
        // No setting: on, as the sidecar is without `--dyn-structural-tag`.
        assert_eq!(resolved(None).unwrap().scope, StructuralTagScope::Always);
        // An explicit `false` is not the same as no setting.
        assert_eq!(resolved(Some(StructuralTagFlag(None))), None);
        let explicit = StructuralTagConfig {
            tool_arguments_any_order: true,
            ..Default::default()
        };
        assert_eq!(
            resolved(Some(StructuralTagFlag(Some(explicit.clone())))),
            Some(explicit)
        );
    }

    /// Options for an encode worker, whose endpoint nothing answers at.
    fn encoder_options(encoder: SglangEncoderOptions) -> SglangEngineOptions {
        let mut options = options();
        options.endpoint = GrpcEndpoint::parse("encoder.example:30002", "--grpc-endpoint").unwrap();
        options.worker.disaggregation_mode = DisaggregationMode::Encode;
        options.encoder = encoder;
        options
    }

    async fn connect_error(options: SglangEngineOptions) -> DynamoError {
        let Err(error) = SglangEngine::connect(options).await else {
            panic!("the options must be rejected");
        };
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        error
    }

    /// The native encoder has no discovery RPCs, so `connect` builds an encode
    /// worker from its options without contacting the encoder.
    #[tokio::test]
    async fn encode_mode_registers_an_independent_encode_worker_from_its_options() {
        let (engine, config) = SglangEngine::connect(encoder_options(SglangEncoderOptions {
            model_path: Some("native-model".into()),
            tokenizer_path: Some("native-tokenizer".into()),
            served_model_name: Some("chat-model".into()),
            advertise_endpoint: None,
        }))
        .await
        .unwrap();
        assert!(matches!(engine.service, super::NativeService::Encoder(_)));
        assert_eq!(engine.disaggregation_mode, DisaggregationMode::Encode);
        assert_eq!(config.disaggregation_mode, DisaggregationMode::Encode);
        assert_eq!(config.namespace, "test-namespace");
        assert_eq!(config.component, "encode");
        assert_eq!(config.model_name, "native-tokenizer");
        assert_eq!(config.served_model_name.as_deref(), Some("chat-model"));
        assert!(matches!(config.model_input, ModelInput::Tokens));
        assert!(!config.route_to_encoder);

        let (_, config) = SglangEngine::connect(encoder_options(SglangEncoderOptions {
            model_path: Some("native-model".into()),
            ..Default::default()
        }))
        .await
        .unwrap();
        assert_eq!(config.model_name, "native-model");
        assert!(config.served_model_name.is_none());
    }

    #[tokio::test]
    async fn encode_mode_rejects_options_it_cannot_serve() {
        // The native encoder reports no model, so the caller must name it.
        for model_path in [None, Some("  ".to_string())] {
            let error = connect_error(encoder_options(SglangEncoderOptions {
                model_path,
                ..Default::default()
            }))
            .await;
            assert!(
                error.to_string().contains("--encoder-model-path"),
                "{error}"
            );
        }

        let mut routed = encoder_options(SglangEncoderOptions {
            model_path: Some("model".into()),
            ..Default::default()
        });
        routed.worker.route_to_encoder = true;
        let error = connect_error(routed).await;
        assert!(error.to_string().contains("--route-to-encoder"), "{error}");

        let wildcard = encoder_options(SglangEncoderOptions {
            model_path: Some("model".into()),
            advertise_endpoint: Some("0.0.0.0:30002".into()),
            ..Default::default()
        });
        let error = connect_error(wildcard).await;
        assert!(error.to_string().contains("wildcard"), "{error}");
    }

    /// Reaching discovery would spend the startup deadline at the fixture's
    /// unanswered endpoint and fail as a connection error.
    #[tokio::test]
    async fn encoder_options_are_refused_on_a_language_worker() {
        let mut options = options();
        options.encoder.model_path = Some("model".into());
        let error = connect_error(options).await;
        assert!(
            error.to_string().contains("--disaggregation-mode encode"),
            "{error}"
        );
    }

    #[test]
    fn route_to_encoder_requires_an_aggregated_worker() {
        for mode in ["aggregated", "prefill", "decode"] {
            let mut options = options();
            options.bootstrap_host = Some("prefill".into());
            options.worker.route_to_encoder = true;
            let info = discovery(|reported| {
                reported.server.disaggregation_mode = mode.into();
                reported.deployment.disaggregation_bootstrap_port = Some(4100);
            });
            match SglangEngine::from_discovered(options, info) {
                Ok((engine, config)) => {
                    assert_eq!(mode, "aggregated");
                    assert!(engine.route_to_encoder);
                    assert!(config.route_to_encoder);
                }
                Err(error) => {
                    assert_ne!(mode, "aggregated");
                    assert_eq!(
                        error.error_type(),
                        ErrorType::Backend(BackendError::InvalidArgument)
                    );
                    assert!(error.to_string().contains("split prefill/decode"));
                }
            }
        }
    }

    #[tokio::test]
    async fn unrepresentable_startup_deadline_is_rejected_not_a_panic() {
        let mut options = options();
        options.transport.startup_deadline = Duration::MAX;
        let Err(error) = SglangEngine::connect(options).await else {
            panic!("a startup deadline past the clock's range must be rejected");
        };
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(error.to_string().contains("gRPC startup deadline"));
    }

    #[tokio::test]
    async fn zero_retry_interval_is_rejected_before_discovery() {
        let mut options = options();
        options.transport.retry_interval = Duration::ZERO;
        // Reaching discovery would retry the fixture's unanswered endpoint
        // without a pause until the startup deadline.
        let Err(error) = SglangEngine::connect(options).await else {
            panic!("a zero retry interval must be rejected");
        };
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(error.to_string().contains("retry_interval"), "{error}");
    }

    #[test]
    fn discovery_defers_start_time_validation() {
        // start() reports these where it resolves them, so bootstrap
        // construction still succeeds.
        let info = discovery(|reported| {
            reported.server.port = 65_536;
            reported.deployment.nnodes = 2;
        });
        SglangEngine::from_discovered(options(), info.clone()).unwrap();
        let port_error = info.http_port.as_ref().unwrap().as_ref().unwrap_err();
        assert!(port_error.to_string().contains("GetServerInfo.port"));
        let kv_error = info.kv_events.as_ref().unwrap_err();
        assert!(
            kv_error
                .to_string()
                .contains("multinode deployments require dist_init_addr")
        );
        // start() reports the KV error when it joins the node's listeners.
        assert!(node_of(&[info], DisaggregationMode::Aggregated).is_err());
    }

    /// One worker covers every listener of the node: their contiguous DP
    /// ranks and the least KV capacity; a prefill with several DP ranks
    /// registers no bootstrap port.
    #[test]
    fn node_registration_covers_every_listener() {
        let listener = |rank: u32| {
            discovery(|reported| {
                let offset = rank - 2;
                reported.server.port = 30_000 + offset;
                reported.server.max_total_num_tokens = Some(1024 - u64::from(offset) * 64);
                reported.server.disaggregation_mode = "prefill".into();
                reported.deployment.dp_size = 4;
                reported.deployment.dp_rank = Some(rank);
                reported.deployment.page_size = Some(64);
                reported.deployment.enable_dp_attention = true;
                reported.deployment.max_running_requests = Some(256);
                reported.deployment.disaggregation_bootstrap_port = Some(30_000 + offset);
                reported.deployment.node_listeners = (0..2)
                    .map(|offset| pb::NodeRustListener {
                        port_offset: offset,
                        dp_rank: 2 + offset,
                        http_port: 30_000 + offset,
                        grpc_port: Some(30_010 + offset),
                    })
                    .collect();
            })
        };
        let node = node_of(&[listener(2), listener(3)], DisaggregationMode::Prefill).unwrap();
        assert_eq!(node.global_dp_size, 4);
        let config = super::build_engine_config(
            &node,
            DisaggregationMode::Prefill,
            Some("prefill.example".into()),
            node.bootstrap_ports[0],
        )
        .unwrap();
        let llm = config.llm.unwrap();
        assert_eq!(
            (llm.data_parallel_start_rank, llm.data_parallel_size),
            (Some(2), Some(2))
        );
        // ceil(960 / 64): the smaller listener's capacity.
        assert_eq!(llm.total_kv_blocks, Some(15));
        // 256 launch-wide over four attention-DP ranks.
        assert_eq!(llm.max_num_seqs, Some(64));
        // Several DP ranks: no registered port, so the frontend takes each
        // prefill's own.
        assert_eq!(llm.bootstrap_port, None);
    }

    #[test]
    fn bootstrap_port_requires_a_nonzero_u16() {
        for (value, expected) in [(1, 1), (65535, u16::MAX)] {
            assert_eq!(
                discovery_bootstrap_port(&discovery(|reported| {
                    reported.deployment.disaggregation_bootstrap_port = Some(value);
                }))
                .unwrap(),
                Some(expected)
            );
        }
        for value in [None, Some(0), Some(65536)] {
            let error = discovery_bootstrap_port(&discovery(|reported| {
                reported.deployment.disaggregation_bootstrap_port = value;
            }))
            .unwrap_err();
            assert_eq!(
                error.error_type(),
                ErrorType::Backend(BackendError::Unknown)
            );
            assert!(error.to_string().contains("disaggregation_bootstrap_port"));
        }
    }

    /// The bootstrap host candidates discovery reports.
    fn hosts(host: &str, dist_init_addr: Option<&str>) -> EngineInfo {
        discovery(|reported| {
            reported.server.host = host.into();
            reported.deployment.dist_init_addr = dist_init_addr.map(str::to_string);
        })
    }

    #[test]
    fn bootstrap_host_falls_back_to_remote_endpoint_and_preserves_ipv6() {
        for (info, endpoint, expected) in [
            (
                hosts("localhost", Some("worker.localhost:20000")),
                "http://remote.example:30001",
                "remote.example",
            ),
            (
                hosts("", Some("tcp://[2001:db8::1]:20000")),
                "http://127.0.0.1:30001",
                "[2001:db8::1]",
            ),
        ] {
            let host =
                resolve_bootstrap_host_with_local(Some(" "), endpoint, &info, "::1").unwrap();
            assert_eq!(host.as_deref(), Some(expected));
        }
    }

    #[test]
    fn registration_preserves_identity_and_optional_limits() {
        let mut info = discovery(|reported| {
            reported.server.max_context_length = 4096;
            reported.server.max_total_num_tokens = Some(512);
            reported.deployment.max_prefill_tokens = 128;
            reported.deployment.max_running_requests = Some(32);
        });
        info.served_model_name = Some("public-model".into());
        let config =
            build_engine_config(&info, DisaggregationMode::Aggregated, None, None).unwrap();
        assert_eq!(config.model, "model");
        assert_eq!(config.served_model_name.as_deref(), Some("public-model"));
        assert_eq!(
            config.runtime_data.get("grpc_service"),
            Some(&json!("sglang.api.v1.SglangService"))
        );
        let llm = config.llm.unwrap();
        assert_eq!(llm.context_length, Some(4096));
        assert_eq!(llm.max_num_batched_tokens, Some(128));
        assert_eq!(llm.max_num_seqs, Some(32));
        assert_eq!(llm.kv_cache_block_size, None);
        assert_eq!(llm.total_kv_blocks, None);

        // Zero is proto3's unset prefill limit.
        let info = discovery(|reported| {
            reported.server.max_total_num_tokens = Some(512);
        });
        assert_eq!(
            build_engine_config(&info, DisaggregationMode::Aggregated, None, None)
                .unwrap()
                .llm
                .unwrap()
                .max_num_batched_tokens,
            Some(512)
        );
        let llm = build_engine_config(
            &discovery(|_| {}),
            DisaggregationMode::Aggregated,
            None,
            None,
        )
        .unwrap()
        .llm
        .unwrap();
        assert_eq!(
            (
                llm.context_length,
                llm.max_num_seqs,
                llm.max_num_batched_tokens
            ),
            (None, None, None)
        );
        assert_eq!(
            (llm.data_parallel_start_rank, llm.data_parallel_size),
            (Some(0), Some(1))
        );
    }

    #[test]
    fn registration_requires_bootstrap_address_only_for_prefill() {
        for (host, port) in [
            (None, None),
            (Some("prefill.example"), None),
            (None, Some(8998)),
        ] {
            let error = build_engine_config(
                &discovery(|_| {}),
                DisaggregationMode::Prefill,
                host.map(str::to_string),
                port,
            )
            .unwrap_err();
            assert_eq!(
                error.error_type(),
                ErrorType::Backend(BackendError::Unknown)
            );
            assert!(error.to_string().contains("usable bootstrap address"));
        }
        for mode in [
            DisaggregationMode::Aggregated,
            DisaggregationMode::Decode,
            DisaggregationMode::Prefill,
        ] {
            let llm = build_engine_config(
                &discovery(|_| {}),
                mode,
                Some("prefill.example".into()),
                Some(8998),
            )
            .unwrap()
            .llm
            .unwrap();
            assert_eq!(
                llm.bootstrap_host.as_deref(),
                mode.is_prefill().then_some("prefill.example")
            );
            assert_eq!(llm.bootstrap_port, mode.is_prefill().then_some(8998));
        }
    }

    #[tokio::test]
    async fn kv_event_sources_match_registration_and_publish_the_worker_group() {
        // Node 0 of a two-node tensor-parallel deployment with one DP rank.
        let info = |block_size: u32, sources: bool| {
            discovery(|reported| {
                reported.deployment.nnodes = 2;
                reported.deployment.page_size = Some(64);
                reported.deployment.dcp_size = 2;
                reported.deployment.dist_init_addr = Some("127.0.0.1:2345".into());
                if sources {
                    reported.deployment.kv_event_sources = vec![pb::KvEventSource {
                        dp_rank: 0,
                        endpoint: "tcp://127.0.0.1:5557".into(),
                        topic: "kv".into(),
                        block_size,
                    }];
                }
            })
        };
        async fn resolve(
            info: EngineInfo,
        ) -> Result<(Vec<DiscoveredKvEventSource>, EngineConfig), DynamoError> {
            let mut config =
                build_engine_config(&info, DisaggregationMode::Aggregated, None, None).unwrap();
            discover_kv_event_sources(&info, &mut config, Instant::now() + Duration::from_secs(1))
                .await
                .map(|sources| (sources, config))
        }

        let (sources, config) = resolve(info(128, true)).await.unwrap();
        assert_eq!(
            sources,
            [DiscoveredKvEventSource {
                endpoint: "tcp://127.0.0.1:5557".to_string(),
                topic: "kv".to_string(),
                dp_rank: 0,
            }]
        );
        assert_eq!(
            config.runtime_data[WORKER_GROUP_KEY],
            "dist_init:tcp://127.0.0.1:2345"
        );

        // An empty list is authoritative and still publishes the group.
        let (sources, config) = resolve(info(128, false)).await.unwrap();
        assert!(sources.is_empty());
        assert!(config.runtime_data.contains_key(WORKER_GROUP_KEY));

        let error = resolve(info(64, true)).await.unwrap_err();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(
            error
                .to_string()
                .contains("block_size does not match the registration"),
            "{error}"
        );

        // A single-node engine has no worker group.
        let (_, config) = resolve(discovery(|_| {})).await.unwrap();
        assert!(!config.runtime_data.contains_key(WORKER_GROUP_KEY));
    }

    #[test]
    fn eagle_enabled_tracks_sglang_is_eagle_predicate() {
        let algorithm = |value: Option<&str>| {
            discovery(|reported| {
                reported.deployment.speculative_algorithm = value.map(str::to_string);
            })
            .speculative_algorithm
        };
        for name in [
            "EAGLE",
            "eagle",
            "EAGLE3",
            "FROZEN_KV_MTP",
            "NEXTN",
            " Eagle ",
        ] {
            assert!(
                sglang_eagle_enabled(algorithm(Some(name)).as_deref()),
                "{name:?} keys the radix cache by bigrams and must advertise enable_eagle"
            );
        }
        for name in [None, Some("NONE"), Some("NGRAM"), Some("STANDALONE")] {
            assert!(
                !sglang_eagle_enabled(algorithm(name).as_deref()),
                "{name:?} must not advertise enable_eagle"
            );
        }
    }

    #[test]
    fn combined_token_limit_subtracts_the_reported_draft_reserve() {
        let limit = |context: u32, reserved: u64| {
            combined_token_limit(&discovery(|reported| {
                reported.server.max_context_length = context;
                reported.server.num_reserved_tokens = reserved;
            }))
        };
        assert_eq!(limit(4096, 0), Some(4096));
        assert_eq!(limit(4096, 4), Some(4092));
        assert_eq!(limit(4, 5), None);
        // Zero is proto3's unset context length.
        assert_eq!(limit(0, 0), None);
    }

    /// EAGLE reserves at least one draft-token slot, so an EAGLE server that
    /// reports none predates the field. Its reserve is unknown: no budget is
    /// published and omitted max_tokens keep SGLang's default, rather than a
    /// budget the draft tokens would overrun.
    #[test]
    fn eagle_without_a_reported_draft_reserve_publishes_no_budget() {
        let info = |algorithm: Option<&str>, reserved: u64| {
            discovery(|reported| {
                reported.server.max_context_length = 4096;
                reported.server.num_reserved_tokens = reserved;
                reported.deployment.speculative_algorithm = algorithm.map(str::to_string);
            })
        };
        let budget = |info: &EngineInfo| {
            build_engine_config(info, DisaggregationMode::Aggregated, None, None)
                .unwrap()
                .runtime_data
                .remove("token_budget")
        };
        let old_eagle = info(Some("EAGLE"), 0);
        assert!(lacks_draft_reserve(&old_eagle));
        assert_eq!(combined_token_limit(&old_eagle), None);
        assert_eq!(budget(&old_eagle), None);

        assert!(!lacks_draft_reserve(&info(Some("EAGLE"), 4)));
        // Other algorithms reserve nothing, so zero is their real reserve.
        for algorithm in [None, Some("NGRAM")] {
            let info = info(algorithm, 0);
            assert!(!lacks_draft_reserve(&info), "{algorithm:?}");
            assert_eq!(combined_token_limit(&info), Some(4096), "{algorithm:?}");
            assert!(budget(&info).is_some(), "{algorithm:?}");
        }
    }

    #[test]
    fn reasoning_gate_follows_the_engine_reasoning_parser() {
        let gate = |parser: Option<&str>, skip_tokenizer_init: bool| {
            build_engine_config(
                &discovery(|reported| {
                    reported.model.reasoning_parser = parser.map(str::to_string);
                    reported.server.skip_tokenizer_init = skip_tokenizer_init;
                }),
                DisaggregationMode::Aggregated,
                None,
                None,
            )
            .unwrap()
            .runtime_data
            .remove("tool_call_structural_tag_reasoning_gate")
        };
        assert_eq!(gate(Some("kimi_k2"), false), Some(json!(true)));
        for (parser, skip_tokenizer_init) in
            [(None, false), (Some(""), false), (Some("kimi_k2"), true)]
        {
            assert_eq!(
                gate(parser, skip_tokenizer_init),
                None,
                "{parser:?} {skip_tokenizer_init}"
            );
        }
    }

    #[test]
    fn token_budget_follows_sglang_auto_truncation() {
        let budget = |context: u32, reserved: u64, truncates: bool| {
            build_engine_config(
                &discovery(|reported| {
                    reported.server.max_context_length = context;
                    reported.server.num_reserved_tokens = reserved;
                    reported.server.allow_auto_truncate = truncates;
                }),
                DisaggregationMode::Aggregated,
                None,
                None,
            )
            .unwrap()
            .runtime_data
            .remove("token_budget")
        };
        assert_eq!(
            budget(4096, 0, false),
            Some(json!({
                "combined_limit": 4096,
                "reject_prompt_overflow": true,
                "reject_total_overflow": true,
            }))
        );
        assert_eq!(
            budget(4096, 4, true),
            Some(json!({
                "combined_limit": 4092,
                "reject_prompt_overflow": false,
                "reject_total_overflow": false,
            }))
        );
        assert_eq!(budget(0, 0, false), None);
        assert_eq!(budget(4, 5, false), None);
    }

    #[test]
    fn omitted_max_tokens_default_fills_the_remaining_budget() {
        assert_eq!(omitted_max_tokens_default(Some(4096), 3, None), Some(4093));
        assert_eq!(omitted_max_tokens_default(Some(8), 3, Some(5)), Some(5));
        assert_eq!(omitted_max_tokens_default(Some(8), 3, Some(6)), None);
        assert_eq!(omitted_max_tokens_default(Some(3), 3, None), None);
        assert_eq!(omitted_max_tokens_default(None, 3, None), None);
    }

    #[test]
    fn registration_advertises_enable_eagle_for_eagle_servers() {
        let enable_eagle = |algorithm: Option<&str>| {
            build_engine_config(
                &discovery(|reported| {
                    reported.deployment.speculative_algorithm = algorithm.map(str::to_string);
                    reported.deployment.page_size = Some(256);
                }),
                DisaggregationMode::Aggregated,
                None,
                None,
            )
            .unwrap()
            .llm
            .unwrap()
            .enable_eagle
        };
        assert!(enable_eagle(Some("EAGLE")));
        assert!(!enable_eagle(None));
    }

    #[test]
    fn explicit_bootstrap_host_takes_precedence() {
        let host = resolve_bootstrap_host_with_local(
            Some("prefill.example"),
            "http://127.0.0.1:30001",
            &hosts("", Some("10.0.0.1:20000")),
            "10.0.0.2",
        )
        .unwrap();
        assert_eq!(host.as_deref(), Some("prefill.example"));
    }

    #[test]
    fn server_host_precedes_dist_init_addr() {
        let host = resolve_bootstrap_host_with_local(
            None,
            "http://127.0.0.1:30001",
            &hosts("10.0.0.1", Some("10.0.0.2:20000")),
            "10.0.0.3",
        )
        .unwrap();
        assert_eq!(host.as_deref(), Some("10.0.0.1"));
    }

    #[test]
    fn wildcard_server_host_uses_dist_init_addr() {
        let host = resolve_bootstrap_host_with_local(
            None,
            "http://127.0.0.1:30001",
            &hosts("0.0.0.0", Some("10.0.0.1:20000")),
            "10.0.0.2",
        )
        .unwrap();
        assert_eq!(host.as_deref(), Some("10.0.0.1"));
    }

    #[test]
    fn loopback_endpoint_uses_routable_local_address() {
        let host = resolve_bootstrap_host_with_local(
            None,
            "http://127.0.0.1:30001",
            &hosts("", None),
            "10.0.0.2",
        )
        .unwrap();
        assert_eq!(host.as_deref(), Some("10.0.0.2"));
    }

    #[test]
    fn endpoint_host_fallback_advertises_the_dialed_host() {
        let dialed = GrpcEndpoint::parse("[fd00::7]:30001", "--grpc-endpoint").unwrap();
        let host = |explicit: Option<&str>, info: EngineInfo| {
            resolve_bootstrap_host(
                explicit,
                BootstrapHostFallback::EndpointHost,
                &dialed,
                &info,
            )
            .unwrap()
            .unwrap()
        };
        // The caller's host, then a routable one SGLang reports, as for the
        // local-address fallback.
        assert_eq!(
            host(Some("prefill.example"), hosts("10.0.0.1", None)),
            "prefill.example"
        );
        assert_eq!(host(None, hosts("10.0.0.1", None)), "10.0.0.1");
        assert_eq!(host(None, hosts("", Some("10.0.0.2:20000"))), "10.0.0.2");
        // Otherwise the dialed host, in the bracketed form an address needs.
        assert_eq!(host(None, hosts("0.0.0.0", None)), "[fd00::7]");

        // The dialed host is used as it is given, never this process's
        // address: a loopback or Unix-socket endpoint advertises loopback, for
        // decode engines on SGLang's own host.
        for endpoint in ["127.0.0.1:30001", "unix:///run/sglang.sock"] {
            let dialed = GrpcEndpoint::parse(endpoint, "--grpc-endpoint").unwrap();
            let host = resolve_bootstrap_host(
                None,
                BootstrapHostFallback::EndpointHost,
                &dialed,
                &hosts("0.0.0.0", None),
            )
            .unwrap();
            assert_eq!(host.as_deref(), Some("127.0.0.1"), "{endpoint}");
        }
    }

    #[test]
    fn loopback_only_discovery_requires_override() {
        let error = resolve_bootstrap_host_with_local(
            None,
            "http://localhost:30001",
            &hosts("", Some("0.0.0.0:20000")),
            "127.0.0.1",
        )
        .unwrap_err();
        let message = error.to_string();
        // The option field for a typed caller, and the flag for the sidecar's operator.
        assert!(message.contains("set `bootstrap_host`"), "{message}");
        assert!(message.contains("`--bootstrap-host`"), "{message}");
    }

    #[test]
    fn dcp_registers_logical_kv_block_size() {
        let config = build_engine_config(
            &discovery(|reported| {
                reported.deployment.page_size = Some(64);
                reported.deployment.dcp_size = 8;
                reported.server.max_total_num_tokens = Some(1024);
            }),
            DisaggregationMode::Decode,
            None,
            None,
        )
        .unwrap();
        let registration = config.llm.unwrap();

        assert_eq!(registration.kv_cache_block_size, Some(512));
        assert_eq!(registration.total_kv_blocks, Some(16));
    }

    #[test]
    fn publishes_hicache_capacity() {
        let config = build_engine_config(
            &discovery(|reported| {
                reported.deployment.enable_hierarchical_cache = true;
                reported.deployment.hicache_size = 0;
                reported.deployment.hicache_ratio = Some(3.0);
                reported.deployment.hicache_write_policy = Some("write_through".into());
                reported.deployment.page_size = Some(16);
                reported.server.max_total_num_tokens = Some(100);
            }),
            DisaggregationMode::Decode,
            None,
            None,
        )
        .unwrap();

        assert_eq!(
            config.runtime_data.get("native_offloading_capacity"),
            Some(&json!({"total_tokens": 204}))
        );
    }

    #[test]
    fn supports_deepseek_v4_hicache_capacity() {
        let capacity = |architecture: &str, host_total_tokens: Option<u64>| {
            build_engine_config(
                &discovery(|reported| {
                    reported.model.architectures = vec![architecture.to_string()];
                    reported.deployment.enable_hierarchical_cache = true;
                    reported.deployment.hicache_size = 0;
                    reported.deployment.hicache_ratio = Some(2.0);
                    reported.deployment.hicache_write_policy = Some("write_back".into());
                    reported.deployment.hicache_host_total_tokens = host_total_tokens;
                    reported.deployment.page_size = Some(256);
                    reported.server.max_total_num_tokens = Some(8192);
                }),
                DisaggregationMode::Decode,
                None,
                None,
            )
            .unwrap()
            .runtime_data
            .remove("native_offloading_capacity")
        };
        for architecture in [
            "DeepseekV4ForCausalLM",
            "DeepseekV4ForCausalLMNextN",
            "DeepseekV4ForCausalLMDSpark",
        ] {
            assert_eq!(
                capacity(architecture, None),
                Some(json!({"total_tokens": 16384})),
                "{architecture}"
            );
        }
        assert_eq!(
            capacity("DeepseekV4ForCausalLM", Some(16640)),
            Some(json!({"total_tokens": 16640}))
        );
    }

    #[test]
    fn deferred_decode_handoff_omits_dp1_bootstrap_port_and_advertises_cancel_anytime() {
        for (policy, expected_port) in [
            (None, Some(8998)),
            (Some("early"), Some(8998)),
            (Some("prefill_start"), None),
            (Some("prefill_complete"), Some(8998)),
        ] {
            let info = discovery(|reported| {
                reported.deployment.disaggregation_decode_allocation_policy =
                    policy.map(str::to_string);
            });
            let config = build_engine_config(
                &info,
                DisaggregationMode::Prefill,
                Some("prefill.example".into()),
                Some(8998),
            )
            .unwrap();
            assert_eq!(
                config.llm.as_ref().unwrap().bootstrap_port,
                expected_port,
                "policy={policy:?}"
            );
            assert_eq!(
                config
                    .runtime_data
                    .get(super::DISAGG_PREFILL_CANCEL_ANYTIME_V1),
                Some(&json!(true)),
                "policy={policy:?}"
            );
        }

        let decode =
            build_engine_config(&discovery(|_| {}), DisaggregationMode::Decode, None, None)
                .unwrap();
        assert_eq!(
            decode
                .runtime_data
                .get(super::DISAGG_PREFILL_CANCEL_ANYTIME_V1),
            Some(&json!(true))
        );

        let agg = build_engine_config(
            &discovery(|_| {}),
            DisaggregationMode::Aggregated,
            None,
            None,
        )
        .unwrap();
        assert!(
            !agg.runtime_data
                .contains_key(super::DISAGG_PREFILL_CANCEL_ANYTIME_V1)
        );
    }

    struct DeferredPrefillServer {
        items:
            std::sync::Mutex<Option<tokio::sync::mpsc::UnboundedReceiver<pb::GenerateStreamItem>>>,
        started_tx: tokio::sync::mpsc::UnboundedSender<String>,
        aborts_tx: tokio::sync::mpsc::UnboundedSender<String>,
    }

    dynamo_sglang_mocker::impl_sglang_service! {
        impl DeferredPrefillServer {
            type GenerateStream = futures::stream::BoxStream<
                'static,
                Result<pb::GenerateStreamItem, tonic_v14::Status>,
            >;

            async fn generate(
                &self,
                request: tonic_v14::Request<pb::GenerateRequest>,
            ) -> Result<tonic_v14::Response<Self::GenerateStream>, tonic_v14::Status> {
                let rid = match request.into_inner().rid.and_then(|r| r.value) {
                    Some(pb::string_or_list::Value::One(rid)) => rid,
                    _ => String::new(),
                };
                let _ = self.started_tx.send(rid);
                let mut rx = self.items.lock().unwrap().take().expect("one stream");
                Ok(tonic_v14::Response::new(Box::pin(async_stream::stream! {
                    while let Some(item) = rx.recv().await {
                        yield Ok(item);
                    }
                })))
            }

            async fn health_check(
                &self,
                _: tonic_v14::Request<pb::HealthCheckRequest>,
            ) -> Result<tonic_v14::Response<pb::HealthCheckResponse>, tonic_v14::Status> {
                Ok(tonic_v14::Response::new(pb::HealthCheckResponse {
                    healthy: true,
                }))
            }

            async fn get_model_info(
                &self,
                _: tonic_v14::Request<pb::GetModelInfoRequest>,
            ) -> Result<tonic_v14::Response<pb::GetModelInfoResponse>, tonic_v14::Status> {
                Ok(tonic_v14::Response::new(pb::GetModelInfoResponse {
                    model_path: "model".into(),
                    tokenizer_path: "tokenizer".into(),
                    ..Default::default()
                }))
            }

            async fn get_server_info(
                &self,
                _: tonic_v14::Request<pb::GetServerInfoRequest>,
            ) -> Result<tonic_v14::Response<pb::GetServerInfoResponse>, tonic_v14::Status> {
                Ok(tonic_v14::Response::new(pb::GetServerInfoResponse {
                    incremental_streaming_output: true,
                    disaggregation_mode: "prefill".into(),
                    host: "10.0.0.1".into(),
                    deployment_info: Some(pb::DeploymentInfo {
                        nnodes: 1,
                        dp_size: 1,
                        dcp_size: 1,
                        disaggregation_bootstrap_port: Some(8998),
                        disaggregation_decode_allocation_policy: Some("prefill_start".into()),
                        ..Default::default()
                    }),
                    ..Default::default()
                }))
            }

            async fn list_models(
                &self,
                _: tonic_v14::Request<pb::ListModelsRequest>,
            ) -> Result<tonic_v14::Response<pb::ListModelsResponse>, tonic_v14::Status> {
                Ok(tonic_v14::Response::new(pb::ListModelsResponse::default()))
            }

            async fn abort(
                &self,
                request: tonic_v14::Request<pb::AbortRequest>,
            ) -> Result<tonic_v14::Response<pb::AbortResponse>, tonic_v14::Status> {
                let _ = self.aborts_tx.send(request.into_inner().rid);
                Ok(tonic_v14::Response::new(pb::AbortResponse { success: true }))
            }

            async fn detokenize(
                &self,
                _: tonic_v14::Request<pb::DetokenizeRequest>,
            ) -> Result<tonic_v14::Response<pb::DetokenizeResponse>, tonic_v14::Status> {
                Err(tonic_v14::Status::unimplemented("Detokenize"))
            }

            async fn get_hi_cache_storage(
                &self,
                _: tonic_v14::Request<pb::GetHiCacheStorageRequest>,
            ) -> Result<tonic_v14::Response<pb::HiCacheStatus>, tonic_v14::Status> {
                Err(tonic_v14::Status::unimplemented("GetHiCacheStorage"))
            }

            async fn attach_hi_cache_storage(
                &self,
                _: tonic_v14::Request<pb::AttachHiCacheStorageRequest>,
            ) -> Result<tonic_v14::Response<pb::HiCacheStorageResponse>, tonic_v14::Status> {
                Err(tonic_v14::Status::unimplemented("AttachHiCacheStorage"))
            }

            async fn detach_hi_cache_storage(
                &self,
                _: tonic_v14::Request<pb::DetachHiCacheStorageRequest>,
            ) -> Result<tonic_v14::Response<pb::HiCacheStorageResponse>, tonic_v14::Status> {
                Err(tonic_v14::Status::unimplemented("DetachHiCacheStorage"))
            }

            async fn clear_hi_cache_storage(
                &self,
                _: tonic_v14::Request<pb::ClearHiCacheStorageRequest>,
            ) -> Result<tonic_v14::Response<pb::HiCacheStorageResponse>, tonic_v14::Status> {
                Err(tonic_v14::Status::unimplemented("ClearHiCacheStorage"))
            }
        }
    }

    async fn start_deferred_prefill_engine() -> (
        SglangEngine,
        tokio::sync::mpsc::UnboundedSender<pb::GenerateStreamItem>,
        tokio::sync::mpsc::UnboundedReceiver<String>,
        tokio::sync::mpsc::UnboundedReceiver<String>,
        tokio::task::JoinHandle<()>,
    ) {
        use dynamo_backend_common::LLMEngine;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (items_tx, items_rx) = tokio::sync::mpsc::unbounded_channel();
        let (started_tx, started_rx) = tokio::sync::mpsc::unbounded_channel();
        let (aborts_tx, aborts_rx) = tokio::sync::mpsc::unbounded_channel();
        let incoming = async_stream::stream! {
            loop {
                yield listener.accept().await.map(|(socket, _)| socket);
            }
        };
        let server_task = tokio::spawn(async move {
            let _ = tonic_v14::transport::Server::builder()
                .add_service(pb::sglang_service_server::SglangServiceServer::new(
                    DeferredPrefillServer {
                        items: std::sync::Mutex::new(Some(items_rx)),
                        started_tx,
                        aborts_tx,
                    },
                ))
                .serve_with_incoming(incoming)
                .await;
        });

        let endpoint = GrpcEndpoint::parse(&format!("127.0.0.1:{}", addr.port()), "test").unwrap();
        let mut opts = SglangEngineOptions::new(endpoint);
        opts.bootstrap_host = Some("10.0.0.1".into());
        opts.transport.startup_deadline = Duration::from_secs(5);
        let (engine, _) = SglangEngine::connect(opts).await.unwrap();
        let engine_config = engine.start(1).await.unwrap();
        assert_eq!(engine_config.llm.unwrap().bootstrap_port, None);
        (engine, items_tx, started_rx, aborts_rx, server_task)
    }

    fn prefill_request() -> dynamo_backend_common::PreprocessedRequest {
        dynamo_backend_common::PreprocessedRequest::builder()
            .model("model".to_string())
            .token_ids(vec![1, 2, 3, 4])
            .stop_conditions(dynamo_frontend_protocols::worker::StopConditions {
                max_tokens: Some(1),
                ..Default::default()
            })
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap()
    }

    fn prefill_started_item() -> pb::GenerateStreamItem {
        pb::GenerateStreamItem {
            item: Some(pb::generate_stream_item::Item::PrefillStarted(
                pb::PrefillStarted {},
            )),
        }
    }

    fn terminal_frame() -> pb::GenerateStreamItem {
        pb::GenerateStreamItem {
            item: Some(pb::generate_stream_item::Item::Frame(
                pb::GenerateResponse {
                    output_ids: Some(pb::TokenIds { ids: vec![42] }),
                    meta_info: Some(pb::GenerateMetaInfo {
                        finish_reason: Some(pb::FinishReason {
                            kind: Some(pb::finish_reason::Kind::Length(pb::FinishLength {
                                length: Some(1),
                                ignored_stop: None,
                            })),
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            )),
        }
    }

    async fn await_rpc_started<F>(
        started_rx: &mut tokio::sync::mpsc::UnboundedReceiver<String>,
        mut next_fut: std::pin::Pin<&mut F>,
    ) -> String
    where
        F: Future<Output = Option<Result<dynamo_backend_common::LLMEngineOutput, DynamoError>>>,
    {
        tokio::time::timeout(Duration::from_secs(2), async {
            tokio::select! {
                rid = started_rx.recv() => rid.unwrap(),
                item = &mut next_fut => panic!("handoff must not be yielded before RPC starts: {item:?}"),
            }
        })
        .await
        .unwrap()
    }

    async fn recv_output<F>(fut: F) -> dynamo_backend_common::LLMEngineOutput
    where
        F: Future<Output = Option<Result<dynamo_backend_common::LLMEngineOutput, DynamoError>>>,
    {
        tokio::time::timeout(Duration::from_secs(2), fut)
            .await
            .unwrap()
            .unwrap()
            .unwrap()
    }

    #[tokio::test]
    async fn deferred_prefill_releases_handoff_once_on_prefill_started() {
        use dynamo_backend_common::{GenerateContext, LLMEngine};
        use futures::StreamExt;

        let (engine, items_tx, mut started_rx, _aborts_rx, server_task) =
            start_deferred_prefill_engine().await;
        let ctx = GenerateContext::new(dynamo_backend_common::testing::mock_context(), None);
        let mut stream = engine.generate(prefill_request(), ctx).await.unwrap();

        let next_fut = stream.next();
        tokio::pin!(next_fut);
        assert!(
            !await_rpc_started(&mut started_rx, next_fut.as_mut())
                .await
                .is_empty()
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(50), &mut next_fut)
                .await
                .is_err(),
            "handoff must not be yielded before PrefillStarted"
        );

        items_tx.send(prefill_started_item()).unwrap();
        let params = recv_output(&mut next_fut)
            .await
            .disaggregated_params
            .expect("PrefillStarted must release disaggregated_params");
        assert_eq!(params["bootstrap_host"], "10.0.0.1");
        assert_eq!(params["bootstrap_port"], 8998);
        assert!(params["bootstrap_room"].is_u64());

        // Duplicate PrefillStarted must be idempotent (no second handoff).
        items_tx.send(prefill_started_item()).unwrap();
        items_tx.send(terminal_frame()).unwrap();
        drop(items_tx);

        let terminal = recv_output(stream.next()).await;
        assert!(terminal.disaggregated_params.is_none());
        assert_eq!(
            terminal.finish_reason,
            Some(dynamo_frontend_protocols::worker::FinishReason::Length)
        );
        assert!(stream.next().await.is_none());
        server_task.abort();
    }

    #[tokio::test]
    async fn deferred_prefill_cancellation_before_prefill_started_aborts_without_handoff() {
        use dynamo_backend_common::{GenerateContext, LLMEngine};
        use futures::StreamExt;

        let (engine, _items_tx, mut started_rx, mut aborts_rx, server_task) =
            start_deferred_prefill_engine().await;
        let inner_ctx = dynamo_backend_common::testing::mock_context();
        let ctx = GenerateContext::new(inner_ctx.clone(), None);
        let mut stream = engine.generate(prefill_request(), ctx).await.unwrap();

        let next_fut = stream.next();
        tokio::pin!(next_fut);
        let rid = await_rpc_started(&mut started_rx, next_fut.as_mut()).await;

        inner_ctx.stop_generating();
        engine.abort(inner_ctx).await;

        let output = recv_output(&mut next_fut).await;
        assert!(output.disaggregated_params.is_none());
        assert_eq!(
            output.finish_reason,
            Some(dynamo_frontend_protocols::worker::FinishReason::Cancelled)
        );
        assert!(stream.next().await.is_none());

        let aborted_rid = tokio::time::timeout(Duration::from_secs(2), aborts_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(aborted_rid, rid);
        server_task.abort();
    }
}
