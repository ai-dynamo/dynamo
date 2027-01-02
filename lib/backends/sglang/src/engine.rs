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
    TOKEN_BUDGET_RUNTIME_KEY, TOOL_CALL_STRUCTURAL_TAG_REASONING_GATE_RUNTIME_KEY, TokenBudget,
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
                let Some(handoff) = prefill_handoff.take() else {
                    yield Err(client::protocol_error(
                        "SGLang gRPC prefill request is missing disaggregated params",
                    ));
                    return;
                };
                // Publish the handoff only after the gRPC transport opens the
                // response stream so decode can rendezvous while prefill runs.
                yield Ok(LLMEngineOutput {
                    disaggregated_params: Some(Box::new(handoff)),
                    ..Default::default()
                });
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
                            Some(pb::generate_stream_item::Item::Frame(frame)) => {
                                match converter.frame(frame) {
                                    Ok(FrameOutput::Skip) => {}
                                    Ok(FrameOutput::Delta(output)) => yield Ok(output),
                                    Ok(FrameOutput::Terminal(output)) => {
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
            // With several DP ranks, register no port: the frontend then takes
            // the bootstrap address from the prefill's first response.
            bootstrap_port: (mode.is_prefill() && node.global_dp_size <= 1)
                .then_some(bootstrap_port)
                .flatten(),
        }),
    })
}

#[cfg(test)]
mod tests;
