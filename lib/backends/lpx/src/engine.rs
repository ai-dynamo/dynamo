// SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo backend for the LPX engines' OpenEngine (`openengine.v1`) gRPC
//! servers.

use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig, startup_deadline};
use dynamo_backend_common::{
    AsyncEngineContext, DynamoError, EngineConfig, GenerateContext, LLMEngine, LLMEngineOutput,
    LLMEngineOutputExt, MetricsBindings, MetricsCtx, PreprocessedRequest, WorkerConfig, usage,
};
use futures::stream::BoxStream;
use tokio::sync::OnceCell;
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::client::{self, OpenEngineClient, engine_shutdown, invalid_argument};
use crate::convert::{
    DispatchFailure, ResponseState, build_generate_request, build_handoff_cleanup_request,
    dispatch_failure, stream_status, trace_headers,
};
use crate::load;
use crate::model::{DiscoveredEngine, engine_label, expected_role, role_name};

const ALREADY_STARTED: &str = "the LPX sidecar has already started";

type OutputStream = BoxStream<'static, Result<LLMEngineOutput, DynamoError>>;

/// Terminal output for a cancelled request, with the usage so far.
fn cancelled(state: &ResponseState) -> LLMEngineOutput {
    LLMEngineOutput::cancelled().with_usage(usage(state.prompt_tokens(), state.completion_tokens()))
}

fn single(item: Result<LLMEngineOutput, DynamoError>) -> OutputStream {
    Box::pin(futures::stream::once(async move { item }))
}

/// What [`LpxEngine::connect`] needs beyond what the engine reports about itself.
#[derive(Clone, Debug)]
pub struct LpxEngineOptions {
    /// The engine's OpenEngine gRPC server.
    pub endpoint: GrpcEndpoint,
    pub transport: GrpcTransportConfig,
    /// Hugging Face model ID or local path used for tokenization and the chat
    /// template. The engine's own model paths are inside its container, so the
    /// caller cannot use them. [`LpxEngine::connect`] registers it as the
    /// worker's `model_name`.
    pub model_path: String,
    /// The model name the engine must serve. The worker registers the name the
    /// engine reports, and [`LpxEngine::connect`] fails when it differs from
    /// this one.
    pub served_model_name: Option<String>,
    /// The caller's worker settings. `disaggregation_mode` must be aggregated
    /// or decode, and the engine must report the matching role.
    /// [`LpxEngine::connect`] replaces `model_name` with `model_path`, clears
    /// `served_model_name` (the engine's is registered), replaces a decode
    /// worker's `component` with the decode role's, and sets the KV-routing,
    /// indexer and metrics-label settings from what the engine reports. A
    /// parser the caller set is kept; one left unset is the engine's.
    /// Structural tags require a capable engine and a frontend-owned reasoning
    /// boundary. Route-to-encoder requests are unsupported.
    pub worker: WorkerConfig,
}

impl LpxEngineOptions {
    /// Options for the engine at `endpoint`, tokenizing with `model_path`, with
    /// default transport and worker settings.
    pub fn new(endpoint: GrpcEndpoint, model_path: impl Into<String>) -> Self {
        Self {
            endpoint,
            transport: GrpcTransportConfig::default(),
            model_path: model_path.into(),
            served_model_name: None,
            worker: WorkerConfig::default(),
        }
    }

    /// Rejects what this engine cannot serve before contacting it. The engine
    /// is not known yet; its role is checked once it answers.
    pub fn validate(&self) -> Result<(), DynamoError> {
        self.transport.validate()?;
        if self.model_path.trim().is_empty() {
            return Err(invalid_argument("model-path must not be empty"));
        }
        let worker = &self.worker;
        expected_role(worker.disaggregation_mode)?;
        if worker.route_to_encoder {
            return Err(invalid_argument(
                "route-to-encoder is not supported by the LPX sidecar",
            ));
        }
        use dynamo_model_card::local_model::runtime_config::StructuralTagReasoningBoundary;
        if worker.structural_tag.as_ref().is_some_and(|config| {
            config.reasoning_boundary == StructuralTagReasoningBoundary::Backend
        }) {
            return Err(invalid_argument(
                "LPX applies guides at the first token and cannot use reasoning_boundary=backend",
            ));
        }
        Ok(())
    }
}

pub struct LpxEngine {
    endpoint: GrpcEndpoint,
    transport: GrpcTransportConfig,
    discovered: DiscoveredEngine,
    /// Built during the bootstrap; `start` returns it unchanged.
    engine_config: EngineConfig,
    /// The configured connection pool, opened by `start` and named after the
    /// identified engine. The bootstrap uses only a one-connection probe.
    client: OnceCell<Arc<OpenEngineClient>>,
    /// Also stops the load poll.
    cancel: CancellationToken,
    /// Cancelled once the engine's load has stayed unavailable too long.
    load_lost: CancellationToken,
    /// The load poll `setup_metrics` starts; `cleanup` joins it.
    load_poll: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl LpxEngine {
    pub(crate) fn new(
        endpoint: GrpcEndpoint,
        transport: GrpcTransportConfig,
        discovered: DiscoveredEngine,
        engine_config: EngineConfig,
    ) -> Self {
        Self {
            endpoint,
            transport,
            discovered,
            engine_config,
            client: OnceCell::new(),
            cancel: CancellationToken::new(),
            load_lost: CancellationToken::new(),
            load_poll: Arc::default(),
        }
    }

    /// Waits for the engine to be ready, identifies it, and builds the
    /// engine and the worker configuration that serves it. Waits up to
    /// `transport.startup_deadline`.
    pub async fn connect(options: LpxEngineOptions) -> Result<(Self, WorkerConfig), DynamoError> {
        options.validate()?;
        discover(options).await
    }

    fn connected(&self) -> Result<&Arc<OpenEngineClient>, DynamoError> {
        self.client
            .get()
            .ok_or_else(|| engine_shutdown("the LPX sidecar is not started"))
    }
}

/// Waits for the engine to be ready, identifies it, checks any
/// `--served-model-name` against the name it reports, asks for its load, and
/// builds the registration.
///
/// It holds one probe connection through the wait and drops it here; `start`
/// opens the configured pool, named after the identified engine.
async fn discover(options: LpxEngineOptions) -> Result<(LpxEngine, WorkerConfig), DynamoError> {
    let endpoint = options.endpoint.clone();
    let transport = options.transport;
    let mode = options.worker.disaggregation_mode;
    // One budget for connecting and for waiting until the engine is ready.
    let deadline = startup_deadline(transport.startup_deadline)?;
    tracing::info!(%endpoint, startup_deadline = ?transport.startup_deadline,
        "Discovering the LPX OpenEngine server");
    let probe_transport = GrpcTransportConfig {
        connections: NonZeroUsize::MIN,
        ..transport
    };
    let probe = OpenEngineClient::connect(
        client::UNIDENTIFIED_PEER,
        &endpoint,
        probe_transport,
        deadline,
    )
    .await?;
    let model_info = probe
        .wait_for_model_info(deadline, transport.retry_interval, client::RPC_TIMEOUT)
        .await?;
    let server_info = probe.server_info(deadline).await?;
    let discovered = DiscoveredEngine::check(server_info, model_info, mode)?;
    discovered.check_served_name(options.served_model_name.as_deref())?;
    if options.worker.structural_tag.is_some() && !discovered.supports_structural_tag {
        return Err(invalid_argument(
            "--dyn-structural-tag requires engine support for GUIDED_DECODING_MODE_STRUCTURAL_TAG",
        ));
    }
    let load = probe
        .load(deadline.min(Instant::now() + load::GET_LOAD_TIMEOUT))
        .await?;
    drop(probe);

    let discovered = discovered.with_load(load)?;
    let engine_config = discovered.engine_config();
    let worker_config = discovered.worker_config(options);
    let engine = LpxEngine::new(endpoint, transport, discovered, engine_config);
    Ok((engine, worker_config))
}

#[async_trait]
impl LLMEngine for LpxEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        if self.client.initialized() {
            return Err(engine_shutdown(ALREADY_STARTED));
        }
        // The engine answered GetModelInfo during the bootstrap, so this is a
        // reconnect to a server that is already serving.
        let discovered = &self.discovered;
        let deadline = startup_deadline(self.transport.startup_deadline)?;
        let client = OpenEngineClient::connect(
            engine_label(&discovered.engine_name),
            &self.endpoint,
            self.transport,
            deadline,
        )
        .await?;
        let connections = client.connection_count();
        self.client
            .set(Arc::new(client))
            .map_err(|_| engine_shutdown(ALREADY_STARTED))?;
        tracing::info!(
            endpoint = %self.endpoint,
            engine = &*discovered.engine_name,
            engine_version = %discovered.engine_version.escape_debug(),
            instance_id = %discovered.instance_id.escape_debug(),
            role = role_name(discovered.role),
            served_model_name = %discovered.served_model_name.escape_debug(),
            context_length = discovered.context_length,
            kv_block_size = ?discovered.kv_block_size,
            total_kv_blocks = ?discovered.total_kv_blocks,
            max_running_requests = ?discovered.max_running_requests,
            reports_load = discovered.load.is_some(),
            supports_cache_salt = discovered.supports_cache_salt,
            supports_json_object = discovered.supports_json_object,
            supports_json_schema = discovered.supports_json_schema,
            supports_structural_tag = discovered.supports_structural_tag,
            connections,
            "LPX OpenEngine server identified"
        );
        Ok(self.engine_config.clone())
    }

    async fn generate(
        &self,
        mut request: PreprocessedRequest,
        ctx: GenerateContext,
    ) -> Result<OutputStream, DynamoError> {
        let client = self.connected()?;
        let request_id = ctx.id().to_string();
        // A request this sidecar rejects is a deterministic 4xx: deliver it as
        // the first stream item so the frontend does not migrate it.
        let prepared = build_generate_request(&request, &request_id, &self.discovered).and_then(
            |mut proto| {
                // A local size error occurs before the RPC and still needs a
                // handoff. Never resend a session after a transport failure.
                if request.prefill_result.is_some() {
                    client.check_handoff_size(&mut proto)?;
                }
                Ok(proto)
            },
        );
        let mut state = ResponseState::new(&request, &self.discovered);
        // The RPC owns the serialized guide. A stop can arrive while we free a
        // large JSON tree, so sample cancellation after that work.
        request.sampling_options.guided_decoding = None;
        // Release template metadata before checking for a stop. Keep nvext
        // for the second cache salt check on a staged handoff.
        if let Some(serde_json::Value::Object(extra)) = &mut request.extra_args {
            extra.remove("reasoning_parser_kwargs");
        }
        let (proto_request, rejection, is_cleanup) = match prepared {
            Ok(proto_request) => {
                if let Some(prefill) = &request.prefill_result
                    && ctx.is_stopped()
                {
                    (
                        build_handoff_cleanup_request(
                            &request,
                            prefill,
                            &request_id,
                            &self.discovered,
                        )?,
                        None,
                        true,
                    )
                } else {
                    (proto_request, None, false)
                }
            }
            Err(error) => {
                let Some(prefill) = &request.prefill_result else {
                    return Ok(single(Err(error)));
                };
                match build_handoff_cleanup_request(
                    &request,
                    prefill,
                    &request_id,
                    &self.discovered,
                ) {
                    Ok(cleanup) => (cleanup, Some(error), true),
                    Err(cleanup_error) => {
                        tracing::warn!(
                            %request_id,
                            error = %cleanup_error.to_string().escape_debug(),
                            "Cannot dispatch decode handoff cleanup; prefill blocks stay held until their lease expires"
                        );
                        return Ok(single(Err(error)));
                    }
                }
            }
        };
        // A decode leg must dispatch even after cancellation to try to release
        // staged prefill KV. Cancellation known before dispatch uses a one-token cleanup,
        // and every cleanup dispatch is abandoned after RPC_TIMEOUT.
        // Dropping a hybrid engine's stream only detaches delivery; a request
        // already dispatched runs until its own stopping conditions are met.
        let needs_handoff_dispatch = request.prefill_result.is_some();
        drop(request);
        let stopped_ctx = ctx.inner_arc();
        // Hoisted so the loop below does not rebuild the boxed future per token.
        let mut request_cancellation = Box::pin(async move { stopped_ctx.stopped().await });
        let shutdown = self.cancel.child_token();
        let mut shutdown_cancellation = Box::pin(async move { shutdown.cancelled().await });

        let dispatched = tokio::select! {
            biased;
            _ = &mut request_cancellation, if !needs_handoff_dispatch => None,
            // The process is going away; nothing would read the response.
            _ = &mut shutdown_cancellation => None,
            _ = tokio::time::sleep(client::RPC_TIMEOUT), if is_cleanup => {
                tracing::warn!(
                    %request_id,
                    engine = &*self.discovered.engine_name,
                    timeout = ?client::RPC_TIMEOUT,
                    "Decode handoff cleanup timed out; unclaimed prefill blocks remain until lease expiry"
                );
                None
            },
            result = client.generate(proto_request, trace_headers()) => Some(result),
        };
        // A failed cleanup can already have claimed the session. Never turn
        // cancellation or local rejection into a retryable dispatch error.
        if is_cleanup {
            if let Some(Err(status)) = &dispatched {
                tracing::warn!(
                    %request_id,
                    engine = &*self.discovered.engine_name,
                    error = %status.to_string().escape_debug(),
                    "Decode handoff cleanup Generate failed"
                );
            }
            drop(dispatched);
            return Ok(single(match rejection {
                Some(error) => Err(error),
                None => Ok(cancelled(&state)),
            }));
        }
        let mut stream = match dispatched {
            None => return Ok(single(Ok(cancelled(&state)))),
            Some(Ok(stream)) => stream,
            Some(Err(status)) => {
                return match dispatch_failure(status) {
                    DispatchFailure::Retryable(error) => Err(error),
                    DispatchFailure::Rejected(error) => Ok(single(Err(error))),
                };
            }
        };

        let max_message_size = self.transport.max_message_size_bytes.get();
        Ok(Box::pin(async_stream::stream! {
            loop {
                tokio::select! {
                    biased;
                    // Dropping the stream detaches the request in the hybrid
                    // engine and cancels it in the LPU-only engine. It is
                    // dropped before the terminal is yielded, so neither
                    // waits for the consumer to poll again.
                    _ = &mut request_cancellation => {
                        drop(stream);
                        yield Ok(cancelled(&state));
                        break;
                    }
                    _ = &mut shutdown_cancellation => {
                        drop(stream);
                        yield Ok(cancelled(&state));
                        break;
                    }
                    message = stream.message() => match message {
                        Ok(Some(response)) => match state.convert(response) {
                            Ok(Some(output)) => {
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
                            yield Err(state.stream_incomplete(
                                "Generate ended before a terminal response",
                            ));
                            break;
                        }
                        Err(status) => {
                            let status = dynamo_backend_common::transport::v14::response_status(status, max_message_size);
                            yield Err(stream_status(status));
                            break;
                        }
                    },
                }
            }
        }))
    }

    async fn abort(&self, ctx: Arc<dyn AsyncEngineContext>) {
        let Some(client) = self.client.get() else {
            return;
        };
        if let Err(error) = client.abort(ctx.id().to_string()).await {
            // Escaped: the message carries the engine's status text.
            tracing::warn!(
                request_id = ctx.id(),
                engine = &*self.discovered.engine_name,
                error = %error.to_string().escape_debug(),
                "Control.Abort failed"
            );
        }
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.cancel.cancel();
        // The poll stops at its next await, which watches the cancellation first.
        let poll = self.load_poll.lock().expect("load poll mutex").take();
        if let Some(poll) = poll {
            let _ = poll.await;
        }
        tracing::info!("LPX sidecar shutdown complete");
        Ok(())
    }

    /// Resolves once the engine's load has stayed unavailable for
    /// [`load::STALENESS_LIMIT`].
    async fn engine_lost(&self) -> DynamoError {
        self.load_lost.cancelled().await;
        engine_shutdown(format!(
            "Routing load remained unavailable for {} seconds; withdrawing worker",
            load::STALENESS_LIMIT.as_secs_f64()
        ))
    }

    /// Polls the load of an engine that reported load at startup, publishing
    /// the startup answer first if it is still fresh.
    async fn setup_metrics(&self, _ctx: MetricsCtx<'_>) -> Result<MetricsBindings, DynamoError> {
        let Some(startup) = self.discovered.load.clone() else {
            return Ok(MetricsBindings::default());
        };
        let client = Arc::clone(self.connected()?);
        let (shutdown, lost) = (self.cancel.clone(), self.load_lost.clone());
        let slot = Arc::clone(&self.load_poll);
        Ok(MetricsBindings {
            dp_ranks: vec![load::RANK],
            on_publisher_ready: Some(Box::new(move |publisher| {
                if let Ok(snapshot) = load::snapshot(client.peer(), startup) {
                    publisher.publish(load::RANK, snapshot);
                }
                let poll = tokio::spawn(load::poll(client, publisher, shutdown, lost));
                *slot.lock().expect("load poll mutex") = Some(poll);
                Ok(())
            })),
        })
    }
}
