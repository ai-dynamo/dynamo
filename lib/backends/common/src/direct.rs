// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host engines this process does not run, for a frontend that dials them directly.
//!
//! In sidecar mode a worker process beside the engine runs an [`LLMEngine`](crate::LLMEngine): it
//! registers the engine with discovery and serves the request plane through
//! [`EngineAdapter`]. In direct mode the frontend runs that same engine
//! implementation and adapter itself. It registers each engine in its own
//! discovery under the engine's own instance id as a `TransportType::Direct`
//! worker, so model watching, routing and prefill activation run unchanged.
//! [`DirectDispatch`] is registered as the runtime's direct dispatch, so routers
//! hand each request for those workers to it, and it calls the engine's
//! adapter in-process.
//!
//! The host drives any [`EngineKind`] it can dispatch to: an [`LLMEngine`](crate::LLMEngine)
//! through the token pipeline, and an experimental
//! [`FrameEngine`](crate::experimental::frames::FrameEngine) through
//! one bidirectional stream of opaque frames per session. A [`RawEngine`](crate::RawEngine)
//! is served for the video API only: its requests reach the engine as JSON through the
//! same [`RawEngineAdapter`] a sidecar's worker serves it with. The other media APIs have
//! no direct dispatch yet, so an engine that declares one is rejected.
//!
//! An engine that stops serving ([`EngineKind`]'s `engine_lost`) leaves
//! discovery and is probed again until it serves, then registered again. An
//! engine whose configuration this frontend rejects is logged as an error and
//! not probed again.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use dynamo_frontend_protocols::openai::videos::{NvCreateVideoRequest, NvVideosResponse};
use dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput;
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
use dynamo_model_card::local_model::model_card_instance;
use dynamo_model_card::local_model::runtime_config::{
    DIRECT_KV_EVENTS_ENDPOINTS_RUNTIME_KEY, DIRECT_KV_EVENTS_IDEMPOTENT_STORES_RUNTIME_KEY,
};
use dynamo_model_card::model_type::{ModelInput, ModelType};
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_runtime::DistributedRuntime;
use dynamo_runtime::component::{Instance, TransportType};
use dynamo_runtime::discovery::DiscoveryInstance;
use dynamo_runtime::pipeline::network::StreamPrologueError;
use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;
use dynamo_runtime::pipeline::{
    AddressedRequest, AsyncEngine, AsyncEngineContextProvider, Context, Error, ManyIn, ManyOut,
    ResponseStream, SingleIn, StreamingDispatch,
};
use dynamo_runtime::protocols::annotated::Annotated;
use futures::future::BoxFuture;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use tracing::Instrument;

use crate::adapter::{EngineAdapter, RawEngineAdapter};
use crate::disagg::DisaggregationMode;
use crate::engine::{EngineConfig, KvEventSource};
use crate::error::{BackendError, DynamoError, ErrorType};
use crate::experimental::frames::{Frame, FrameEngine, FrameResponse};
use crate::plugins::EngineBuild;
use crate::worker::{
    EngineKind, WorkerConfig, build_local_model, resolve_model_type, resolve_worker_type_and_needs,
    validate_llm_model_input,
};

/// Delay after the first failed probe, and before the first probe of an engine
/// that stopped serving. It doubles after each failed probe and each time the
/// engine is lost, until the engine has served for `REPROBE_MAX_DELAY`.
const REPROBE_INITIAL_DELAY: Duration = Duration::from_secs(1);
/// Upper bound on the delay between probes of an engine that is not serving,
/// and how long an engine must serve before that delay starts over.
const REPROBE_MAX_DELAY: Duration = Duration::from_secs(30);

/// One engine the frontend dials, as the operator listed it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirectEngineSpec {
    /// Address of the engine's native API, which also identifies the engine.
    pub url: String,
}

/// Builds the engine implementation that talks to one listed engine, and the
/// worker configuration a sidecar for that engine would run with; the same
/// constructor that sidecar runs, which usually asks the engine what it is
/// (its role, model and parsers).
///
/// The host calls it on every probe and retries every error it returns, with
/// backoff: from an engine that is down, and from one that reports something
/// its sidecar would not run with. The host does not check a spec's address
/// either: a caller that wants a malformed one to fail startup checks it
/// first, as the Python entry point does.
///
/// The host never cancels or times out the build or the engine's `start`, as
/// `Worker` does not: the engine must bound them itself (the sidecar
/// transports return `startup_timeout` errors). One that never returns leaves
/// its engine unregistered and never probed again.
///
/// The host serves exactly one engine per spec. A build of several engines, of
/// none, or of a node that serves no engine is a configuration error: it is
/// logged and the spec is not probed again.
pub type DirectEngineFactory = Arc<
    dyn Fn(&DirectEngineSpec) -> BoxFuture<'static, Result<EngineBuild, DynamoError>> + Send + Sync,
>;

/// Frontend settings an engine factory applies to every engine it builds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DirectEngineOptions {
    /// The namespace the engines register in. The frontend's model filter
    /// must admit it.
    pub namespace: String,
    /// The frontend's `--model-path`: the model's files on the frontend host,
    /// for an engine that reports a path that does not exist there.
    pub model_path: Option<String>,
}

impl DirectEngineOptions {
    /// Set these on the configuration the backend's constructor returned. The
    /// namespace replaces the constructor's default, so the frontend's model
    /// filter admits the engine.
    ///
    /// The model path acts as `--model-path` does for discovered workers: the
    /// path the engine reports is preferred, and the frontend's is used when
    /// that one does not exist on this host.
    pub fn apply(&self, config: &mut WorkerConfig) {
        config.namespace = self.namespace.clone();
        if let Some(model_path) = &self.model_path
            && !std::path::Path::new(&config.model_name).exists()
        {
            config.model_name = model_path.clone();
        }
    }
}

/// The routers' final hop in direct mode: the adapter of the engine each
/// request was routed to.
#[derive(Default)]
pub struct DirectDispatch {
    adapters: parking_lot::RwLock<HashMap<u64, Arc<EngineAdapter>>>,
    /// Raw media engines, which take the video API's requests as JSON.
    raws: parking_lot::RwLock<HashMap<u64, Arc<RawEngineAdapter>>>,
    /// Frame engines, which serve their sessions without an adapter.
    frames: parking_lot::RwLock<HashMap<u64, Arc<dyn FrameEngine>>>,
    /// One supervisor per engine. Nothing waits for them on shutdown: an
    /// engine's cleanup releases only this process's client, not the engine,
    /// which runs elsewhere.
    supervisors: TaskTracker,
}

impl DirectDispatch {
    /// Resolves once runtime shutdown has drained, withdrawn and released
    /// every engine.
    #[cfg(any(test, feature = "testing"))]
    pub async fn stopped(&self) {
        self.supervisors.wait().await;
    }
}

#[async_trait]
impl StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>> for DirectDispatch {
    async fn generate(
        &self,
        request: SingleIn<AddressedRequest<PreprocessedRequest>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let (addressed, context) = request.transfer(());
        let establish_timeout = addressed.establish_timeout();
        let (request, _, instance) = addressed.into_parts();
        let instance_id = instance
            .ok_or_else(|| {
                error(
                    ErrorType::CannotConnect,
                    "direct dispatch needs the routed instance",
                )
            })?
            .id();
        let adapter = self
            .adapters
            .read()
            .get(&instance_id)
            .cloned()
            .ok_or_else(|| {
                error(
                    ErrorType::CannotConnect,
                    format!("engine {instance_id} is not serving"),
                )
            })?;
        // As on the request plane: the engine has this long to open its
        // response stream, and a failure before the stream reports the engine
        // down, so a retry does not pick it again.
        let engine_context = context.context();
        let setup = adapter.generate(Context::rejoin(request, context));
        let stream = match establish_timeout {
            Some(timeout) => tokio::time::timeout(timeout, setup).await.map_err(|_| {
                tracing::warn!(
                    request_id = engine_context.id(),
                    instance_id,
                    timeout_secs = timeout.as_secs_f64(),
                    "engine did not establish its response stream before the timeout"
                );
                error(
                    ErrorType::ResponseTimeout,
                    format!(
                        "engine {instance_id} did not establish its response stream within {timeout:?}"
                    ),
                )
            })?,
            None => setup.await,
        };
        match stream {
            Ok(stream) => Ok(stream),
            // The client went away, not the engine: end the stream, as the
            // request plane does, instead of reporting the engine down.
            Err(_) if engine_context.is_stopped() || engine_context.is_killed() => Ok(
                ResponseStream::new(Box::pin(futures::stream::empty()), engine_context),
            ),
            Err(setup_error) => {
                let engine_error: &(dyn std::error::Error + 'static) = setup_error.as_ref();
                Err(pre_stream_failure_error(StreamPrologueError::new(
                    setup_error.to_string(),
                    DynamoError::from(engine_error),
                ))
                .into())
            }
        }
    }

    async fn generate_bidirectional(
        &self,
        _instance: Instance,
        _address: String,
        _input: ManyIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        Err(error(
            ErrorType::Backend(BackendError::InvalidArgument),
            "engines dialed directly take unary requests only",
        )
        .into())
    }
}

#[async_trait]
impl StreamingDispatch<NvCreateVideoRequest, Annotated<NvVideosResponse>> for DirectDispatch {
    async fn generate(
        &self,
        request: SingleIn<AddressedRequest<NvCreateVideoRequest>>,
    ) -> Result<ManyOut<Annotated<NvVideosResponse>>, Error> {
        let (addressed, context) = request.transfer(());
        let establish_timeout = addressed.establish_timeout();
        let (request, _, instance) = addressed.into_parts();
        let instance_id = instance
            .ok_or_else(|| {
                error(
                    ErrorType::CannotConnect,
                    "direct dispatch needs the routed instance",
                )
            })?
            .id();
        let adapter = self.raws.read().get(&instance_id).cloned().ok_or_else(|| {
            error(
                ErrorType::CannotConnect,
                format!("engine {instance_id} is not serving"),
            )
        })?;
        // The request plane would serialize the request to send it; the
        // engine reads it as JSON either way.
        let request = serde_json::to_value(request).map_err(|encode_error| {
            error(
                ErrorType::Backend(BackendError::InvalidArgument),
                format!("video request: {encode_error}"),
            )
        })?;
        // As for an `LLMEngine` above: a bounded setup, a client that went
        // away ends the stream, and any other setup failure reports the
        // engine down.
        let engine_context = context.context();
        let setup = adapter.generate(Context::rejoin(request, context));
        let stream = match establish_timeout {
            Some(timeout) => tokio::time::timeout(timeout, setup).await.map_err(|_| {
                tracing::warn!(
                    request_id = engine_context.id(),
                    instance_id,
                    timeout_secs = timeout.as_secs_f64(),
                    "engine did not establish its response stream before the timeout"
                );
                error(
                    ErrorType::ResponseTimeout,
                    format!(
                        "engine {instance_id} did not establish its response stream within {timeout:?}"
                    ),
                )
            })?,
            None => setup.await,
        };
        let stream = match stream {
            Ok(stream) => stream,
            Err(_) if engine_context.is_stopped() || engine_context.is_killed() => {
                return Ok(ResponseStream::new(
                    Box::pin(futures::stream::empty()),
                    engine_context,
                ));
            }
            Err(setup_error) => {
                let engine_error: &(dyn std::error::Error + 'static) = setup_error.as_ref();
                return Err(pre_stream_failure_error(StreamPrologueError::new(
                    setup_error.to_string(),
                    DynamoError::from(engine_error),
                ))
                .into());
            }
        };
        // The engine's objects become the frontend's response type, as the
        // request plane decodes them; one that does not fit is an error item.
        let responses = futures::StreamExt::map(stream, |item: Annotated<serde_json::Value>| {
            item.map_data(|value| {
                serde_json::from_value::<NvVideosResponse>(value)
                    .map_err(|decode_error| format!("video response: {decode_error}"))
            })
        });
        Ok(ResponseStream::new(Box::pin(responses), engine_context))
    }

    async fn generate_bidirectional(
        &self,
        _instance: Instance,
        _address: String,
        _input: ManyIn<NvCreateVideoRequest>,
    ) -> Result<ManyOut<Annotated<NvVideosResponse>>, Error> {
        Err(error(
            ErrorType::Backend(BackendError::InvalidArgument),
            "engines dialed directly take unary requests only",
        )
        .into())
    }
}

#[async_trait]
impl StreamingDispatch<Frame, FrameResponse> for DirectDispatch {
    async fn generate(
        &self,
        _request: SingleIn<AddressedRequest<Frame>>,
    ) -> Result<ManyOut<FrameResponse>, Error> {
        Err(error(
            ErrorType::Backend(BackendError::InvalidArgument),
            "frame engines require streaming dispatch",
        )
        .into())
    }

    async fn generate_bidirectional(
        &self,
        instance: Instance,
        _address: String,
        input: ManyIn<Frame>,
    ) -> Result<ManyOut<FrameResponse>, Error> {
        let instance_id = instance.id();
        let engine = self
            .frames
            .read()
            .get(&instance_id)
            .cloned()
            .ok_or_else(|| {
                error(
                    ErrorType::CannotConnect,
                    format!("engine {instance_id} is not serving"),
                )
            })?;
        // As for an `LLMEngine` above, a session that fails to open because
        // the client went away ends without an error. Any other failure
        // reaches the router as the fault it acts on.
        let session = input.context();
        match engine.generate(input).await {
            Ok(stream) => Ok(stream),
            Err(_) if session.is_stopped() || session.is_killed() => Ok(ResponseStream::new(
                Box::pin(futures::stream::empty()),
                session,
            )),
            Err(setup_error) => Err(frame_open_error(setup_error).into()),
        }
    }
}

/// Host every listed engine, each on its own as a sidecar would: probe it until
/// it serves, register it, and keep it registered while it serves. Returns once
/// every engine's supervisor runs, without waiting for any engine to serve; an
/// engine that is down is probed with backoff until it serves, and the others
/// serve meanwhile. Fails on shared discovery, an empty list, an engine listed
/// twice, or a runtime that already has a direct dispatch, which a second call
/// on one runtime finds. An engine the factory builds but whose configuration
/// this frontend rejects (an `InvalidArgument` error, such as KV events it
/// cannot subscribe to) is logged as an error and not probed again.
///
/// Each engine's worker configuration, and with it its role, comes from the
/// factory on every probe.
///
/// `drt` must use process-local discovery: the engines are listed by the
/// operator, not discovered, and their records name addresses only this
/// frontend can dial.
///
/// On runtime shutdown the engines keep serving for the HTTP service's drain
/// (`DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS`), so the requests it has admitted
/// finish, and are released after it.
pub async fn serve_direct_engines(
    drt: &DistributedRuntime,
    specs: Vec<DirectEngineSpec>,
    factory: DirectEngineFactory,
) -> Result<Arc<DirectDispatch>, DynamoError> {
    let shutdown_drain = dynamo_runtime::config::http_graceful_shutdown_timeout();
    serve_engines(drt, specs, factory, shutdown_drain).await
}

/// [`serve_direct_engines`] with an explicit shutdown drain window, for cross-crate tests.
#[cfg(any(test, feature = "testing"))]
pub async fn serve_direct_engines_with_shutdown_drain(
    drt: &DistributedRuntime,
    specs: Vec<DirectEngineSpec>,
    factory: DirectEngineFactory,
    shutdown_drain: Duration,
) -> Result<Arc<DirectDispatch>, DynamoError> {
    serve_engines(drt, specs, factory, shutdown_drain).await
}

/// [`serve_direct_engines`] with the shutdown drain window given.
async fn serve_engines(
    drt: &DistributedRuntime,
    specs: Vec<DirectEngineSpec>,
    factory: DirectEngineFactory,
    shutdown_drain: Duration,
) -> Result<Arc<DirectDispatch>, DynamoError> {
    if !drt.discovery_is_process_local() {
        return Err(error(
            ErrorType::Backend(BackendError::InvalidArgument),
            "direct mode needs process-local discovery (--discovery-backend mem); \
             engines are listed, not discovered",
        ));
    }
    if specs.is_empty() {
        return Err(error(
            ErrorType::Backend(BackendError::InvalidArgument),
            "direct mode needs at least one engine",
        ));
    }
    let mut urls = HashSet::new();
    for spec in &specs {
        if !urls.insert(normalized_url(&spec.url)) {
            return Err(error(
                ErrorType::Backend(BackendError::InvalidArgument),
                format!("engine {} is listed twice", spec.url),
            ));
        }
    }

    // Before any engine is published: routers check for this dispatch once,
    // when the first model card builds them.
    let dispatch = Arc::new(DirectDispatch::default());
    drt.register_direct_dispatch::<PreprocessedRequest, Annotated<LLMEngineOutput>>(
        dispatch.clone(),
    )
    .and_then(|()| drt.register_direct_dispatch::<Frame, FrameResponse>(dispatch.clone()))
    .and_then(|()| {
        drt.register_direct_dispatch::<NvCreateVideoRequest, Annotated<NvVideosResponse>>(
            dispatch.clone(),
        )
    })
    .map_err(|register_error| {
        error(
            ErrorType::Backend(BackendError::InvalidArgument),
            format!("register the direct dispatch: {register_error}"),
        )
    })?;
    let shutdown = drt.primary_token();
    for spec in specs {
        let host = DirectEngineHost {
            drt: drt.clone(),
            instance_id: instance_id_for_url(&spec.url),
            spec,
            factory: factory.clone(),
            dispatch: dispatch.clone(),
            shutdown_drain,
        };
        dispatch
            .supervisors
            .spawn(host.supervise(shutdown.clone()).in_current_span());
    }
    dispatch.supervisors.close();
    Ok(dispatch)
}

/// Stable instance id for an engine, shared by every frontend that lists it.
pub fn instance_id_for_url(url: &str) -> u64 {
    dynamo_runtime::discovery::hash_pod_name(&normalized_url(url))
}

fn normalized_url(url: &str) -> String {
    url.trim().trim_end_matches('/').to_string()
}

/// One listed engine and everything needed to (re)register it.
struct DirectEngineHost {
    drt: DistributedRuntime,
    spec: DirectEngineSpec,
    instance_id: u64,
    factory: DirectEngineFactory,
    dispatch: Arc<DirectDispatch>,
    /// How long the engine keeps serving once runtime shutdown starts.
    shutdown_drain: Duration,
}

/// An engine that serves and the discovery records that publish it.
struct HostedEngine {
    engine: EngineKind,
    registered: Vec<DiscoveryInstance>,
    /// Cancelled as `engine.cleanup()` starts, so the adapter reports requests
    /// the engine ends during cleanup as `EngineShutdown`, which the frontend
    /// migrates; see `EngineAdapter::with_engine_cleanup`. Nothing observes it
    /// for a frame engine: its `cleanup` ends its sessions, which do not
    /// migrate.
    engine_cleanup: CancellationToken,
}

impl DirectEngineHost {
    /// Start the engine, make it dispatchable, then publish it. Nothing cancels
    /// `engine.start()`: the engine contracts make `cleanup` safe only once
    /// `start` has returned, and `Worker` never cancels it either.
    async fn start(
        &self,
        engine: EngineKind,
        config: &WorkerConfig,
    ) -> Result<HostedEngine, ProbeError> {
        validate_direct_engine(&engine, config).map_err(ProbeError::NotRegistered)?;
        let records = match engine.start(self.instance_id).await {
            Ok(engine_config) => self
                .discovery_records(&engine, config, &engine_config)
                .await
                .map_err(ProbeError::NotRegistered),
            Err(start_error) => Err(ProbeError::NotServing(start_error)),
        };
        let (endpoint, model) = match records {
            Ok(records) => records,
            Err(probe_error) => {
                self.cleanup(&engine).await;
                return Err(probe_error);
            }
        };

        let engine_cleanup = CancellationToken::new();
        match &engine {
            EngineKind::Llm(llm) => {
                let adapter = Arc::new(
                    EngineAdapter::new(llm.clone(), config.disaggregation_mode)
                        .with_engine_cleanup(engine_cleanup.clone()),
                );
                self.dispatch
                    .adapters
                    .write()
                    .insert(self.instance_id, adapter);
            }
            EngineKind::Frames(engine) => {
                self.dispatch
                    .frames
                    .write()
                    .insert(self.instance_id, engine.clone());
            }
            EngineKind::Raw(raw) => {
                self.dispatch.raws.write().insert(
                    self.instance_id,
                    Arc::new(RawEngineAdapter::new(raw.clone())),
                );
            }
        }
        let mut hosted = HostedEngine {
            engine,
            registered: Vec::with_capacity(2),
            engine_cleanup,
        };
        // The endpoint first, so routers built when the model card appears
        // already see the instance.
        for record in [endpoint, model] {
            match self.drt.discovery().register_instance(record).await {
                Ok(registered) => hosted.registered.push(registered),
                Err(register_error) => {
                    self.stop(hosted).await;
                    return Err(ProbeError::NotRegistered(error(
                        ErrorType::Backend(BackendError::Unknown),
                        format!("register engine {}: {register_error}", self.spec.url),
                    )));
                }
            }
        }
        tracing::info!(
            url = %self.spec.url,
            instance_id = self.instance_id,
            mode = ?config.disaggregation_mode,
            "serving engine directly"
        );
        Ok(hosted)
    }

    /// Withdraw the engine from discovery and dispatch, then release it.
    async fn stop(&self, hosted: HostedEngine) {
        for record in hosted.registered.into_iter().rev() {
            if let Err(unregister_error) = self.drt.discovery().unregister(record).await {
                tracing::warn!(url = %self.spec.url, %unregister_error, "engine unregistration failed");
            }
        }
        // Only the map `start` put this engine in: every LLM request reads
        // `adapters`, every video request `raws`, and every session open
        // reads `frames`.
        match &hosted.engine {
            EngineKind::Llm(_) => {
                self.dispatch.adapters.write().remove(&self.instance_id);
            }
            EngineKind::Raw(_) => {
                self.dispatch.raws.write().remove(&self.instance_id);
            }
            EngineKind::Frames(_) => {
                self.dispatch.frames.write().remove(&self.instance_id);
            }
        }
        hosted.engine_cleanup.cancel();
        self.cleanup(&hosted.engine).await;
    }

    async fn cleanup(&self, engine: &EngineKind) {
        if let Err(cleanup_error) = engine.cleanup().await {
            tracing::warn!(url = %self.spec.url, %cleanup_error, "engine cleanup failed");
        }
    }

    /// Probe the engine until it serves, keep it published while it serves, and
    /// when it stops, withdraw it and probe again. Probes back off from
    /// `REPROBE_INITIAL_DELAY` to `REPROBE_MAX_DELAY`, and so do the returns of
    /// an engine that is lost again soon after it registers. A probe's start runs
    /// to completion even on shutdown. Stops probing, with an error, when this
    /// frontend rejects the configuration of an engine it has built.
    async fn supervise(self, shutdown: CancellationToken) {
        let mut delay = REPROBE_INITIAL_DELAY;
        loop {
            let hosted = loop {
                let probe = match (self.factory)(&self.spec).await {
                    Ok(build) => match single_engine(build) {
                        Ok((engine, config)) => self.start(engine, &config).await,
                        Err(rejected) => Err(ProbeError::NotRegistered(rejected)),
                    },
                    Err(build_error) => Err(ProbeError::NotServing(build_error)),
                };
                match probe {
                    Ok(hosted) => break hosted,
                    Err(ProbeError::NotServing(probe_error)) => {
                        tracing::warn!(
                            url = %self.spec.url,
                            %probe_error,
                            retry_in = ?delay,
                            "engine is not serving yet"
                        );
                    }
                    Err(ProbeError::NotRegistered(rejected))
                        if is_configuration_error(&rejected) =>
                    {
                        tracing::error!(
                            url = %self.spec.url,
                            %rejected,
                            "engine configuration is rejected; no longer probing it"
                        );
                        return;
                    }
                    Err(ProbeError::NotRegistered(register_error)) => {
                        tracing::warn!(
                            url = %self.spec.url,
                            %register_error,
                            retry_in = ?delay,
                            "engine serves but could not be registered"
                        );
                    }
                }
                tokio::select! {
                    _ = shutdown.cancelled() => return,
                    _ = tokio::time::sleep(delay) => {}
                }
                delay = (delay * 2).min(REPROBE_MAX_DELAY);
            };

            let serving_since = tokio::time::Instant::now();
            let serving = hosted.engine.clone();
            // One `engine_lost` future per hosted engine, as the trait describes.
            let mut engine_lost = std::pin::pin!(serving.engine_lost());
            let lost = tokio::select! {
                _ = shutdown.cancelled() => None,
                lost = &mut engine_lost => Some(lost),
            };
            let Some(lost) = lost else {
                // The same token starts the HTTP service's drain. The requests
                // it has admitted, in flight here or still to be routed, need
                // the engine until that drain ends; cleanup would fail them
                // with no engine left to migrate to.
                tokio::select! {
                    _ = tokio::time::sleep(self.shutdown_drain) => {}
                    _ = &mut engine_lost => {}
                }
                self.stop(hosted).await;
                return;
            };
            tracing::warn!(
                url = %self.spec.url,
                reason = %lost,
                "engine stopped serving; removed it from routing"
            );
            self.stop(hosted).await;
            // An engine that registers and is lost straight away would otherwise
            // take traffic and be withdrawn once a second, indefinitely.
            if serving_since.elapsed() >= REPROBE_MAX_DELAY {
                delay = REPROBE_INITIAL_DELAY;
            }
            tokio::select! {
                _ = shutdown.cancelled() => return,
                _ = tokio::time::sleep(delay) => {}
            }
            delay = (delay * 2).min(REPROBE_MAX_DELAY);
        }
    }

    /// The endpoint instance and model card a sidecar for this engine would
    /// publish, under the engine's own instance id.
    async fn discovery_records(
        &self,
        engine: &EngineKind,
        config: &WorkerConfig,
        engine_config: &EngineConfig,
    ) -> Result<(DiscoveryInstance, DiscoveryInstance), DynamoError> {
        let mut config = config.clone();
        if config.model_name.is_empty() {
            config.model_name = engine_config.model.clone();
        }
        let card = match engine {
            EngineKind::Frames(_) => {
                // Frame engines own preprocessing and need no local model files.
                let local_model = build_local_model(&config, engine_config, true, None).await?;
                let mut card = local_model.into_card();
                card.model_type = ModelType::Actions;
                card.model_input = ModelInput::Text;
                card.worker_type = Some(WorkerType::Aggregated);
                card
            }
            EngineKind::Llm(_) | EngineKind::Raw(_) => {
                let model_type = resolve_model_type(&config)?;
                let (worker_type, needs) = resolve_worker_type_and_needs(&config);

                let mut engine_config = engine_config.clone();
                // As `Worker::setup_publishing`: with KV routing off, the engine is
                // not asked for its KV event sources, so one this frontend could not
                // subscribe to does not keep the engine from serving.
                if config.enable_kv_routing {
                    record_kv_event_sources(
                        &mut engine_config.runtime_data,
                        engine.kv_event_sources().await?,
                        &self.spec.url,
                    )?;
                }
                // As `Worker` registers it: a raw media engine loads its model
                // itself, so its card carries the name only.
                let local_model = build_local_model(
                    &config,
                    &engine_config,
                    engine.is_raw(),
                    engine.tensor_model_config(),
                )
                .await?;
                let mut card = local_model.into_card();
                card.model_type = model_type;
                card.model_input = config.model_input;
                card.worker_type = Some(worker_type);
                card.needs = needs;
                card
            }
        };

        let component = config
            .disaggregation_mode
            .registration_component(&config.component)
            .to_string();
        let endpoint = DiscoveryInstance::Endpoint(Instance {
            namespace: config.namespace.clone(),
            component: component.clone(),
            endpoint: config.endpoint.clone(),
            instance_id: self.instance_id,
            transport: TransportType::Direct(self.spec.url.clone()),
            device_type: None,
            request_plane_codec: None,
        });
        let model = model_card_instance(
            config.namespace,
            component,
            config.endpoint,
            &card,
            self.instance_id,
        )
        .map_err(|card_error| {
            error(
                ErrorType::Backend(BackendError::Unknown),
                format!("model card: {card_error}"),
            )
        })?;
        Ok((endpoint, model))
    }
}

/// Why a probe did not leave its engine serving. An engine that was started
/// is released either way.
enum ProbeError {
    /// The engine could not be built, or `engine.start()` failed: it does not
    /// serve yet.
    NotServing(DynamoError),
    /// The engine was built, but this frontend could not register it.
    NotRegistered(DynamoError),
}

/// Check an engine this frontend built before starting it. As the sidecar
/// `Worker` checks, an `LLMEngine` needs token input, since only the token
/// pipeline's requests have a direct dispatch to reach it. A raw media engine
/// takes text and serves the video API only, aggregated, since only video
/// requests have a direct dispatch to reach it. A frame engine serves its
/// sessions as one aggregated worker.
fn validate_direct_engine(engine: &EngineKind, config: &WorkerConfig) -> Result<(), DynamoError> {
    match engine {
        EngineKind::Llm(_) => validate_llm_model_input(config.model_input),
        EngineKind::Frames(_) if config.disaggregation_mode != DisaggregationMode::Aggregated => {
            Err(error(
                ErrorType::Backend(BackendError::InvalidArgument),
                format!(
                    "a frame engine serves aggregated only; got {:?}",
                    config.disaggregation_mode
                ),
            ))
        }
        EngineKind::Frames(_) => Ok(()),
        EngineKind::Raw(_) => {
            let rejected = |message: String| {
                Err(error(
                    ErrorType::Backend(BackendError::InvalidArgument),
                    message,
                ))
            };
            if config.disaggregation_mode != DisaggregationMode::Aggregated {
                return rejected(format!(
                    "a RawEngine serves aggregated only; got {:?}",
                    config.disaggregation_mode
                ));
            }
            if config.model_input == ModelInput::Tokens {
                return rejected("a RawEngine takes text or tensors, not tokens".to_string());
            }
            let model_type = resolve_model_type(config)?;
            if model_type != ModelType::Videos {
                return rejected(format!(
                    "a RawEngine is served in direct mode for videos only; it declares {:?}",
                    model_type.as_vec()
                ));
            }
            Ok(())
        }
    }
}

/// The one engine a spec's build serves. The direct host registers one engine
/// per spec, so a build of several engines, of none, or of a node that serves
/// no engine is a configuration error.
fn single_engine(build: EngineBuild) -> Result<(EngineKind, WorkerConfig), DynamoError> {
    let rejected =
        |message: String| error(ErrorType::Backend(BackendError::InvalidArgument), message);
    match build {
        EngineBuild::Engines(mut engines) if engines.len() == 1 => Ok(engines.remove(0)),
        EngineBuild::Engines(engines) => Err(rejected(format!(
            "direct mode serves one engine per --engine-url; this one built {}",
            engines.len()
        ))),
        EngineBuild::Node(_) => Err(rejected(
            "this --engine-url is a node that serves no engine, such as a follower of a \
             multi-node engine; list only the engine's leader"
                .to_string(),
        )),
    }
}

/// Whether this frontend rejects the configuration of an engine it has built.
fn is_configuration_error(error: &DynamoError) -> bool {
    matches!(
        error.error_type(),
        ErrorType::InvalidArgument | ErrorType::Backend(BackendError::InvalidArgument)
    )
}

/// Name the engine's ZMQ KV-event publishers in its runtime data, by rank, so
/// the frontend subscribes to them itself.
///
/// The endpoint, the rank and `idempotent_stores` reach the router's ZMQ
/// ingress; stores are idempotent there only when every publisher of the
/// engine says so. Unlike the sidecar's subscriber, that ingress:
/// - subscribes to every topic on the socket, not only `topic`;
/// - does not rewrite multimodal events with `image_token_id`, so KV routing
///   of requests with images is not exact, as when the engine sets none;
/// - does not watch `heartbeat_timeout`: a publisher that goes quiet keeps
///   its blocks in the index until the engine is lost.
///
/// `engine_url` is where this frontend dials the engine; see
/// [`kv_events_endpoint`].
fn record_kv_event_sources(
    runtime_data: &mut HashMap<String, serde_json::Value>,
    sources: Vec<KvEventSource>,
    engine_url: &str,
) -> Result<(), DynamoError> {
    let mut endpoints = serde_json::Map::new();
    let mut idempotent_stores = true;
    for source in sources {
        match source {
            KvEventSource::Zmq {
                endpoint,
                dp_rank,
                idempotent_stores: idempotent,
                topic: _,
                image_token_id: _,
                heartbeat_timeout: _,
            } => {
                endpoints.insert(
                    dp_rank.to_string(),
                    kv_events_endpoint(endpoint, engine_url).into(),
                );
                idempotent_stores &= idempotent;
            }
            KvEventSource::Push { dp_rank, .. } => {
                return Err(error(
                    ErrorType::Backend(BackendError::InvalidArgument),
                    format!(
                        "DP rank {dp_rank} pushes KV events in-process; a frontend can only subscribe to ZMQ publishers"
                    ),
                ));
            }
        }
    }
    if endpoints.is_empty() {
        return Ok(());
    }
    runtime_data.insert(
        DIRECT_KV_EVENTS_ENDPOINTS_RUNTIME_KEY.to_string(),
        endpoints.into(),
    );
    if idempotent_stores {
        runtime_data.insert(
            DIRECT_KV_EVENTS_IDEMPOTENT_STORES_RUNTIME_KEY.to_string(),
            true.into(),
        );
    }
    Ok(())
}

/// The address this frontend subscribes to a KV-event publisher at. A
/// loopback address an engine reports is on the engine's own host, where its
/// sidecar runs. A frontend that dials the engine at another host subscribes
/// at that host instead.
///
/// This is a workaround until engines report the host a publisher is bound
/// to. SGLang reports loopback both for a publisher bound on every interface,
/// which the rewritten address reaches, and for one bound on loopback only,
/// which nothing off the engine's host can reach.
fn kv_events_endpoint(endpoint: String, engine_url: &str) -> String {
    let Some(engine_host) = engine_host(engine_url) else {
        return endpoint;
    };
    let publisher = endpoint.strip_prefix("tcp://").and_then(split_host_port);
    match publisher {
        Some((host, port)) if is_loopback_host(host) && !dials_this_host(engine_host) => {
            format!("tcp://{engine_host}:{port}")
        }
        _ => endpoint,
    }
}

/// The host an engine is dialed at, with an IPv6 host in its brackets. `None`
/// for a Unix socket, which is on this host. The URL may have no scheme, and
/// no port: the port is dropped from an address that names the default one.
fn engine_host(engine_url: &str) -> Option<&str> {
    let engine_url = engine_url.trim();
    if engine_url.starts_with("unix:") {
        return None;
    }
    let authority = engine_url
        .split_once("://")
        .map_or(engine_url, |(_, authority)| authority);
    let authority = authority.split('/').next().unwrap_or_default();
    let host = split_host_port(authority).map_or(authority, |(host, _)| host);
    (!host.is_empty()).then_some(host)
}

/// `HOST` and `PORT` of `HOST:PORT`, with an IPv6 host in its brackets.
fn split_host_port(authority: &str) -> Option<(&str, &str)> {
    let (host, port) = authority.rsplit_once(':')?;
    let bracketed = host.starts_with('[') && host.ends_with(']');
    (!host.is_empty() && !port.is_empty() && (bracketed || !host.contains(':')))
        .then_some((host, port))
}

fn is_loopback_host(host: &str) -> bool {
    let host = host.trim_matches(&['[', ']'][..]);
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|address| address.is_loopback())
}

/// Whether an engine dialed at `host` is on this host: at a loopback address,
/// or at the unspecified one, which connects to this host.
fn dials_this_host(host: &str) -> bool {
    is_loopback_host(host)
        || host
            .trim_matches(&['[', ']'][..])
            .parse::<std::net::IpAddr>()
            .is_ok_and(|address| address.is_unspecified())
}

fn error(error_type: ErrorType, message: impl Into<String>) -> DynamoError {
    DynamoError::builder()
        .error_type(error_type)
        .message(message)
        .build()
}

/// The reason of an error that carries no classification: what
/// `DynamoError::msg` and the conversion from a plain `std::error::Error`
/// build, as `Internal`.
const UNCLASSIFIED_REASON: &str = "runtime.unclassified";

/// The error the router gets when a frame engine fails to open a session.
///
/// An engine types its errors `Backend(..)`, and the router's fault detection
/// reads top-level types: it reports the instance down for `CannotConnect`,
/// `Disconnected`, `ConnectionTimeout` and `ResponseTimeout`, passes it over
/// for about a second for `WorkerOverloaded`, and does nothing to it for
/// `Cancelled`. So each of those backend errors becomes its top-level type,
/// with the engine's error as its cause, and the route span records that type
/// too.
///
/// An error with no classification is reported as the request plane reports a
/// failure before the stream, as `CannotConnect`, so that an engine that fails
/// sessions without saying why does not keep its share of new ones. That is
/// `Unknown`, `Backend(Unknown)`, and any error with [`UNCLASSIFIED_REASON`].
///
/// Every other error passes unchanged: one that is already top-level,
/// `Backend(EngineShutdown)` and `Backend(StreamIncomplete)`, which the router
/// reports an instance down for as they are, and `Internal` with another
/// reason, which is also what a builder given no type builds.
///
/// The mapping reads the `Backend(..)` type only, which is how this crate
/// has engines type their errors. A canonical class is top-level whatever its
/// reason: `Unavailable` with `backend.cannot_connect` passes unchanged, and
/// the router does not report an instance down for it.
fn frame_open_error(setup_error: DynamoError) -> DynamoError {
    // Read once: `error_type` checks the error's class against its reason.
    let engine_type = setup_error.error_type();
    let unclassified = matches!(
        engine_type,
        ErrorType::Unknown | ErrorType::Backend(BackendError::Unknown)
    ) || setup_error.reason().as_str() == UNCLASSIFIED_REASON;
    if unclassified {
        return pre_stream_failure_error(StreamPrologueError::new(
            setup_error.to_string(),
            setup_error,
        ));
    }
    let fault = match engine_type {
        ErrorType::Backend(BackendError::CannotConnect) => ErrorType::CannotConnect,
        ErrorType::Backend(BackendError::Disconnected) => ErrorType::Disconnected,
        ErrorType::Backend(BackendError::ConnectionTimeout) => ErrorType::ConnectionTimeout,
        ErrorType::Backend(BackendError::ResponseTimeout) => ErrorType::ResponseTimeout,
        ErrorType::Backend(BackendError::WorkerOverloaded) => ErrorType::WorkerOverloaded,
        ErrorType::Backend(BackendError::Cancelled) => ErrorType::Cancelled,
        _ => return setup_error,
    };
    DynamoError::builder()
        .error_type(fault)
        .message(setup_error.message().to_string())
        .cause(setup_error)
        .build()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use crate::disagg::DisaggregationMode;

    use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use dynamo_runtime::Runtime;
    use dynamo_runtime::discovery::DiscoveryQuery;
    use dynamo_runtime::distributed::DistributedConfig;
    use futures::stream::BoxStream;
    use futures::{FutureExt, StreamExt};
    use tokio::sync::Notify;

    use super::*;
    use crate::engine::{GenerateContext, LLMEngine, LlmRegistration, chunk};

    const MODEL: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../frontend/llm/tests/data/sample-models/mock-llama-3.1-8b-instruct"
    );
    const A: &str = "http://127.0.0.1:30001";
    /// Tokens per KV block, as the engines report it.
    const BLOCK_SIZE: usize = 16;

    /// What the test controls about one listed engine, across incarnations.
    #[derive(Default)]
    struct EngineState {
        up: AtomicBool,
        lost: Notify,
        cleanups: AtomicUsize,
        starts: AtomicUsize,
        /// Advertise an in-process KV-event source, which a frontend rejects.
        kv_push: AtomicBool,
        /// The ZMQ KV-event publisher to advertise, if any.
        kv_events: Option<String>,
        /// When each `start` was called.
        started_at: parking_lot::Mutex<Vec<tokio::time::Instant>>,
        /// Report the engine lost as soon as it registers.
        flaps: AtomicBool,
        /// Fail every request before its response stream, as an engine that
        /// cannot be reached does.
        refuses: AtomicBool,
        /// Never open a response stream.
        stalls: AtomicBool,
    }

    /// One incarnation of a listed engine: answers every request with one token.
    struct FakeEngine {
        state: Arc<EngineState>,
    }

    fn fake_factory(state: &Arc<EngineState>, config: WorkerConfig) -> DirectEngineFactory {
        let state = state.clone();
        Arc::new(move |_: &DirectEngineSpec| {
            let engine: Arc<dyn LLMEngine> = Arc::new(FakeEngine {
                state: state.clone(),
            });
            futures::future::ready(Ok(EngineBuild::one(
                EngineKind::Llm(engine),
                config.clone(),
            )))
            .boxed()
        })
    }

    #[async_trait]
    impl LLMEngine for FakeEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            self.state.starts.fetch_add(1, Ordering::SeqCst);
            self.state
                .started_at
                .lock()
                .push(tokio::time::Instant::now());
            if !self.state.up.load(Ordering::SeqCst) {
                return Err(error(
                    ErrorType::Backend(BackendError::CannotConnect),
                    "engine is down",
                ));
            }
            Ok(EngineConfig {
                model: MODEL.to_string(),
                served_model_name: Some("direct-test-model".to_string()),
                llm: Some(LlmRegistration {
                    kv_cache_block_size: Some(BLOCK_SIZE as u32),
                    context_length: Some(4096),
                    ..LlmRegistration::default()
                }),
                ..EngineConfig::default()
            })
        }

        async fn generate(
            &self,
            _request: PreprocessedRequest,
            _ctx: GenerateContext,
        ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
            if self.state.refuses.load(Ordering::SeqCst) {
                return Err(error(
                    ErrorType::Backend(BackendError::CannotConnect),
                    "engine is unreachable",
                ));
            }
            if self.state.stalls.load(Ordering::SeqCst) {
                std::future::pending::<()>().await;
            }
            Ok(futures::stream::iter([Ok(chunk::token(1)), Ok(LLMEngineOutput::stop())]).boxed())
        }

        async fn kv_event_sources(&self) -> Result<Vec<KvEventSource>, DynamoError> {
            if self.state.kv_push.load(Ordering::SeqCst) {
                return Ok(vec![KvEventSource::Push {
                    on_ready: Box::new(|_| Ok(())),
                    dp_rank: 0,
                }]);
            }
            Ok(self
                .state
                .kv_events
                .iter()
                .map(|endpoint| KvEventSource::Zmq {
                    endpoint: endpoint.clone(),
                    topic: String::new(),
                    dp_rank: 0,
                    image_token_id: None,
                    heartbeat_timeout: None,
                    idempotent_stores: false,
                })
                .collect())
        }

        async fn engine_lost(&self) -> DynamoError {
            if !self.state.flaps.load(Ordering::SeqCst) {
                self.state.lost.notified().await;
            }
            error(
                ErrorType::Backend(BackendError::EngineShutdown),
                "engine stopped",
            )
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            self.state.cleanups.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_engine_lost_soon_after_it_registers_keeps_backing_off() {
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        // `A` starts and registers, then reports itself lost straight away.
        let state = Arc::new(EngineState {
            up: AtomicBool::new(true),
            flaps: AtomicBool::new(true),
            ..EngineState::default()
        });
        let spec = DirectEngineSpec { url: A.to_string() };
        serve_direct_engines(
            &drt,
            vec![spec],
            fake_factory(&state, WorkerConfig::default()),
        )
        .await
        .unwrap();
        let started = |count: usize| {
            let state = state.clone();
            async move {
                tokio::time::timeout(Duration::from_secs(600), async {
                    while state.started_at.lock().len() < count {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                })
                .await
                .expect("the engine must be probed again");
                state.started_at.lock().clone()
            }
        };

        // Each return waits twice as long as the one before.
        let starts = started(4).await;
        let waits: Vec<Duration> = starts.windows(2).map(|pair| pair[1] - pair[0]).collect();
        for (wait, at_least) in waits.iter().zip([1, 2, 4]) {
            assert!(
                *wait >= Duration::from_secs(at_least),
                "returns must back off: {waits:?}"
            );
        }

        // Once the engine has served for a while, the delay starts over.
        state.flaps.store(false, Ordering::SeqCst);
        let serving = started(5).await.len();
        tokio::time::sleep(REPROBE_MAX_DELAY).await;
        let lost_at = tokio::time::Instant::now();
        state.lost.notify_one();
        let returned_at = started(serving + 1).await[serving];
        assert!(
            returned_at - lost_at < REPROBE_INITIAL_DELAY * 2,
            "an engine that served for {REPROBE_MAX_DELAY:?} must be probed after the initial delay"
        );
        drt.shutdown();
    }

    #[tokio::test]
    async fn an_engine_whose_configuration_is_rejected_is_not_probed_again() {
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        // `A` starts, but advertises KV events a frontend cannot subscribe to.
        let state = Arc::new(EngineState {
            up: AtomicBool::new(true),
            kv_push: AtomicBool::new(true),
            ..EngineState::default()
        });
        let spec = DirectEngineSpec { url: A.to_string() };
        let dispatch = serve_direct_engines(
            &drt,
            vec![spec],
            fake_factory(&state, WorkerConfig::default()),
        )
        .await
        .unwrap();
        tokio::time::timeout(Duration::from_secs(10), dispatch.stopped())
            .await
            .expect("a rejected engine must not be probed again");
        assert_eq!(state.starts.load(Ordering::SeqCst), 1);
        assert_eq!(state.cleanups.load(Ordering::SeqCst), 1);
        drt.shutdown();
    }

    #[tokio::test]
    async fn kv_event_sources_are_not_asked_for_with_kv_routing_off() {
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        // `A` advertises KV events a frontend cannot subscribe to, which a
        // frontend that routes by KV events rejects.
        let state = Arc::new(EngineState {
            up: AtomicBool::new(true),
            kv_push: AtomicBool::new(true),
            ..EngineState::default()
        });
        let spec = DirectEngineSpec { url: A.to_string() };
        let config = WorkerConfig {
            enable_kv_routing: false,
            ..WorkerConfig::default()
        };
        let endpoint = DiscoveryQuery::Endpoint {
            namespace: config.namespace.clone(),
            component: config.component.clone(),
            endpoint: config.endpoint.clone(),
        };
        serve_direct_engines(&drt, vec![spec], fake_factory(&state, config))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(10), async {
            while drt
                .discovery()
                .list(endpoint.clone())
                .await
                .unwrap()
                .is_empty()
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the engine must serve without KV events");
        drt.shutdown();
    }

    /// The engine's own constructor contacts it, so a build fails while the
    /// engine is down, or while it reports a setting its sidecar would not
    /// run with. A restart of the engine changes either, so it is built again.
    #[tokio::test(start_paused = true)]
    async fn an_engine_that_cannot_be_built_yet_is_built_again() {
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let state = Arc::new(EngineState::default());
        state.up.store(true, Ordering::SeqCst);
        let builds = Arc::new(AtomicUsize::new(0));
        let serving = fake_factory(&state, WorkerConfig::default());
        let factory_builds = builds.clone();
        let factory: DirectEngineFactory = Arc::new(move |spec: &DirectEngineSpec| {
            let failed = match factory_builds.fetch_add(1, Ordering::SeqCst) {
                0 => error(
                    ErrorType::Backend(BackendError::CannotConnect),
                    "engine is not up",
                ),
                1 => error(
                    ErrorType::Backend(BackendError::InvalidArgument),
                    "engine reports a setting its sidecar would not run with",
                ),
                _ => return serving(spec),
            };
            futures::future::ready(Err(failed)).boxed()
        });
        let endpoint = DiscoveryQuery::Endpoint {
            namespace: WorkerConfig::default().namespace,
            component: WorkerConfig::default().component,
            endpoint: WorkerConfig::default().endpoint,
        };
        serve_direct_engines(&drt, vec![DirectEngineSpec { url: A.to_string() }], factory)
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(10), async {
            while drt
                .discovery()
                .list(endpoint.clone())
                .await
                .unwrap()
                .is_empty()
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the engine must be built again and served");
        assert_eq!(builds.load(Ordering::SeqCst), 3);
        drt.shutdown();
    }

    /// A dispatch that hosts one engine, and a request routed to that engine.
    fn dispatch_to(state: EngineState) -> (DirectDispatch, AddressedRequest<PreprocessedRequest>) {
        let engine = Arc::new(FakeEngine {
            state: Arc::new(state),
        });
        let dispatch = DirectDispatch::default();
        dispatch.adapters.write().insert(
            instance_id_for_url(A),
            Arc::new(EngineAdapter::new(engine, DisaggregationMode::Aggregated)),
        );
        let request = PreprocessedRequest::builder()
            .model("direct-test-model".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .unwrap();
        let instance = Instance {
            namespace: "direct-dispatch".to_string(),
            component: "backend".to_string(),
            endpoint: "generate".to_string(),
            instance_id: instance_id_for_url(A),
            transport: TransportType::Direct(A.to_string()),
            device_type: None,
            request_plane_codec: None,
        };
        (dispatch, AddressedRequest::for_instance(request, instance))
    }

    /// A video engine that answers each request with the objects the test gives it,
    /// after recording the request it got.
    struct FakeVideoEngine {
        replies: Vec<serde_json::Value>,
        requests: parking_lot::Mutex<Vec<serde_json::Value>>,
    }

    #[async_trait]
    impl crate::RawEngine for FakeVideoEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig {
                model: "fake-video".to_string(),
                ..EngineConfig::default()
            })
        }

        async fn generate(
            &self,
            request: serde_json::Value,
            _ctx: GenerateContext,
        ) -> Result<BoxStream<'static, Result<serde_json::Value, DynamoError>>, DynamoError>
        {
            self.requests.lock().push(request);
            Ok(futures::stream::iter(self.replies.clone().into_iter().map(Ok)).boxed())
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_video_request_reaches_its_engine_as_json_and_its_replies_return_typed() {
        let engine = Arc::new(FakeVideoEngine {
            replies: vec![
                serde_json::json!({
                    "id": "job-1", "object": "video", "model": "fake-video",
                    "status": "queued", "progress": 0, "created": 7, "data": [],
                }),
                serde_json::json!({
                    "id": "job-1", "object": "video", "model": "fake-video",
                    "status": "completed", "progress": 100, "created": 7,
                    "data": [{"output_format": "mp4", "url": "file:///clips/job-1.mp4"}],
                    "inference_time_s": 1.5,
                }),
                // Not a video object: the client gets an error item, not a dropped stream.
                serde_json::json!({"id": "job-1"}),
            ],
            requests: parking_lot::Mutex::default(),
        });
        let dispatch = DirectDispatch::default();
        dispatch.raws.write().insert(
            instance_id_for_url(A),
            Arc::new(RawEngineAdapter::new(engine.clone())),
        );
        let request: NvCreateVideoRequest = serde_json::from_value(serde_json::json!({
            "prompt": "a red fox", "model": "fake-video", "seconds": 4, "size": "832x480",
        }))
        .unwrap();
        let instance = Instance {
            namespace: "direct-dispatch".to_string(),
            component: "backend".to_string(),
            endpoint: "generate".to_string(),
            instance_id: instance_id_for_url(A),
            transport: TransportType::Direct(A.to_string()),
            device_type: None,
            request_plane_codec: None,
        };
        let stream =
            StreamingDispatch::<NvCreateVideoRequest, Annotated<NvVideosResponse>>::generate(
                &dispatch,
                Context::new(AddressedRequest::for_instance(request, instance)),
            )
            .await
            .unwrap();
        let items: Vec<_> = stream.collect().await;

        let sent = engine.requests.lock().clone();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0]["prompt"], "a red fox");
        assert_eq!(sent[0]["seconds"], 4);
        assert_eq!(sent[0]["size"], "832x480");
        assert_eq!(items.len(), 3);
        let accepted = items[0].data.as_ref().unwrap();
        assert_eq!(
            (accepted.id.as_str(), accepted.status.as_str()),
            ("job-1", "queued")
        );
        let done = items[1].data.as_ref().unwrap();
        assert_eq!(done.status, "completed");
        assert_eq!(done.progress, 100);
        assert_eq!(done.data[0].url.as_deref(), Some("file:///clips/job-1.mp4"));
        assert_eq!(done.inference_time_s, Some(1.5));
        assert!(
            items[2].data.is_none() && items[2].is_error(),
            "{:?}",
            items[2]
        );
    }

    #[tokio::test]
    async fn a_video_request_for_an_engine_that_is_not_serving_cannot_connect() {
        let dispatch = DirectDispatch::default();
        let request: NvCreateVideoRequest =
            serde_json::from_value(serde_json::json!({"prompt": "p", "model": "m"})).unwrap();
        let instance = Instance {
            namespace: "direct-dispatch".to_string(),
            component: "backend".to_string(),
            endpoint: "generate".to_string(),
            instance_id: instance_id_for_url(A),
            transport: TransportType::Direct(A.to_string()),
            device_type: None,
            request_plane_codec: None,
        };
        let Err(refused) =
            StreamingDispatch::<NvCreateVideoRequest, Annotated<NvVideosResponse>>::generate(
                &dispatch,
                Context::new(AddressedRequest::for_instance(request, instance)),
            )
            .await
        else {
            panic!("no engine serves this instance");
        };
        assert_eq!(
            refused
                .downcast_ref::<DynamoError>()
                .map(DynamoError::error_type),
            Some(ErrorType::CannotConnect),
            "{refused}"
        );
    }

    #[tokio::test]
    async fn a_failure_before_the_response_stream_reports_the_engine_down() {
        let (dispatch, request) = dispatch_to(EngineState {
            refuses: AtomicBool::new(true),
            ..EngineState::default()
        });
        let Err(setup_error) = dispatch.generate(Context::new(request)).await else {
            panic!("the engine refuses the request");
        };
        // The outer `CannotConnect` is what the router reports an instance down
        // for; the engine's own error is its cause.
        assert_eq!(
            setup_error
                .downcast_ref::<DynamoError>()
                .map(DynamoError::error_type),
            Some(ErrorType::CannotConnect),
            "{setup_error}"
        );
        assert!(
            dynamo_runtime::error::match_error_chain(
                setup_error.as_ref(),
                &[ErrorType::Backend(BackendError::CannotConnect)],
                &[],
            ),
            "{setup_error}"
        );
    }

    #[tokio::test]
    async fn a_cancelled_request_that_fails_before_its_stream_ends_without_an_error() {
        let (dispatch, request) = dispatch_to(EngineState {
            refuses: AtomicBool::new(true),
            ..EngineState::default()
        });
        // The client goes away, and the engine fails the request for it. That
        // is not the engine's fault: an error here would report it down.
        let request = Context::new(request);
        request.context().stop_generating();
        let Ok(stream) = dispatch.generate(request).await else {
            panic!("a cancelled request must not fail as a pre-stream failure");
        };
        assert_eq!(stream.count().await, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn an_engine_that_does_not_open_its_stream_times_out() {
        let (dispatch, request) = dispatch_to(EngineState {
            stalls: AtomicBool::new(true),
            ..EngineState::default()
        });
        let request = request.with_establish_timeout(Some(Duration::from_secs(5)));
        let result = tokio::time::timeout(
            Duration::from_secs(60),
            dispatch.generate(Context::new(request)),
        )
        .await
        .expect("the establish timeout must end the request");
        let Err(timeout_error) = result else {
            panic!("the engine never opens a stream");
        };
        assert_eq!(
            timeout_error
                .downcast_ref::<DynamoError>()
                .map(DynamoError::error_type),
            Some(ErrorType::ResponseTimeout),
            "{timeout_error}"
        );
    }

    /// Discovery other processes share fails startup: direct engines are
    /// listed, not discovered.
    #[tokio::test]
    async fn shared_discovery_is_rejected() {
        let store = tempfile::tempdir().unwrap();
        let config = DistributedConfig {
            discovery_backend: dynamo_runtime::distributed::DiscoveryBackend::KvStore(
                dynamo_runtime::storage::kv::Selector::File(store.path().to_path_buf()),
            ),
            ..DistributedConfig::process_local()
        };
        let drt = DistributedRuntime::new(Runtime::from_current().unwrap(), config)
            .await
            .unwrap();
        let factory: DirectEngineFactory =
            Arc::new(|_: &DirectEngineSpec| panic!("no engine is built when discovery is shared"));
        let result =
            serve_direct_engines(&drt, vec![DirectEngineSpec { url: A.to_string() }], factory)
                .await;
        assert_eq!(
            result.err().map(|rejected| rejected.error_type()),
            Some(ErrorType::Backend(BackendError::InvalidArgument))
        );
        drt.shutdown();
    }

    /// A text model would be advertised as ready, and its requests would find
    /// no direct dispatch: the engine is rejected and not probed again.
    #[tokio::test]
    async fn an_engine_with_a_text_model_input_is_rejected() {
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let state = Arc::new(EngineState::default());
        state.up.store(true, Ordering::SeqCst);
        let text = WorkerConfig {
            model_input: dynamo_model_card::model_type::ModelInput::Text,
            ..WorkerConfig::default()
        };
        let dispatch = serve_direct_engines(
            &drt,
            vec![DirectEngineSpec { url: A.to_string() }],
            fake_factory(&state, text),
        )
        .await
        .unwrap();
        tokio::time::timeout(Duration::from_secs(10), dispatch.stopped())
            .await
            .expect("a rejected engine must not be probed again");
        assert_eq!(state.starts.load(Ordering::SeqCst), 0);
        drt.shutdown();
    }

    #[test]
    fn the_frontend_model_path_is_used_when_the_engines_is_not_on_this_host() {
        let options = DirectEngineOptions {
            namespace: "serving".to_string(),
            model_path: Some("/frontend/model".to_string()),
        };
        let applied = |engine_path: &str| {
            let mut config = WorkerConfig {
                model_name: engine_path.to_string(),
                ..WorkerConfig::default()
            };
            options.apply(&mut config);
            config.model_name
        };
        assert_eq!(applied(MODEL), MODEL);
        assert_eq!(applied("/engine/host/only"), "/frontend/model");
    }

    #[test]
    fn kv_event_publishers_are_recorded_by_rank() {
        // `idempotent` is whether each rank's publisher sends one remove per
        // block however many times it stored it.
        let recorded = |idempotent: [bool; 2]| {
            let mut runtime_data = HashMap::new();
            record_kv_event_sources(
                &mut runtime_data,
                (0..2)
                    .map(|dp_rank| KvEventSource::Zmq {
                        endpoint: format!("tcp://engine:{}", 5557 + dp_rank),
                        topic: String::new(),
                        dp_rank,
                        image_token_id: None,
                        heartbeat_timeout: None,
                        idempotent_stores: idempotent[dp_rank as usize],
                    })
                    .collect(),
                A,
            )
            .unwrap();
            runtime_data
        };
        let runtime_data = recorded([false, false]);
        assert_eq!(
            runtime_data[DIRECT_KV_EVENTS_ENDPOINTS_RUNTIME_KEY],
            serde_json::json!({"0": "tcp://engine:5557", "1": "tcp://engine:5558"})
        );
        // Stores are idempotent only when every publisher says so.
        let idempotent = |runtime_data: &HashMap<String, serde_json::Value>| {
            runtime_data
                .get(DIRECT_KV_EVENTS_IDEMPOTENT_STORES_RUNTIME_KEY)
                .cloned()
        };
        assert_eq!(idempotent(&runtime_data), None);
        assert_eq!(idempotent(&recorded([true, false])), None);
        assert_eq!(idempotent(&recorded([true, true])), Some(true.into()));

        let push = KvEventSource::Push {
            on_ready: Box::new(|_| Ok(())),
            dp_rank: 0,
        };
        assert_eq!(
            record_kv_event_sources(&mut HashMap::new(), vec![push], A)
                .err()
                .map(|rejected| rejected.error_type()),
            Some(ErrorType::Backend(BackendError::InvalidArgument))
        );
    }

    /// An engine reports its KV publisher on loopback, which is its own host.
    /// A frontend that dials the engine at another host subscribes there.
    #[tokio::test]
    async fn a_remote_engines_loopback_kv_publisher_is_subscribed_to_at_its_host() {
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let state = Arc::new(EngineState {
            up: AtomicBool::new(true),
            kv_events: Some("tcp://127.0.0.1:5557".to_string()),
            ..EngineState::default()
        });
        let spec = DirectEngineSpec {
            url: "http://10.30.1.241:30001".to_string(),
        };
        serve_direct_engines(
            &drt,
            vec![spec],
            fake_factory(&state, WorkerConfig::default()),
        )
        .await
        .unwrap();
        let card = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let cards = drt.discovery().list(DiscoveryQuery::AllModels).await;
                if let Some(card) = cards.unwrap().first() {
                    break card.deserialize_model::<ModelDeploymentCard>().unwrap();
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the engine must register its model card");
        assert_eq!(
            card.runtime_config.runtime_data[DIRECT_KV_EVENTS_ENDPOINTS_RUNTIME_KEY],
            serde_json::json!({"0": "tcp://10.30.1.241:5557"})
        );
        drt.shutdown();
    }

    #[test]
    fn only_a_remote_engines_loopback_kv_publisher_is_rewritten() {
        let at =
            |endpoint: &str, engine_url: &str| kv_events_endpoint(endpoint.to_string(), engine_url);
        for loopback in [
            "tcp://127.0.0.1:3002",
            "tcp://localhost:3002",
            "tcp://[::1]:3002",
        ] {
            for (engine_url, host) in [
                ("http://10.30.1.241:19000", "10.30.1.241"),
                ("prefill-1:19000", "prefill-1"),
                ("http://[fd00::7]:19000/", "[fd00::7]"),
                // An address that names the default port is listed without it.
                ("http://10.30.1.241", "10.30.1.241"),
                ("http://[fd00::7]", "[fd00::7]"),
            ] {
                assert_eq!(at(loopback, engine_url), format!("tcp://{host}:3002"));
            }
            // An engine on this host: its loopback address is right as reported.
            for local in [
                "http://127.0.0.1:19000",
                "http://localhost",
                "http://0.0.0.0:19000",
                "http://[::]:19000",
                "unix:///run/engine.sock",
            ] {
                assert_eq!(at(loopback, local), loopback);
            }
        }
        let remote = "http://10.30.1.241:19000";
        assert_eq!(at("tcp://10.30.1.99:3002", remote), "tcp://10.30.1.99:3002");
        assert_eq!(at("ipc:///tmp/kv.sock", remote), "ipc:///tmp/kv.sock");
    }

    #[test]
    fn instance_ids_ignore_surrounding_whitespace_and_trailing_slashes() {
        assert_eq!(
            instance_id_for_url("http://engine:30001"),
            instance_id_for_url(" http://engine:30001/ ")
        );
        assert_ne!(
            instance_id_for_url("http://engine:30001"),
            instance_id_for_url("http://engine:30002")
        );
    }

    struct FakeFrameEngine {
        state: Arc<EngineState>,
        refusal: Option<DynamoError>,
    }

    #[async_trait]
    impl FrameEngine for FakeFrameEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            if !self.state.up.load(Ordering::SeqCst) {
                return Err(error(
                    ErrorType::Backend(BackendError::CannotConnect),
                    "policy is down",
                ));
            }
            Ok(EngineConfig {
                model: "policy".to_string(),
                ..EngineConfig::default()
            })
        }

        async fn generate(
            &self,
            frames: ManyIn<Frame>,
        ) -> Result<ManyOut<FrameResponse>, DynamoError> {
            if let Some(refusal) = &self.refusal {
                return Err(refusal.clone());
            }
            let context = frames.context();
            let (frames, _) = frames.into_parts();
            let frames = frames.take().expect("a session's frames are taken once");
            Ok(ResponseStream::new(
                Box::pin(frames.map(FrameResponse::from_data)),
                context,
            ))
        }

        async fn engine_lost(&self) -> DynamoError {
            self.state.lost.notified().await;
            error(
                ErrorType::Backend(BackendError::EngineShutdown),
                "policy stopped",
            )
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            self.state.cleanups.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    fn action_frames(frames: Vec<Frame>) -> ManyIn<Frame> {
        Context::new(dynamo_runtime::pipeline::RequestStream::new(Box::pin(
            futures::stream::iter(frames),
        )))
    }

    async fn open_frame_session(
        dispatch: &DirectDispatch,
        input: ManyIn<Frame>,
    ) -> Result<ManyOut<FrameResponse>, Error> {
        let config = WorkerConfig::default();
        let instance = Instance {
            namespace: config.namespace,
            component: config.component,
            endpoint: config.endpoint,
            instance_id: instance_id_for_url(A),
            transport: TransportType::Direct(A.to_string()),
            device_type: None,
            request_plane_codec: None,
        };
        StreamingDispatch::<Frame, FrameResponse>::generate_bidirectional(
            dispatch,
            instance,
            String::new(),
            input,
        )
        .await
    }

    async fn action_session(
        dispatch: &DirectDispatch,
        frames: Vec<Frame>,
    ) -> Result<Vec<Frame>, Error> {
        let responses = open_frame_session(dispatch, action_frames(frames)).await?;
        Ok(responses
            .map(|response| response.0.data.expect("an echoed frame"))
            .collect()
            .await)
    }

    #[tokio::test]
    async fn frame_dispatch_opens_before_client_input_and_preserves_the_first_frame() {
        let dispatch = DirectDispatch::default();
        dispatch.frames.write().insert(
            instance_id_for_url(A),
            Arc::new(FakeFrameEngine {
                state: Arc::default(),
                refusal: None,
            }),
        );

        // A server-first protocol can open while the client is still waiting.
        let (send, receive) = futures::channel::oneshot::channel();
        let input = Context::new(dynamo_runtime::pipeline::RequestStream::new(Box::pin(
            futures::stream::once(async { receive.await.unwrap() }),
        )));
        let mut output =
            tokio::time::timeout(Duration::from_secs(2), open_frame_session(&dispatch, input))
                .await
                .expect("dispatch waited for client input")
                .unwrap();
        let first = Frame::binary(vec![0, 0xff]);
        send.send(first.clone()).unwrap();
        let echoed = tokio::time::timeout(Duration::from_secs(2), output.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(echoed.0.data, Some(first));
    }

    fn dispatch_to_refusing_action_engine(refusal: DynamoError) -> DirectDispatch {
        let dispatch = DirectDispatch::default();
        dispatch.frames.write().insert(
            instance_id_for_url(A),
            Arc::new(FakeFrameEngine {
                state: Arc::default(),
                refusal: Some(refusal),
            }),
        );
        dispatch
    }

    fn refusal(error_type: ErrorType) -> DynamoError {
        error(error_type, "policy refused the session")
    }

    async fn refused_action_session(refusal: DynamoError) -> Error {
        let dispatch = dispatch_to_refusing_action_engine(refusal);
        let Err(setup_error) = open_frame_session(&dispatch, action_frames(Vec::new())).await
        else {
            panic!("the engine refuses the session");
        };
        setup_error
    }

    fn reported_type(setup_error: &Error) -> Option<ErrorType> {
        setup_error
            .downcast_ref::<DynamoError>()
            .map(DynamoError::error_type)
    }

    #[tokio::test]
    async fn an_action_session_that_fails_to_open_reports_the_engine_down() {
        // The router reports an instance down for each reported type, which
        // `dynamo-llm`'s `direct_engines` tests check against the router
        // itself. Where the reported type is not the one the engine returned,
        // the engine's stays in the chain as the cause.
        for (refusal, reported) in [
            (
                refusal(ErrorType::Backend(BackendError::CannotConnect)),
                ErrorType::CannotConnect,
            ),
            (
                refusal(ErrorType::Backend(BackendError::Disconnected)),
                ErrorType::Disconnected,
            ),
            (
                refusal(ErrorType::Backend(BackendError::ConnectionTimeout)),
                ErrorType::ConnectionTimeout,
            ),
            (
                refusal(ErrorType::Backend(BackendError::ResponseTimeout)),
                ErrorType::ResponseTimeout,
            ),
            // No classification: as the request plane reports a failure
            // before the stream.
            (
                refusal(ErrorType::Backend(BackendError::Unknown)),
                ErrorType::CannotConnect,
            ),
            (refusal(ErrorType::Unknown), ErrorType::CannotConnect),
            (
                DynamoError::msg("policy refused the session"),
                ErrorType::CannotConnect,
            ),
            // The router reads these two as they are.
            (
                refusal(ErrorType::Backend(BackendError::EngineShutdown)),
                ErrorType::Backend(BackendError::EngineShutdown),
            ),
            (
                refusal(ErrorType::Backend(BackendError::StreamIncomplete)),
                ErrorType::Backend(BackendError::StreamIncomplete),
            ),
        ] {
            let engine_type = refusal.error_type();
            let setup_error = refused_action_session(refusal).await;
            assert_eq!(reported_type(&setup_error), Some(reported), "{setup_error}");
            assert!(
                dynamo_runtime::error::match_error_chain(setup_error.as_ref(), &[engine_type], &[]),
                "{setup_error}"
            );
        }
    }

    /// A session the engine cancels, or refuses for load or for the request's
    /// own fault, is not the engine being down, so the dispatch reports these
    /// types. What the router does with a reported type is checked against
    /// the router itself in `dynamo-llm`'s `direct_engines` tests.
    #[tokio::test]
    async fn an_action_session_refused_for_its_own_reason_does_not_report_the_engine_down() {
        for (refusal, reported) in [
            (
                refusal(ErrorType::Backend(BackendError::Cancelled)),
                ErrorType::Cancelled,
            ),
            (
                refusal(ErrorType::Backend(BackendError::WorkerOverloaded)),
                ErrorType::WorkerOverloaded,
            ),
            // Already top-level: passed on as the engine returned them.
            (
                refusal(ErrorType::CapacityExhausted),
                ErrorType::CapacityExhausted,
            ),
            (
                refusal(ErrorType::DeadlineExceeded),
                ErrorType::DeadlineExceeded,
            ),
            (
                refusal(ErrorType::InvalidRequest),
                ErrorType::InvalidRequest,
            ),
            // `Internal`, which a builder given no type builds, is a type too.
            (
                DynamoError::builder()
                    .message("policy refused the session")
                    .build(),
                ErrorType::Internal,
            ),
            // A canonical class is not read by its reason.
            (
                DynamoError::builder()
                    .class(ErrorType::Unavailable)
                    .reason(
                        dynamo_runtime::error::ErrorReason::new("backend.cannot_connect")
                            .expect("a registered reason"),
                    )
                    .message("policy refused the session")
                    .build(),
                ErrorType::Unavailable,
            ),
        ] {
            let setup_error = refused_action_session(refusal).await;
            assert_eq!(reported_type(&setup_error), Some(reported), "{setup_error}");
        }
    }

    #[tokio::test]
    async fn a_closed_action_session_that_fails_to_open_ends_without_an_error() {
        let dispatch = dispatch_to_refusing_action_engine(refusal(ErrorType::Backend(
            BackendError::CannotConnect,
        )));
        // The client goes away, and the engine fails the session for it. That
        // is not the engine's fault: an error here would report it down.
        let input = action_frames(Vec::new());
        input.context().stop_generating();
        let Ok(stream) = open_frame_session(&dispatch, input).await else {
            panic!("a closed session must not fail as a pre-stream failure");
        };
        assert_eq!(stream.count().await, 0);
    }

    /// The clock is paused: once the policy is lost the host probes it again
    /// after `REPROBE_INITIAL_DELAY`, and each failed probe cleans up the
    /// engine it built, on the counter this test reads. Paused, no probe is
    /// due before the test reads the counter, whether or not its check
    /// yields. On a real clock that holds only while the check does not
    /// yield between its sleep and its read.
    #[tokio::test(start_paused = true)]
    async fn an_action_engine_serves_sessions_until_it_is_lost() {
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let state = Arc::new(EngineState {
            up: AtomicBool::new(true),
            ..EngineState::default()
        });
        let factory_state = state.clone();
        let factory: DirectEngineFactory = Arc::new(move |_: &DirectEngineSpec| {
            let engine = Arc::new(FakeFrameEngine {
                state: factory_state.clone(),
                refusal: None,
            });
            futures::future::ready(Ok(EngineBuild::one(
                EngineKind::Frames(engine),
                WorkerConfig::default(),
            )))
            .boxed()
        });
        let dispatch =
            serve_direct_engines(&drt, vec![DirectEngineSpec { url: A.to_string() }], factory)
                .await
                .unwrap();
        let card = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let cards = drt.discovery().list(DiscoveryQuery::AllModels).await;
                if let Some(card) = cards.unwrap().first() {
                    break card.deserialize_model::<ModelDeploymentCard>().unwrap();
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the policy must register its model card");
        assert_eq!(card.name(), "policy");
        assert_eq!(card.model_type, ModelType::Actions);
        assert_eq!(card.model_input, ModelInput::Text);
        assert_eq!(card.worker_type, Some(WorkerType::Aggregated));
        assert!(
            card.router_config.is_none(),
            "the card must leave routing to the frontend's router mode"
        );

        let frames = vec![Frame::binary(vec![0xc1, 0xff]), Frame::text("observation")];
        assert_eq!(
            action_session(&dispatch, frames.clone()).await.unwrap(),
            frames
        );

        state.up.store(false, Ordering::SeqCst);
        state.lost.notify_one();
        // The host withdraws the card first and cleans the engine up last, with
        // the dispatch entry removed in between, so wait for the cleanup too.
        tokio::time::timeout(Duration::from_secs(10), async {
            while !drt
                .discovery()
                .list(DiscoveryQuery::AllModels)
                .await
                .unwrap()
                .is_empty()
                || state.cleanups.load(Ordering::SeqCst) == 0
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("a lost policy must leave discovery and be cleaned up");
        assert_eq!(state.cleanups.load(Ordering::SeqCst), 1);
        let Err(rejected) = action_session(&dispatch, frames).await else {
            panic!("a lost policy must not serve");
        };
        assert_eq!(
            rejected
                .downcast_ref::<DynamoError>()
                .map(DynamoError::error_type),
            Some(ErrorType::CannotConnect)
        );
        drt.shutdown();
    }

    #[test]
    fn direct_mode_serves_llm_and_aggregated_action_and_video_engines_only() {
        struct NoRaw;

        #[async_trait]
        impl crate::RawEngine for NoRaw {
            async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
                unreachable!("a rejected engine is not started")
            }

            async fn generate(
                &self,
                _request: serde_json::Value,
                _ctx: GenerateContext,
            ) -> Result<BoxStream<'static, Result<serde_json::Value, DynamoError>>, DynamoError>
            {
                unreachable!("a rejected engine serves nothing")
            }

            async fn cleanup(&self) -> Result<(), DynamoError> {
                Ok(())
            }
        }

        let config = WorkerConfig::default();
        let action = EngineKind::Frames(Arc::new(FakeFrameEngine {
            state: Arc::default(),
            refusal: None,
        }));
        validate_direct_engine(&action, &config).unwrap();
        let prefill = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Prefill,
            ..WorkerConfig::default()
        };
        let raw = || EngineKind::Raw(Arc::new(NoRaw));
        let video = WorkerConfig {
            model_input: ModelInput::Text,
            endpoint_types: "videos".to_string(),
            ..WorkerConfig::default()
        };
        validate_direct_engine(&raw(), &video).unwrap();
        let images = WorkerConfig {
            endpoint_types: "images".to_string(),
            ..video.clone()
        };
        let videos_and_images = WorkerConfig {
            endpoint_types: "videos,images".to_string(),
            ..video.clone()
        };
        let video_prefill = WorkerConfig {
            disaggregation_mode: DisaggregationMode::Prefill,
            ..video.clone()
        };
        let video_tokens = WorkerConfig {
            model_input: ModelInput::Tokens,
            ..video.clone()
        };
        for (engine, config) in [
            (action, &prefill),
            (raw(), &config),
            (raw(), &images),
            (raw(), &videos_and_images),
            (raw(), &video_prefill),
            (raw(), &video_tokens),
        ] {
            let rejected = validate_direct_engine(&engine, config).unwrap_err();
            assert!(is_configuration_error(&rejected), "{rejected}");
        }
    }

    #[test]
    fn a_build_that_is_not_one_engine_is_a_configuration_error() {
        let node = EngineBuild::Node(Box::new(|_, _| async { Ok(()) }.boxed()));
        for build in [EngineBuild::Engines(Vec::new()), node] {
            let Err(rejected) = single_engine(build) else {
                panic!("only a build of one engine is served");
            };
            assert!(is_configuration_error(&rejected), "{rejected}");
        }
        let two = || {
            let engine: Arc<dyn FrameEngine> = Arc::new(FakeFrameEngine {
                state: Arc::default(),
                refusal: None,
            });
            (EngineKind::Frames(engine), WorkerConfig::default())
        };
        let Err(rejected) = single_engine(EngineBuild::Engines(vec![two(), two()])) else {
            panic!("a build of two engines is not served");
        };
        assert!(rejected.to_string().contains("built 2"), "{rejected}");
        assert!(single_engine(EngineBuild::Engines(vec![two()])).is_ok());
    }
}
