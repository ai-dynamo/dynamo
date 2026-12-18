// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The session adapter of a draft decoder in disaggregated speculative
//! decoding.
//!
//! In disaggregated speculative decoding, a target decoder gets its draft
//! tokens from a draft decoder on LPUs. The two exchange the tokens directly.
//! Dynamo owns the session between them: for each client request, the
//! frontend sends one request to [`DraftSessionEngine`], and that request is
//! the session.
//!
//! ```text
//!  frontend             adapter                draft decoder
//!     |--- request ------->|--- open session ---->|
//!     |                    |<-- "ready" ----------|
//!     |<-- descriptor -----|                      |
//!     |                    |<-- "prefilled" ------|
//!     |--- stop ---------->|--- half-close ------>|
//!     |                    |<-- "released" -------|
//!     |                    |--- release mirror --------> draft prefill server
//!     |<-- end ------------|
//! ```
//!
//! The frontend gives the descriptor to the target decoder, which uses it to
//! find the session on the draft decoder. The descriptor has the digest of
//! the prompt and of the sampling values as `prompt_sha256_v2`. The target
//! decoder computes the same digest from its request and refuses a session
//! with a different value. The target decoder accepts this form of the digest
//! only with `LPU_FAST_PREPARED_DIGEST=1` in its environment. A draft prefill server computes the
//! draft state of the prompt and keeps a mirror of the prompt for the session.
//! The adapter releases the mirror when the session is gone.
//!
//! The draft decoder uses the mirror until it sends "released": a transfer
//! from the draft prefill server can be in progress when the request stops.
//! The adapter thus releases the mirror only after "released". The wait for
//! that reply has its own limit, which is not less than the limit that the
//! draft decoder has for a release. If the reply does not come, the adapter
//! keeps the mirror until that limit has passed after the close request. The
//! draft decoder then uses the mirror no more.
//!
//! The draft decoder has a fixed number of sessions, and it refuses a new
//! session while all of them are open. A session stays open until the draft
//! decoder sends "released". The frontend cannot see that time: the response
//! stream of a request can end when the stop arrives, before the close is
//! complete. The adapter thus counts the free sessions. A request that finds
//! no free session waits in the adapter, in the order of arrival, and no
//! session request goes to a full draft decoder. A session keeps its count
//! until "released" comes, until its connection ends, or until the release
//! limit has passed.
//!
//! The count can be wrong for a short time: for example, the draft decoder
//! holds the sessions of an adapter process that stopped. The draft decoder
//! then refuses the session, or it closes the connection before it reads the
//! request. No session is open after that, thus the adapter tries the open
//! step again until the session limit has passed. The frontend thus gets no
//! refusal that it must try again.
//!
//! A session can fail while its request is open. The adapter sends the fault
//! to the frontend first and closes the session after that. The close can
//! wait for "released" until the release limit, and the frontend must stop
//! the decode request of the client without that wait.
//!
//! The adapter can publish a larger number than the draft decoder has
//! sessions. The frontend then has more requests open than the draft decoder
//! has sessions, and the requests above that number wait in the adapter. The
//! frontend starts the target prefill of a request together with its session
//! request, thus the target prefill of a request that waits is in progress.
//!
//! The frontend selects the draft prefill server of each session and puts
//! the base URL of that server in the request. The adapter gives the URL to
//! the draft decoder and uses it for the release of the mirror. The adapter
//! thus has no list of draft prefill servers.
//!
//! A request can have a cache salt. Two salts must not share a prefix cache.
//! When the draft decoder and its draft prefill servers keep the caches of
//! two salts apart, the adapter publishes `"cache_salt": true` in its card
//! and gives the salt of each request to the draft decoder. If not, the
//! frontend sends no request with a salt to the adapter, and the adapter
//! refuses such a request.
//!
//! The salt goes to the draft decoder with the tag `dynamo-cache-salt:`. The
//! draft prefill server gives the salt to its engine, and the engine puts it
//! in the KV events of the blocks that it stores. The router reads the cache
//! namespace of a KV event only from a tagged salt. With no tag the router
//! puts the blocks of all salts in one namespace, and no request with a salt
//! then has a cached block on a draft prefill server.
//!
//! The descriptor goes out at "ready", thus the target decoder can have it
//! before "prefilled". The descriptor names the relay of the adapter, where
//! the target decoder waits for "prefilled".
//!
//! The adapter runs in each Pod of the draft decoder, and only the adapter in
//! the Pod of rank 0 uses this engine. Its draft decoder is thus in its Pod,
//! on the loopback address. The descriptor also names the DraftAPI listener
//! of rank 0, at the address of the Pod. A target decoder connects to it for
//! the draft tokens, thus a target decoder needs no address of a draft
//! decoder in its settings.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use dynamo_backend_common::error::{backend_error, connection_timeout, invalid_argument};
use dynamo_backend_common::{
    AsyncEngineContext, BackendError, DisaggregationMode, DynamoError, EngineConfig, ErrorType,
    GenerateContext, LLMEngine, LLMEngineOutput, LlmRegistration, PreprocessedRequest,
    WorkerConfig,
};
use dynamo_runtime::metrics::prometheus_names::labels;
use futures::stream::BoxStream;
use serde_json::{Value, json};
use tokio::sync::{Semaphore, SemaphorePermit, mpsc};
use tokio::time::{Instant, sleep, sleep_until, timeout, timeout_at};
use tokio_util::sync::CancellationToken;
use tracing::Instrument as _;

use crate::draft_decoder::{DraftDecoder, Prompt, Session};
use crate::prefilled_relay::{self, PrefilledRelay, RelayedSession};

/// The key of the speculative decoding block in a model card, in the
/// `extra_args` of a request, and in the first frame of the adapter.
pub(crate) const BLOCK_KEY: &str = "disagg_spec_decode";
/// The version of the block.
pub(crate) const BLOCK_VERSION: u32 = 1;
/// The key in the block of the card of an adapter: the draft side keeps the
/// prefix caches of two cache salts apart.
const CACHE_SALT_KEY: &str = "cache_salt";
// Must match DYNAMO_CACHE_SALT_PREFIX in lib/router/kv-events/src/zmq_wire/extra_keys.rs.
const DYNAMO_CACHE_SALT_PREFIX: &str = "dynamo-cache-salt:";

/// The relay serves this number of clients for each session request that the
/// adapter accepts. A target decoder uses one connection for a session.
const RELAY_CLIENTS_PER_SESSION_REQUEST: usize = 4;
/// The time between two tries of the open step when the draft decoder had no
/// free session.
const OPEN_RETRY_INTERVAL: Duration = Duration::from_millis(100);

type Frame = Result<LLMEngineOutput, DynamoError>;

/// How a session ended without an error that the frontend must still get.
enum End {
    /// The request stopped, or the frontend dropped its stream.
    Stopped,
    /// The session failed, and its fault went to the frontend as the last
    /// frame of the request.
    Faulted,
}

/// True when the open step failed because the draft decoder had no free
/// session: it refused the session, or it closed the connection before the
/// admission reply, as a full draft decoder does. No session is open then.
fn no_session_was_free(error: &DynamoError) -> bool {
    matches!(
        error.error_type(),
        ErrorType::Backend(BackendError::WorkerOverloaded | BackendError::Disconnected)
    )
}

/// What [`DraftSessionEngine::connect`] needs to serve the sessions of one
/// draft decoder.
#[derive(Clone)]
pub struct DraftSessionOptions {
    /// The name of the draft model. The adapter registers as a decode worker
    /// of this model.
    pub served_model_name: String,
    /// Hugging Face model ID or local path for the tokenizer and the chat
    /// template of the model card. Without it, the card has the name only.
    pub model_path: Option<String>,
    /// The address at which the adapter reaches the draft decoder. The draft
    /// decoder is in the Pod of the adapter, thus the usual value is the
    /// loopback address.
    pub draft_decoder_host: String,
    /// The session port of the draft decoder.
    pub session_port: u16,
    /// The status port of the draft decoder.
    pub status_port: u16,
    /// The DraftAPI port of the draft decoder. With `pod_address`, it is
    /// `draft_api` in the session descriptor.
    pub draft_api_port: u16,
    /// The number of sessions that the draft decoder can have open at one
    /// time. The adapter has no more open sessions than this: a request
    /// that finds no free session waits.
    pub sessions: u32,
    /// The number of session requests that the adapter accepts at one time.
    /// The adapter publishes it; the frontend sends no more requests than
    /// this. It is not less than `sessions`. With a larger number, the
    /// requests above `sessions` wait in the adapter, and the frontend runs
    /// their target prefill during that wait.
    pub session_requests: u32,
    /// The pairing tag. A target decoder works only with the adapter that
    /// publishes the same tag.
    pub pairing: String,
    /// The API key of the draft prefill servers.
    pub api_key: Option<String>,
    /// The address of the Pod of the adapter. The target decoders reach the
    /// relay of the adapter and the DraftAPI listener of the draft decoder
    /// at this address. It is the host part of `prefilled_relay` and of
    /// `draft_api` in the session descriptor.
    pub pod_address: String,
    /// The port on which the adapter relays "prefilled" to the target
    /// decoders. With port 0 the system selects a free port.
    pub prefilled_relay_port: u16,
    /// The draft decoder and its draft prefill servers keep the prefix
    /// caches of two cache salts apart. The adapter then publishes
    /// `"cache_salt": true` and sends the cache salt of a request to the
    /// draft decoder. Without it, the adapter refuses a request that has a
    /// cache salt.
    pub cache_salt: bool,
    /// The limit of each wait for the draft decoder or for a draft prefill
    /// server, but not of the wait for the release of a session.
    pub timeout: Duration,
    /// The limit of the wait for "released" after the close of a session. It
    /// must not be less than the limit that the draft decoder has for the
    /// release of a session. Before this time has passed after the close
    /// request, the adapter releases the mirror of the session only when
    /// "released" came.
    pub release_timeout: Duration,
    /// The caller's worker settings. [`DraftSessionEngine::connect`] sets the
    /// decode role and its component, the model names, and the metrics
    /// labels, and turns KV routing off.
    pub worker: WorkerConfig,
}

/// An [`LLMEngine`] whose requests are the sessions of one draft decoder. It
/// gives no token.
pub struct DraftSessionEngine {
    sessions: Arc<Sessions>,
    engine_config: EngineConfig,
}

impl DraftSessionEngine {
    /// Waits until the draft decoder accepts sessions, then builds the engine
    /// and the worker configuration that registers it.
    ///
    /// If the draft decoder in the Pod is not rank 0, this function logs an
    /// error and does not return. The adapter then registers nothing and
    /// stays alive.
    pub async fn connect(
        options: DraftSessionOptions,
    ) -> Result<(Self, WorkerConfig), DynamoError> {
        let name = options.served_model_name.trim().to_owned();
        if name.is_empty() {
            return Err(invalid_argument(
                "the session adapter needs the name of the draft model",
            ));
        }
        let pod_address = options.pod_address.trim();
        if pod_address.is_empty() {
            return Err(invalid_argument(
                "the session adapter needs the address of its Pod",
            ));
        }
        if options.session_requests < options.sessions {
            return Err(invalid_argument(
                "the session adapter cannot accept fewer session requests than the draft \
                 decoder has sessions",
            ));
        }
        // The draft decoder and the draft prefill servers are peers in the
        // cluster, thus a proxy from the environment does not apply.
        let http = reqwest::Client::builder()
            .no_proxy()
            .build()
            .map_err(|error| {
                invalid_argument(format!("could not configure the HTTP client: {error}"))
            })?;
        let cancel = CancellationToken::new();
        let relay = PrefilledRelay::bind(
            pod_address,
            options.prefilled_relay_port,
            RELAY_CLIENTS_PER_SESSION_REQUEST * options.session_requests as usize,
            cancel.clone(),
        )
        .await?;
        let draft_api = prefilled_relay::endpoint(pod_address, options.draft_api_port);
        let draft_decoder = DraftDecoder::new(
            options.draft_decoder_host,
            options.session_port,
            options.status_port,
            http.clone(),
        );
        if !draft_decoder.wait_ready().await {
            tracing::error!(
                "The draft decoder in this Pod is not rank 0, thus the rank of the adapter is \
                 wrong. The adapter does not register."
            );
            return std::future::pending().await;
        }

        let mut block = json!({
            "version": BLOCK_VERSION,
            "pairing": options.pairing,
            "sessions": options.session_requests,
        });
        if options.cache_salt {
            block[CACHE_SALT_KEY] = json!(true);
        }
        let engine_config = EngineConfig {
            model: name.clone(),
            served_model_name: Some(name.clone()),
            runtime_data: HashMap::from([(BLOCK_KEY.to_string(), block)]),
            llm: Some(LlmRegistration {
                max_num_seqs: Some(u64::from(options.session_requests)),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mode = DisaggregationMode::Decode;
        let worker = options.worker;
        let worker_config = WorkerConfig {
            component: mode.registration_component(&worker.component).to_string(),
            model_name: options.model_path.unwrap_or_default(),
            served_model_name: Some(name.clone()),
            disaggregation_mode: mode,
            // The adapter has no KV cache.
            enable_kv_routing: false,
            enable_local_indexer: false,
            route_to_encoder: false,
            metrics_labels: [labels::MODEL, labels::MODEL_NAME]
                .map(|label| (label.to_string(), name.clone()))
                .into(),
            ..worker
        };
        let sessions = Sessions {
            draft_decoder,
            draft_api,
            mirrors: Arc::new(Mirrors {
                http,
                api_key: options.api_key,
                timeout: options.timeout,
            }),
            free: Semaphore::new(options.sessions as usize),
            timeout: options.timeout,
            release_timeout: options.release_timeout,
            cache_salt: options.cache_salt,
            relay,
            cancel,
        };
        let engine = Self {
            sessions: Arc::new(sessions),
            engine_config,
        };
        Ok((engine, worker_config))
    }
}

#[async_trait]
impl LLMEngine for DraftSessionEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        Ok(self.engine_config.clone())
    }

    /// Opens one session. The stream gives the session descriptor in its
    /// first frame, then stays open until the request stops.
    ///
    /// The session runs in its own task. The task closes the session also
    /// when the frontend drops the stream and sends no stop.
    async fn generate(
        &self,
        request: PreprocessedRequest,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Frame>, DynamoError> {
        let (output, mut frames) = mpsc::channel(2);
        let sessions = Arc::clone(&self.sessions);
        tokio::spawn(
            sessions
                .serve(request, ctx.inner_arc(), output)
                .in_current_span(),
        );
        Ok(Box::pin(async_stream::stream! {
            while let Some(frame) = frames.recv().await {
                yield frame;
            }
        }))
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.sessions.cancel.cancel();
        Ok(())
    }
}

/// What each session of the adapter uses.
struct Sessions {
    draft_decoder: DraftDecoder,
    /// `<address>:<port>` of the DraftAPI listener of the draft decoder.
    draft_api: String,
    mirrors: Arc<Mirrors>,
    /// The free sessions of the draft decoder: one permit for each session
    /// that it can have open. A session has its permit from before the open
    /// step until the draft decoder holds the session no more.
    free: Semaphore,
    timeout: Duration,
    release_timeout: Duration,
    /// The draft side keeps the prefix caches of two cache salts apart.
    cache_salt: bool,
    relay: PrefilledRelay,
    /// Cancelled at cleanup. Each open session then closes, and the relay
    /// stops.
    cancel: CancellationToken,
}

impl Sessions {
    /// Runs the session of one request and sends its frames to `output`.
    async fn serve(
        self: Arc<Self>,
        request: PreprocessedRequest,
        ctx: Arc<dyn AsyncEngineContext>,
        output: mpsc::Sender<Frame>,
    ) {
        let terminal = match self.session(&request, &*ctx, &output).await {
            Ok(End::Stopped) => Ok(LLMEngineOutput::cancelled()),
            // The fault was the last frame.
            Ok(End::Faulted) => return,
            Err(error) => {
                tracing::warn!(request_id = ctx.id(), %error, "Draft session failed");
                Err(error)
            }
        };
        // The send fails when the frontend dropped the stream.
        let _ = output.send(terminal).await;
    }

    async fn session(
        &self,
        request: &PreprocessedRequest,
        ctx: &dyn AsyncEngineContext,
        output: &mpsc::Sender<Frame>,
    ) -> Result<End, DynamoError> {
        let prompt = Prompt::of(request)?;
        let draft_prefill_url = draft_prefill_url(request);
        let cache_salt = request
            .routing
            .as_ref()
            .and_then(|routing| routing.cache_namespace.as_deref());
        // The frontend sends a request with a cache salt only to an adapter
        // that publishes the capability. A session without the salt would
        // use the prefix cache of other salts.
        if cache_salt.is_some() && !self.cache_salt {
            return Err(invalid_argument(
                "the request has a cache salt, and this draft decoder does not keep the \
                 caches of two salts apart",
            ));
        }
        // The engine of the draft prefill server publishes the salt in its KV
        // events. The router reads a cache namespace only from a tagged salt.
        let cache_salt = cache_salt.map(|salt| format!("{DYNAMO_CACHE_SALT_PREFIX}{salt}"));

        // A full draft decoder refuses a session. Wait here until a session is
        // free: no session request then goes to a full draft decoder.
        let Some(permit) = self.free_session(ctx, output).await else {
            tracing::debug!(
                request_id = ctx.id(),
                "The request stopped before a draft session was free"
            );
            return Ok(End::Stopped);
        };

        let opened = self
            .open(
                &prompt,
                draft_prefill_url,
                cache_salt.as_deref(),
                ctx,
                output,
            )
            .await?;
        let Some(mut session) = opened else {
            tracing::debug!(
                request_id = ctx.id(),
                "The request stopped before the draft decoder had a free session"
            );
            return Ok(End::Stopped);
        };
        tracing::debug!(
            request_id = ctx.id(),
            session = session.request_id,
            mirror = session.mirror_id,
            draft_prefill_url,
            "Draft session is open"
        );

        // The relay must know the session before a target decoder has the
        // descriptor.
        let relayed = self.relay.session(session.request_id);
        let descriptor = json!({
            "request_id": session.request_id,
            "prompt_sha256_v2": prompt.sha256_v2(),
            "prefilled_relay": self.relay.endpoint(),
            "draft_api": self.draft_api,
        });
        drop(prompt);
        // The send fails when the frontend dropped the stream. The session
        // then closes immediately.
        let is_sent = output.send(Ok(first_frame(descriptor))).await.is_ok();
        let fault = if is_sent {
            self.hold(&mut session, &relayed, ctx, output).await
        } else {
            None
        };
        // The request is at its end. A target decoder that waits for
        // "prefilled" gets a closed connection.
        drop(relayed);
        // The fault goes to the frontend before the close. The close waits
        // for "released", up to the release limit, and the frontend must
        // stop the decode leg of the request now. The fault is the last
        // frame of the request.
        let faulted = fault.is_some();
        if let Some(error) = fault {
            tracing::warn!(request_id = ctx.id(), %error, "Draft session failed");
            let _ = output.send(Err(error)).await;
        }
        let closed = self.close(session, draft_prefill_url, permit).await;
        tracing::debug!(request_id = ctx.id(), "Draft session is closed");
        if !faulted {
            return closed.map(|()| End::Stopped);
        }
        if let Err(error) = closed {
            tracing::warn!(
                request_id = ctx.id(),
                %error,
                "The close of a failed draft session failed"
            );
        }
        Ok(End::Faulted)
    }

    /// Opens a session on the draft decoder.
    ///
    /// A draft decoder that is full refuses the session, or it closes the
    /// connection before it reads the request. The adapter has the count of
    /// the free sessions, thus this is not usual. It can still occur: for
    /// example, the draft decoder holds the sessions of an adapter process
    /// that stopped. No session is open after such a failure, thus the
    /// adapter tries again until the session limit has passed. The error is
    /// then the last refusal.
    ///
    /// Returns `None` when the request stops between two tries. A try that
    /// is in progress completes first: the draft decoder can have the
    /// session then, and only the close step releases its mirror.
    async fn open(
        &self,
        prompt: &Prompt,
        draft_prefill_url: Option<&str>,
        cache_salt: Option<&str>,
        ctx: &dyn AsyncEngineContext,
        output: &mpsc::Sender<Frame>,
    ) -> Result<Option<Session>, DynamoError> {
        let mut refusal = None;
        let open = async {
            loop {
                let socket = self.draft_decoder.connect().await?;
                match Session::open(socket, prompt, draft_prefill_url, cache_salt).await {
                    Err(error) if no_session_was_free(&error) => {
                        if refusal.is_none() {
                            tracing::debug!(
                                request_id = ctx.id(),
                                %error,
                                "The draft decoder had no free session. The adapter tries again."
                            );
                        }
                        refusal = Some(error);
                        tokio::select! {
                            biased;
                            _ = self.ended(ctx, output) => return Ok(None),
                            _ = sleep(OPEN_RETRY_INTERVAL) => {}
                        }
                    }
                    result => return result.map(Some),
                }
            }
        };
        let opened = timeout(self.timeout, open).await;
        match (opened, refusal) {
            (Ok(result), _) => result,
            (Err(_), Some(refusal)) => Err(refusal),
            (Err(_), None) => Err(connection_timeout(
                "the draft decoder did not open the session in time",
            )),
        }
    }

    /// Waits for a free session of the draft decoder. The requests get the
    /// free sessions in the order of arrival. Returns `None` when the request
    /// stops before a session is free.
    async fn free_session(
        &self,
        ctx: &dyn AsyncEngineContext,
        output: &mpsc::Sender<Frame>,
    ) -> Option<SemaphorePermit<'_>> {
        if self.free.available_permits() == 0 {
            tracing::debug!(
                request_id = ctx.id(),
                "The request waits for a free session of the draft decoder"
            );
        }
        tokio::select! {
            biased;
            _ = self.ended(ctx, output) => None,
            // The semaphore is never closed.
            permit = self.free.acquire() => permit.ok(),
        }
    }

    /// Completes when the request is at its end: the request stopped, the
    /// frontend dropped the stream and sent no stop, or the adapter stops.
    async fn ended(&self, ctx: &dyn AsyncEngineContext, output: &mpsc::Sender<Frame>) {
        tokio::select! {
            _ = ctx.stopped() => {}
            _ = ctx.killed() => {}
            _ = output.closed() => {}
            _ = self.cancel.cancelled() => {}
        }
    }

    /// Keeps the session open until the request stops, and tells the relay
    /// when "prefilled" comes. If the session fails first, this function
    /// returns the fault.
    async fn hold(
        &self,
        session: &mut Session,
        relayed: &RelayedSession,
        ctx: &dyn AsyncEngineContext,
        output: &mpsc::Sender<Frame>,
    ) -> Option<DynamoError> {
        let fault = async {
            match timeout(self.timeout, session.prefilled()).await {
                Err(_) => connection_timeout(
                    "the draft decoder did not complete the prefill of the session in time",
                ),
                Ok(Err(error)) => error,
                Ok(Ok(())) => {
                    relayed.prefilled();
                    session.fault().await
                }
            }
        };
        tokio::select! {
            biased;
            _ = self.ended(ctx, output) => None,
            error = fault => Some(error),
        }
    }

    /// Closes the session, then releases the mirror of its prompt at the
    /// draft prefill server.
    ///
    /// The mirror release goes out only after "released". Without that
    /// reply, the draft decoder can be in a transfer that uses the mirror,
    /// and a release at that time makes the transfer fail. The mirror then
    /// stays reserved until the release limit has passed after the close
    /// request. At that time the draft decoder has released the session or
    /// has stopped.
    ///
    /// `permit` is the count of the session. It becomes free when the draft
    /// decoder holds the session no more: "released" came, the session
    /// connection ended, or the release limit has passed. A request that
    /// waits for a free session then gets it. The release of the mirror does
    /// not hold the count.
    async fn close(
        &self,
        session: Session,
        draft_prefill_url: Option<&str>,
        permit: SemaphorePermit<'_>,
    ) -> Result<(), DynamoError> {
        let mirror = draft_prefill_url.zip(session.mirror_id);
        let final_at = Instant::now() + self.release_timeout;
        let released = match timeout_at(final_at, session.close()).await {
            Ok(released) => released,
            Err(_) => Err(connection_timeout(
                "the draft decoder did not release the session in time",
            )),
        };
        drop(permit);
        let Some((url, mirror_id)) = mirror else {
            return released;
        };
        match released {
            Ok(()) => self.mirrors.release(url, mirror_id).await,
            Err(error) => {
                tracing::warn!(
                    mirror = mirror_id,
                    %error,
                    "The draft decoder did not confirm the release of the session. The mirror \
                     stays reserved until the release limit has passed."
                );
                let mirrors = Arc::clone(&self.mirrors);
                let url = url.to_owned();
                let cancel = self.cancel.clone();
                tokio::spawn(async move {
                    tokio::select! {
                        _ = sleep_until(final_at) => {}
                        // The adapter stops. Its draft decoder stops with it.
                        _ = cancel.cancelled() => return,
                    }
                    match mirrors.release(&url, mirror_id).await {
                        Ok(()) => tracing::info!(
                            mirror = mirror_id,
                            "Released the mirror of a session that had no release reply"
                        ),
                        Err(error) => tracing::warn!(%error, "Late mirror release failed"),
                    }
                });
                Err(error)
            }
        }
    }
}

/// The client of the mirror release of the draft prefill servers.
struct Mirrors {
    http: reqwest::Client,
    api_key: Option<String>,
    timeout: Duration,
}

impl Mirrors {
    async fn release(&self, url: &str, mirror_id: u64) -> Result<(), DynamoError> {
        let failed = |reason: String| {
            backend_error(
                BackendError::Unknown,
                format!(
                    "the draft prefill server did not release the mirror {mirror_id}: {reason}"
                ),
            )
        };
        let mut request = self
            .http
            .post(format!("{url}/v1/lpu-mirrors/release"))
            .timeout(self.timeout)
            .json(&json!({"request_id": mirror_id}));
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        let response = request
            .send()
            .await
            .map_err(|error| failed(error.to_string()))?;
        let status = response.status();
        let reply = response.json::<Value>().await.ok();
        if status.is_success() && reply == Some(json!({"released": mirror_id})) {
            Ok(())
        } else {
            Err(failed(format!("HTTP {status}")))
        }
    }
}

/// The base URL of the draft prefill server that the frontend selected for
/// the request.
fn draft_prefill_url(request: &PreprocessedRequest) -> Option<&str> {
    request
        .extra_args
        .as_ref()?
        .get(BLOCK_KEY)?
        .get("draft_prefill_url")?
        .as_str()
}

/// The first frame of a session: the descriptor and no token.
fn first_frame(descriptor: Value) -> LLMEngineOutput {
    let block = json!({"version": BLOCK_VERSION, "descriptor": descriptor});
    LLMEngineOutput {
        disaggregated_params: Some(Box::new(json!({BLOCK_KEY: block}))),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use dynamo_backend_common::{ErrorType, FinishReason, SamplingOptions, StopConditions};
    use futures::StreamExt;
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
    use tokio::net::{TcpListener, TcpStream};

    use super::*;

    /// A fake HTTP server on a local port. It answers each request with
    /// `body` and gives the text of the request to the test.
    async fn http_server(body: &'static str) -> (u16, mpsc::UnboundedReceiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let (requests, received) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = String::new();
                let mut chunk = [0u8; 1024];
                while !is_complete(&request) {
                    let read = socket.read(&mut chunk).await.unwrap();
                    if read == 0 {
                        break;
                    }
                    request.push_str(std::str::from_utf8(&chunk[..read]).unwrap());
                }
                let reply = format!(
                    "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(reply.as_bytes()).await;
                let _ = requests.send(request);
            }
        });
        (port, received)
    }

    /// True when `request` has its head and the body that `content-length`
    /// gives.
    fn is_complete(request: &str) -> bool {
        let Some((head, sent)) = request.split_once("\r\n\r\n") else {
            return false;
        };
        let length = head
            .lines()
            .find_map(|line| {
                line.to_ascii_lowercase()
                    .strip_prefix("content-length: ")?
                    .parse()
                    .ok()
            })
            .unwrap_or(0);
        sent.len() >= length
    }

    /// Accepts the next session on the fake draft decoder and reads the line
    /// that opens it.
    async fn accept_session(
        listener: &TcpListener,
    ) -> (BufReader<OwnedReadHalf>, OwnedWriteHalf, Value) {
        let (socket, _) = listener.accept().await.unwrap();
        let (reader, writer) = socket.into_split();
        let mut reader = BufReader::new(reader);
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        (reader, writer, serde_json::from_str(&line).unwrap())
    }

    /// The options of an adapter whose draft decoder has the two local ports.
    fn options(session_port: u16, status_port: u16) -> DraftSessionOptions {
        DraftSessionOptions {
            served_model_name: "target-draft".to_string(),
            model_path: None,
            draft_decoder_host: "127.0.0.1".to_string(),
            session_port,
            status_port,
            draft_api_port: 49120,
            sessions: 24,
            session_requests: 24,
            pairing: "group-0".to_string(),
            api_key: Some("test-key".to_string()),
            pod_address: "127.0.0.1".to_string(),
            prefilled_relay_port: 0,
            cache_salt: false,
            timeout: Duration::from_secs(5),
            release_timeout: Duration::from_secs(5),
            worker: WorkerConfig {
                namespace: "test-namespace".to_string(),
                ..Default::default()
            },
        }
    }

    /// A session request for which the frontend selected the draft prefill
    /// server at `draft_prefill_url`.
    fn request(draft_prefill_url: &str) -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("target-draft".to_string())
            .token_ids(vec![5, 0, 200008])
            .sampling_options(SamplingOptions {
                temperature: Some(1.0),
                top_p: Some(0.5),
                top_k: Some(0),
                seed: Some(7),
                ..Default::default()
            })
            .stop_conditions(StopConditions {
                max_tokens: Some(9),
                ..Default::default()
            })
            .output_options(Default::default())
            .extra_args(Some(json!({
                BLOCK_KEY: {"version": 1, "draft_prefill_url": draft_prefill_url},
            })))
            .build()
            .expect("request")
    }

    /// One session from the registration to the release of the mirror.
    #[tokio::test]
    async fn session_runs_from_open_to_mirror_release() {
        let draft_decoder = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (status_port, _status) = http_server("ready\n").await;
        let (draft_prefill_port, mut releases) = http_server(r#"{"released":4097}"#).await;
        let draft_prefill_url = format!("http://127.0.0.1:{draft_prefill_port}");
        let options = options(draft_decoder.local_addr().unwrap().port(), status_port);
        let (engine, worker) = DraftSessionEngine::connect(options).await.unwrap();

        // The registration.
        assert!(worker.disaggregation_mode.is_decode());
        assert_eq!(worker.component, "backend");
        assert_eq!(worker.model_name, "");
        assert_eq!(worker.served_model_name.as_deref(), Some("target-draft"));
        let config = engine.start(0).await.unwrap();
        assert_eq!(config.model, "target-draft");
        assert_eq!(config.llm.unwrap().max_num_seqs, Some(24));
        assert_eq!(
            json!(config.runtime_data),
            json!({
                "disagg_spec_decode": {"version": 1, "pairing": "group-0", "sessions": 24},
            })
        );

        // The open and the first frame.
        let ctx = dynamo_backend_common::testing::mock_context();
        let mut stream = engine
            .generate(
                request(&draft_prefill_url),
                GenerateContext::new(ctx.clone(), None),
            )
            .await
            .unwrap();
        let (mut replies, mut session, open) = accept_session(&draft_decoder).await;
        assert_eq!(
            open,
            json!({
                "version": 2, "token_ids": [5, 0, 200008], "temperature": 1.0, "top_p": 0.5,
                "top_k": 0, "seed": 7, "max_output_tokens": 9,
                "include_mirror_id": true, "producer_url": draft_prefill_url,
            })
        );
        session
            .write_all(b"{\"ready_with_mirror\":{\"request_id\":41,\"mirror_id\":4097}}\n")
            .await
            .unwrap();
        let first = stream.next().await.unwrap().unwrap();
        // The system selected the port of the relay.
        let relay = first.disaggregated_params.as_ref().unwrap()[BLOCK_KEY]["descriptor"]
            ["prefilled_relay"]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(relay.starts_with("127.0.0.1:"), "{relay}");
        assert_eq!(
            json!(first),
            json!({
                "token_ids": [],
                "disaggregated_params": {"disagg_spec_decode": {"version": 1, "descriptor": {
                    "request_id": 41,
                    "prompt_sha256_v2":
                        "037818f731dadb78fa2ec5f43fc23d28b75a92c1cecd3efa9a1d8a15a490f7c4",
                    "prefilled_relay": relay,
                    "draft_api": "127.0.0.1:49120",
                }}},
            })
        );

        // The relay answers a target decoder only after "prefilled".
        let mut target = BufReader::new(TcpStream::connect(&relay).await.unwrap());
        target.write_all(b"{\"request_id\":41}\n").await.unwrap();
        let mut relayed = String::new();
        let early = timeout(Duration::from_millis(100), target.read_line(&mut relayed)).await;
        assert!(early.is_err(), "the relay must wait: {relayed}");
        session.write_all(b"{\"prefilled\":41}\n").await.unwrap();
        target.read_to_string(&mut relayed).await.unwrap();
        assert_eq!(relayed, "{\"prefilled\":41}\n");
        // The relay does not know the session 42: it sends no line.
        let mut unknown = TcpStream::connect(&relay).await.unwrap();
        unknown.write_all(b"{\"request_id\":42}\n").await.unwrap();
        let mut reply = String::new();
        unknown.read_to_string(&mut reply).await.unwrap();
        assert_eq!(reply, "");

        // The request stays open after "prefilled".
        let idle = timeout(Duration::from_millis(100), stream.next()).await;
        assert!(idle.is_err(), "the request must stay open: {idle:?}");

        // The stop: half-close, "released", then the release of the mirror.
        ctx.stop_generating();
        let mut rest = String::new();
        replies.read_to_string(&mut rest).await.unwrap();
        assert_eq!(rest, "", "the adapter must send nothing more");
        assert!(
            releases.try_recv().is_err(),
            "the mirror must wait for \"released\""
        );
        session.write_all(b"{\"released\":41}\n").await.unwrap();
        let release = releases.recv().await.unwrap().to_ascii_lowercase();
        assert!(
            release.starts_with("post /v1/lpu-mirrors/release http/1.1\r\n"),
            "{release}"
        );
        assert!(
            release.contains("\r\nauthorization: bearer test-key\r\n"),
            "{release}"
        );
        assert!(
            release.ends_with("\r\n\r\n{\"request_id\":4097}"),
            "{release}"
        );
        let last = stream.next().await.unwrap().unwrap();
        assert_eq!(last.finish_reason, Some(FinishReason::Cancelled));
        assert!(stream.next().await.is_none());
    }

    /// A new adapter on a fake draft decoder, and one session request to it.
    /// Returns the listener of the fake draft decoder and the stream of the
    /// request.
    async fn request_to_new_adapter(
        session_limit: Duration,
    ) -> (TcpListener, BoxStream<'static, Frame>) {
        let draft_decoder = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (status_port, _status) = http_server("ready\n").await;
        let options = DraftSessionOptions {
            timeout: session_limit,
            ..options(draft_decoder.local_addr().unwrap().port(), status_port)
        };
        let (engine, _worker) = DraftSessionEngine::connect(options).await.unwrap();
        let ctx = dynamo_backend_common::testing::mock_context();
        let stream = engine
            .generate(
                request("http://127.0.0.1:9"),
                GenerateContext::new(ctx, None),
            )
            .await
            .unwrap();
        (draft_decoder, stream)
    }

    const FULL_REFUSAL: &[u8] = b"{\"error\":\"draft session capacity is occupied\"}\n";

    /// The draft decoder has no free session for the first two tries: it
    /// refuses one, and it closes the connection of the other with no reply.
    /// The adapter tries again, and the frontend gets no refusal.
    #[tokio::test]
    async fn open_step_is_tried_again_while_the_draft_decoder_has_no_free_session() {
        let (draft_decoder, mut stream) = request_to_new_adapter(Duration::from_secs(5)).await;

        let (_replies, mut session, first_open) = accept_session(&draft_decoder).await;
        session.write_all(FULL_REFUSAL).await.unwrap();
        drop(session);
        let (replies, session, _open) = accept_session(&draft_decoder).await;
        drop((replies, session));
        let (_replies, mut session, third_open) = accept_session(&draft_decoder).await;
        // Each try sends the same request.
        assert_eq!(third_open, first_open);
        session.write_all(b"{\"ready\":41}\n").await.unwrap();

        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(
            first.disaggregated_params.unwrap()[BLOCK_KEY]["descriptor"]["request_id"],
            41
        );
    }

    /// The draft decoder refuses each try until the session limit has passed.
    /// The error of the request is then the refusal, with the class of a
    /// worker that is full.
    #[tokio::test]
    async fn open_step_fails_with_the_refusal_at_the_session_limit() {
        let (draft_decoder, mut stream) = request_to_new_adapter(Duration::from_millis(300)).await;
        tokio::spawn(async move {
            loop {
                let (_replies, mut session, _open) = accept_session(&draft_decoder).await;
                let _ = session.write_all(FULL_REFUSAL).await;
            }
        });
        let refusal = stream.next().await.unwrap().unwrap_err();
        assert_eq!(
            refusal.error_type(),
            ErrorType::Backend(BackendError::WorkerOverloaded),
            "{refusal}"
        );
        // The class goes through the wire format: the frontend reads it, and no text.
        let wire = serde_json::to_string(&refusal).unwrap();
        let received: DynamoError = serde_json::from_str(&wire).unwrap();
        assert_eq!(
            received.class(),
            dynamo_runtime::error::ErrorClass::CapacityExhausted,
            "{wire}"
        );
        assert!(stream.next().await.is_none());
    }

    /// A session fails while its request is open, and the draft decoder
    /// answers the close late. The frontend gets the fault before the close
    /// completes, and no frame after the fault.
    #[tokio::test]
    async fn session_fault_goes_to_the_frontend_before_the_close() {
        let (mut stream, _ctx, mut replies, mut session, mut releases) =
            open_session(Duration::from_secs(5), Duration::from_secs(30)).await;
        session.write_all(b"{\"prefilled\":41}\n").await.unwrap();
        // Between "prefilled" and the close, each line of the draft decoder is a fault.
        session.write_all(b"{\"prefilled\":41}\n").await.unwrap();

        let fault = timeout(Duration::from_secs(2), stream.next())
            .await
            .expect("the fault must not wait for the close")
            .unwrap()
            .unwrap_err();
        assert!(fault.to_string().contains("not expected"), "{fault}");

        // The close continues: half-close, "released", then the release of the mirror.
        let mut rest = String::new();
        replies.read_to_string(&mut rest).await.unwrap();
        assert_eq!(rest, "", "the adapter must half-close the session");
        assert!(
            releases.try_recv().is_err(),
            "the mirror must wait for \"released\""
        );
        session.write_all(b"{\"released\":41}\n").await.unwrap();
        let release = releases.recv().await.unwrap();
        assert!(release.ends_with("{\"request_id\":4097}"), "{release}");
        assert!(stream.next().await.is_none(), "the fault is the last frame");
    }

    /// Opens one session with the mirror 4097 on a new adapter. Returns the
    /// stream of the request, its context, the two sides of the session
    /// connection of the fake draft decoder, and the requests that the fake
    /// draft prefill server gets.
    async fn open_session(
        session_limit: Duration,
        release_limit: Duration,
    ) -> (
        BoxStream<'static, Frame>,
        Arc<dyn AsyncEngineContext>,
        BufReader<OwnedReadHalf>,
        OwnedWriteHalf,
        mpsc::UnboundedReceiver<String>,
    ) {
        let draft_decoder = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (status_port, _status) = http_server("ready\n").await;
        let (draft_prefill_port, releases) = http_server(r#"{"released":4097}"#).await;
        let draft_prefill_url = format!("http://127.0.0.1:{draft_prefill_port}");
        let options = DraftSessionOptions {
            timeout: session_limit,
            release_timeout: release_limit,
            ..options(draft_decoder.local_addr().unwrap().port(), status_port)
        };
        let (engine, _worker) = DraftSessionEngine::connect(options).await.unwrap();
        let ctx = dynamo_backend_common::testing::mock_context();
        let mut stream = engine
            .generate(
                request(&draft_prefill_url),
                GenerateContext::new(ctx.clone(), None),
            )
            .await
            .unwrap();
        let (replies, mut session, _open) = accept_session(&draft_decoder).await;
        session
            .write_all(b"{\"ready_with_mirror\":{\"request_id\":41,\"mirror_id\":4097}}\n")
            .await
            .unwrap();
        stream.next().await.unwrap().unwrap();
        (stream, ctx, replies, session, releases)
    }

    /// The request stops while the draft decoder prepares the session. The
    /// draft decoder answers "released" later than the session limit. The
    /// mirror release must wait for that reply.
    #[tokio::test]
    async fn mirror_release_waits_for_a_late_release_reply() {
        let session_limit = Duration::from_millis(100);
        let (mut stream, ctx, mut replies, mut session, mut releases) =
            open_session(session_limit, Duration::from_secs(30)).await;

        // No "prefilled": the draft decoder is in the prepare step.
        ctx.stop_generating();
        let mut rest = String::new();
        replies.read_to_string(&mut rest).await.unwrap();
        assert_eq!(rest, "", "the adapter must half-close the session");
        tokio::time::sleep(session_limit * 5).await;
        assert!(
            releases.try_recv().is_err(),
            "the mirror must stay while the draft decoder can use it"
        );
        assert!(
            timeout(Duration::from_millis(50), stream.next())
                .await
                .is_err(),
            "the request must stay open until the session is released"
        );

        session.write_all(b"{\"released\":41}\n").await.unwrap();
        let release = releases.recv().await.unwrap();
        assert!(release.ends_with("{\"request_id\":4097}"), "{release}");
        let last = stream.next().await.unwrap().unwrap();
        assert_eq!(last.finish_reason, Some(FinishReason::Cancelled));
    }

    /// The session connection fails after the close request, thus no
    /// "released" comes. The request fails immediately. The mirror release
    /// goes out only when the release limit has passed.
    #[tokio::test]
    async fn mirror_release_waits_for_the_release_limit_without_a_reply() {
        let release_limit = Duration::from_millis(800);
        let (mut stream, ctx, replies, session, mut releases) =
            open_session(Duration::from_secs(5), release_limit).await;

        let stopped_at = Instant::now();
        ctx.stop_generating();
        // The draft decoder closes the connection and sends no "released".
        drop((replies, session));
        let error = stream.next().await.unwrap().unwrap_err();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::Disconnected),
            "{error}"
        );
        assert!(stream.next().await.is_none());
        assert!(stopped_at.elapsed() < release_limit / 2);
        assert!(
            releases.try_recv().is_err(),
            "the mirror must stay until the release limit"
        );

        let release = releases.recv().await.unwrap();
        assert!(release.ends_with("{\"request_id\":4097}"), "{release}");
        // The close request was after the stop.
        assert!(stopped_at.elapsed() >= release_limit);
    }

    /// With the capability, the adapter publishes it and sends the cache salt
    /// of a request to the draft decoder, with the tag that the KV event
    /// parser of the router reads. Without it, the adapter refuses a request
    /// that has a cache salt and opens no session.
    #[tokio::test]
    async fn cache_salt_goes_to_the_draft_decoder_only_with_the_capability() {
        let salted = |salt: &str| {
            let mut request = request("http://127.0.0.1:9");
            request.routing_mut().cache_namespace = Some(salt.to_string());
            request
        };
        let draft_decoder = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (status_port, _status) = http_server("ready\n").await;
        let session_port = draft_decoder.local_addr().unwrap().port();

        let with_capability = DraftSessionOptions {
            cache_salt: true,
            ..options(session_port, status_port)
        };
        let (engine, _worker) = DraftSessionEngine::connect(with_capability).await.unwrap();
        let config = engine.start(0).await.unwrap();
        assert_eq!(
            config.runtime_data[BLOCK_KEY],
            json!({"version": 1, "pairing": "group-0", "sessions": 24, "cache_salt": true})
        );
        // Two salts with the same tokens: two different open frames.
        let mut opens = Vec::new();
        for salt in ["tenant-a", "tenant-b"] {
            let ctx = dynamo_backend_common::testing::mock_context();
            let _stream = engine
                .generate(salted(salt), GenerateContext::new(ctx.clone(), None))
                .await
                .unwrap();
            let (_replies, _session, open) = accept_session(&draft_decoder).await;
            assert_eq!(
                open["cache_salt"],
                json!(format!("dynamo-cache-salt:{salt}"))
            );
            opens.push(open);
            ctx.stop_generating();
        }
        assert_eq!(opens[0]["token_ids"], opens[1]["token_ids"]);
        assert_ne!(opens[0], opens[1]);

        let (engine, _worker) = DraftSessionEngine::connect(options(session_port, status_port))
            .await
            .unwrap();
        let config = engine.start(0).await.unwrap();
        assert_eq!(config.runtime_data[BLOCK_KEY].get("cache_salt"), None);
        let ctx = dynamo_backend_common::testing::mock_context();
        let mut stream = engine
            .generate(salted("tenant-a"), GenerateContext::new(ctx, None))
            .await
            .unwrap();
        let error = stream.next().await.unwrap().unwrap_err();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument),
            "{error}"
        );
        assert!(error.to_string().contains("cache salt"), "{error}");
        let no_session = timeout(Duration::from_millis(100), draft_decoder.accept()).await;
        assert!(no_session.is_err(), "the adapter must open no session");
    }

    /// A fake draft decoder with a session limit. As the real one, it counts
    /// a session from its connection until the release, refuses a connection
    /// that comes while all sessions are open, and answers "released" only
    /// some time after the half-close.
    struct LimitedDecoder {
        port: u16,
        /// The seed of each session that opened, in the order of arrival.
        opened: mpsc::UnboundedReceiver<i64>,
        /// The number of connections that the draft decoder refused.
        refused: Arc<AtomicUsize>,
        /// The largest number of sessions that were open at one time.
        most_open: Arc<AtomicUsize>,
    }

    impl LimitedDecoder {
        async fn start(sessions: usize, release_delay: Duration) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let (opens, opened) = mpsc::unbounded_channel();
            let refused = Arc::new(AtomicUsize::new(0));
            let most_open = Arc::new(AtomicUsize::new(0));
            let (refusals, most) = (refused.clone(), most_open.clone());
            tokio::spawn(async move {
                let open = Arc::new(AtomicUsize::new(0));
                let mut request_id = 0;
                loop {
                    let (socket, _) = listener.accept().await.unwrap();
                    let (reader, mut writer) = socket.into_split();
                    let mut reader = BufReader::new(reader);
                    let mut line = String::new();
                    if open.load(Ordering::SeqCst) >= sessions {
                        refusals.fetch_add(1, Ordering::SeqCst);
                        // Read the request first: the refusal then gets to
                        // the adapter without a connection reset.
                        let _ = reader.read_line(&mut line).await;
                        let refusal = b"{\"error\":\"draft session capacity is occupied\"}\n";
                        let _ = writer.write_all(refusal).await;
                        continue;
                    }
                    most.fetch_max(open.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                    request_id += 1;
                    let (open, opens) = (open.clone(), opens.clone());
                    tokio::spawn(async move {
                        reader.read_line(&mut line).await.unwrap();
                        let request: Value = serde_json::from_str(&line).unwrap();
                        let _ = opens.send(request["seed"].as_i64().unwrap());
                        let ready = format!("{{\"ready\":{request_id}}}\n");
                        writer.write_all(ready.as_bytes()).await.unwrap();
                        // The half-close of the adapter ends the session.
                        let mut rest = String::new();
                        reader.read_to_string(&mut rest).await.unwrap();
                        assert_eq!(rest, "", "the adapter must send nothing more");
                        tokio::time::sleep(release_delay).await;
                        // The session is free before the reply goes out.
                        open.fetch_sub(1, Ordering::SeqCst);
                        let released = format!("{{\"released\":{request_id}}}\n");
                        let _ = writer.write_all(released.as_bytes()).await;
                    });
                }
            });
            Self {
                port,
                opened,
                refused,
                most_open,
            }
        }

        /// The seeds of the sessions that opened until now, in the order of
        /// arrival.
        fn opened(&mut self) -> Vec<i64> {
            std::iter::from_fn(|| self.opened.try_recv().ok()).collect()
        }
    }

    /// A session request with this seed. It names no draft prefill server,
    /// thus its session has no mirror.
    fn session_request(seed: i64) -> PreprocessedRequest {
        let mut request = request("unused");
        request.extra_args = None;
        request.sampling_options.seed = Some(seed);
        request
    }

    /// An adapter of a draft decoder that has `sessions` sessions and the
    /// session port `session_port`.
    async fn adapter(
        sessions: u32,
        session_port: u16,
        release_limit: Duration,
    ) -> DraftSessionEngine {
        let (status_port, _status) = http_server("ready\n").await;
        let options = DraftSessionOptions {
            sessions,
            release_timeout: release_limit,
            ..options(session_port, status_port)
        };
        let (engine, _worker) = DraftSessionEngine::connect(options).await.unwrap();
        engine
    }

    /// Sends `requests` session requests at the same time to an adapter whose
    /// draft decoder has `sessions` sessions and releases a session late. Each
    /// request must get a session. It keeps the session for a short time,
    /// then stops, as the frontend stops it at the end of the decode stream.
    /// Returns the draft decoder.
    async fn run_over_the_limit(sessions: u32, requests: i64) -> LimitedDecoder {
        let decoder = LimitedDecoder::start(sessions as usize, Duration::from_millis(40)).await;
        let engine = adapter(sessions, decoder.port, Duration::from_secs(5)).await;
        let mut clients = Vec::new();
        for seed in 0..requests {
            let ctx = dynamo_backend_common::testing::mock_context();
            let mut stream = engine
                .generate(
                    session_request(seed),
                    GenerateContext::new(ctx.clone(), None),
                )
                .await
                .unwrap();
            clients.push(async move {
                let first = stream.next().await.unwrap();
                let first = first.unwrap_or_else(|error| panic!("request {seed}: {error}"));
                assert!(first.disaggregated_params.is_some(), "request {seed}");
                tokio::time::sleep(Duration::from_millis(10)).await;
                ctx.stop_generating();
                let last = stream.next().await.unwrap().unwrap();
                assert_eq!(last.finish_reason, Some(FinishReason::Cancelled));
                assert!(stream.next().await.is_none());
            });
        }
        timeout(Duration::from_secs(20), futures::future::join_all(clients))
            .await
            .expect("each request must complete");
        decoder
    }

    /// More requests than the draft decoder has sessions, and a draft decoder
    /// that releases a session only some time after the stop. Each request
    /// must wait for a session that is free: no request goes to a draft
    /// decoder that is full, and each request completes.
    #[tokio::test]
    async fn requests_over_the_session_limit_wait_for_a_released_session() {
        let mut decoder = run_over_the_limit(3, 12).await;
        assert_eq!(
            decoder.refused.load(Ordering::SeqCst),
            0,
            "no request must go to a draft decoder that is full"
        );
        assert_eq!(decoder.most_open.load(Ordering::SeqCst), 3);
        let mut opened = decoder.opened();
        // The requests get the sessions in the order of arrival. Only the
        // requests that connect at the same time can change places: when a
        // session opens, no more than two earlier requests are not open.
        for (position, seed) in opened.iter().enumerate() {
            assert!(*seed <= position as i64 + 2, "{opened:?}");
        }
        opened.sort_unstable();
        assert_eq!(opened, (0..12).collect::<Vec<_>>());
    }

    /// The adapter publishes the number of session requests that it accepts,
    /// which can be larger than the number of sessions of the draft decoder.
    /// A smaller number is an error: the frontend would then never use some
    /// sessions.
    #[tokio::test]
    async fn adapter_publishes_the_number_of_session_requests() {
        let draft_decoder = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (status_port, _status) = http_server("ready\n").await;
        let port = draft_decoder.local_addr().unwrap().port();
        let larger = DraftSessionOptions {
            session_requests: 36,
            ..options(port, status_port)
        };
        let (engine, _worker) = DraftSessionEngine::connect(larger).await.unwrap();
        let config = engine.start(0).await.unwrap();
        assert_eq!(config.llm.unwrap().max_num_seqs, Some(36));
        assert_eq!(
            json!(config.runtime_data),
            json!({
                "disagg_spec_decode": {"version": 1, "pairing": "group-0", "sessions": 36},
            })
        );

        let smaller = DraftSessionOptions {
            session_requests: 23,
            ..options(port, status_port)
        };
        assert!(DraftSessionEngine::connect(smaller).await.is_err());
    }

    /// With one session, the requests get the session in the order of their
    /// arrival: no request waits behind a later one.
    #[tokio::test]
    async fn waiting_requests_get_a_session_in_the_order_of_arrival() {
        let mut decoder = run_over_the_limit(1, 6).await;
        assert_eq!(decoder.refused.load(Ordering::SeqCst), 0);
        assert_eq!(decoder.most_open.load(Ordering::SeqCst), 1);
        assert_eq!(decoder.opened(), (0..6).collect::<Vec<_>>());
    }

    /// A request that stops while it waits for a free session opens no
    /// session, and its count is not lost: a subsequent request gets the
    /// session when the draft decoder released it.
    #[tokio::test]
    async fn waiting_request_that_stops_opens_no_session() {
        let mut decoder = LimitedDecoder::start(1, Duration::from_millis(40)).await;
        let engine = adapter(1, decoder.port, Duration::from_secs(5)).await;
        let send = |seed| {
            let ctx = dynamo_backend_common::testing::mock_context();
            let request = session_request(seed);
            let engine = &engine;
            async move {
                let stream = engine.generate(request, GenerateContext::new(ctx.clone(), None));
                (stream.await.unwrap(), ctx)
            }
        };

        let (mut first, first_ctx) = send(0).await;
        first.next().await.unwrap().unwrap();
        // The second request waits: the one session is open.
        let (mut second, second_ctx) = send(1).await;
        let early = timeout(Duration::from_millis(100), second.next()).await;
        assert!(early.is_err(), "the request must wait: {early:?}");
        second_ctx.stop_generating();
        let last = second.next().await.unwrap().unwrap();
        assert_eq!(last.finish_reason, Some(FinishReason::Cancelled));
        assert!(second.next().await.is_none());

        // The third request waits behind the first one, then gets the session.
        let (mut third, _third_ctx) = send(2).await;
        first_ctx.stop_generating();
        let last = first.next().await.unwrap().unwrap();
        assert_eq!(last.finish_reason, Some(FinishReason::Cancelled));
        third.next().await.unwrap().unwrap();
        assert_eq!(decoder.opened(), [0, 2]);
        assert_eq!(decoder.refused.load(Ordering::SeqCst), 0);
    }

    /// A session that gets no "released" keeps its count only while the draft
    /// decoder can hold the session. When the session connection ends, the
    /// count is free immediately. When the draft decoder sends no reply, the
    /// count is free when the release limit has passed.
    #[tokio::test]
    async fn session_count_becomes_free_without_a_release_reply() {
        let release_limit = Duration::from_millis(600);
        let draft_decoder = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let engine = adapter(1, draft_decoder.local_addr().unwrap().port(), release_limit).await;
        let send = |seed| {
            let ctx = dynamo_backend_common::testing::mock_context();
            let request = session_request(seed);
            let engine = &engine;
            async move {
                let stream = engine.generate(request, GenerateContext::new(ctx.clone(), None));
                (stream.await.unwrap(), ctx)
            }
        };

        // The draft decoder closes the connection of the first session.
        let (mut first, first_ctx) = send(0).await;
        let (replies, mut session, _open) = accept_session(&draft_decoder).await;
        session.write_all(b"{\"ready\":41}\n").await.unwrap();
        first.next().await.unwrap().unwrap();
        let (mut second, second_ctx) = send(1).await;
        let early = timeout(Duration::from_millis(100), draft_decoder.accept()).await;
        assert!(early.is_err(), "the second request must wait");
        first_ctx.stop_generating();
        drop((replies, session));
        first.next().await.unwrap().unwrap_err();
        let (replies, mut session, open) =
            timeout(release_limit / 2, accept_session(&draft_decoder))
                .await
                .expect("the count must be free when the connection ends");
        assert_eq!(open["seed"], json!(1));
        session.write_all(b"{\"ready\":42}\n").await.unwrap();
        second.next().await.unwrap().unwrap();

        // The draft decoder sends no reply for the second session.
        let (mut third, _third_ctx) = send(2).await;
        let stopped_at = Instant::now();
        second_ctx.stop_generating();
        let early = timeout(release_limit / 2, draft_decoder.accept()).await;
        assert!(early.is_err(), "the third request must wait for the limit");
        let (_replies, mut later, open) = accept_session(&draft_decoder).await;
        assert!(stopped_at.elapsed() >= release_limit);
        assert_eq!(open["seed"], json!(2));
        later.write_all(b"{\"ready\":43}\n").await.unwrap();
        third.next().await.unwrap().unwrap();
        second.next().await.unwrap().unwrap_err();
        drop((replies, session));
    }

    /// A draft decoder that is not rank 0 answers `rank`. The adapter then
    /// does not register.
    #[tokio::test]
    async fn adapter_does_not_register_with_a_draft_decoder_of_a_different_rank() {
        let (status_port, mut status) = http_server("rank\n").await;
        let connect = DraftSessionEngine::connect(options(9, status_port));
        tokio::pin!(connect);
        // Wait for the status request first: its time depends on the load of
        // the test host.
        let request = tokio::select! {
            _ = &mut connect => panic!("the adapter must not register"),
            request = status.recv() => request.unwrap().to_ascii_lowercase(),
        };
        assert!(request.starts_with("get /readyz http/1.1\r\n"), "{request}");
        let registered = timeout(Duration::from_millis(500), connect).await;
        assert!(registered.is_err(), "the adapter must not register");
        // The adapter does not ask again.
        assert!(status.try_recv().is_err());
    }
}
