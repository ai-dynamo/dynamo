// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The session adapter of a draft decoder in disaggregated speculative
//! decoding.
//!
//! In disaggregated speculative decoding, a target decoder gets its draft
//! tokens from a draft decoder, which is a Quasar on LPUs. The two exchange
//! the tokens directly. Dynamo owns the session between them: for each client
//! request, the frontend sends one request to [`DraftSessionEngine`], and that
//! request is the session.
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
    AsyncEngineContext, BackendError, DisaggregationMode, DynamoError, EngineConfig,
    GenerateContext, LLMEngine, LLMEngineOutput, LlmRegistration, PreprocessedRequest,
    WorkerConfig,
};
use dynamo_runtime::metrics::prometheus_names::labels;
use futures::stream::BoxStream;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio::time::{Instant, sleep_until, timeout, timeout_at};
use tokio_util::sync::CancellationToken;
use tracing::Instrument as _;

use crate::prefilled_relay::{PrefilledRelay, RelayedSession};
use crate::quasar::{Prompt, Quasar, Session};

/// The key of the speculative decoding block in a model card, in the
/// `extra_args` of a request, and in the first frame of the adapter.
pub(crate) const BLOCK_KEY: &str = "disagg_spec_decode";
/// The version of the block.
pub(crate) const BLOCK_VERSION: u32 = 1;
/// The key in the block of the card of an adapter: the draft side keeps the
/// prefix caches of two cache salts apart.
const CACHE_SALT_KEY: &str = "cache_salt";

type Frame = Result<LLMEngineOutput, DynamoError>;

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
    pub quasar_host: String,
    /// The session port of the draft decoder.
    pub session_port: u16,
    /// The status port of the draft decoder.
    pub status_port: u16,
    /// The DraftAPI port of the draft decoder. With `pod_address`, it is
    /// `draft_api` in the session descriptor.
    pub draft_api_port: u16,
    /// The number of sessions that the draft decoder can have open at one
    /// time. The adapter publishes it; the frontend sends no more requests
    /// than this.
    pub sessions: u32,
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
        // The draft decoder and the draft prefill servers are peers in the
        // cluster, thus a proxy from the environment does not apply.
        let http = reqwest::Client::builder()
            .no_proxy()
            .build()
            .map_err(|error| {
                invalid_argument(format!("could not configure the HTTP client: {error}"))
            })?;
        let cancel = CancellationToken::new();
        let relay =
            PrefilledRelay::bind(pod_address, options.prefilled_relay_port, cancel.clone()).await?;
        let draft_api = format!("{pod_address}:{}", options.draft_api_port);
        let quasar = Quasar::new(
            options.quasar_host,
            options.session_port,
            options.status_port,
            http.clone(),
        );
        if !quasar.wait_ready().await {
            tracing::error!(
                "The draft decoder in this Pod is not rank 0, thus the rank of the adapter is \
                 wrong. The adapter does not register."
            );
            return std::future::pending().await;
        }

        let mut block = json!({
            "version": BLOCK_VERSION,
            "pairing": options.pairing,
            "sessions": options.sessions,
        });
        if options.cache_salt {
            block[CACHE_SALT_KEY] = json!(true);
        }
        let engine_config = EngineConfig {
            model: name.clone(),
            served_model_name: Some(name.clone()),
            runtime_data: HashMap::from([(BLOCK_KEY.to_string(), block)]),
            llm: Some(LlmRegistration {
                max_num_seqs: Some(u64::from(options.sessions)),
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
            quasar,
            draft_api,
            mirrors: Arc::new(Mirrors {
                http,
                api_key: options.api_key,
                timeout: options.timeout,
            }),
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
    quasar: Quasar,
    /// `<address>:<port>` of the DraftAPI listener of the draft decoder.
    draft_api: String,
    mirrors: Arc<Mirrors>,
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
            Ok(()) => Ok(LLMEngineOutput::cancelled()),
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
    ) -> Result<(), DynamoError> {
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

        let open = async {
            let socket = self.quasar.connect().await?;
            Session::open(socket, &prompt, draft_prefill_url, cache_salt).await
        };
        let mut session = timeout(self.timeout, open).await.map_err(|_| {
            connection_timeout("the draft decoder did not open the session in time")
        })??;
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
        let closed = self.close(session, draft_prefill_url).await;
        tracing::debug!(request_id = ctx.id(), "Draft session is closed");
        match fault {
            Some(error) => Err(error),
            None => closed,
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
            _ = ctx.stopped() => None,
            _ = ctx.killed() => None,
            // The frontend dropped the stream and sent no stop.
            _ = output.closed() => None,
            _ = self.cancel.cancelled() => None,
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
    async fn close(
        &self,
        session: Session,
        draft_prefill_url: Option<&str>,
    ) -> Result<(), DynamoError> {
        let mirror = draft_prefill_url.zip(session.mirror_id);
        let final_at = Instant::now() + self.release_timeout;
        let released = match timeout_at(final_at, session.close()).await {
            Ok(released) => released,
            Err(_) => Err(connection_timeout(
                "the draft decoder did not release the session in time",
            )),
        };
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
            quasar_host: "127.0.0.1".to_string(),
            session_port,
            status_port,
            draft_api_port: 49120,
            sessions: 24,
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

    /// One session from the registration to the release of the mirror, then
    /// the refusal of a session by a draft decoder that is full.
    #[tokio::test]
    async fn session_runs_from_open_to_mirror_release() {
        let quasar = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (status_port, _status) = http_server("ready\n").await;
        let (draft_prefill_port, mut releases) = http_server(r#"{"released":4097}"#).await;
        let draft_prefill_url = format!("http://127.0.0.1:{draft_prefill_port}");
        let options = options(quasar.local_addr().unwrap().port(), status_port);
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
        let (mut replies, mut session, open) = accept_session(&quasar).await;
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

        // A draft decoder that is full refuses the session.
        let ctx = dynamo_backend_common::testing::mock_context();
        let mut stream = engine
            .generate(request(&draft_prefill_url), GenerateContext::new(ctx, None))
            .await
            .unwrap();
        let (_replies, mut session, _open) = accept_session(&quasar).await;
        session
            .write_all(b"{\"error\":\"draft session capacity is occupied\"}\n")
            .await
            .unwrap();
        let refusal = stream.next().await.unwrap().unwrap_err();
        assert_eq!(
            refusal.error_type(),
            ErrorType::Backend(BackendError::WorkerOverloaded),
            "{refusal}"
        );
        assert!(stream.next().await.is_none());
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
        let quasar = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (status_port, _status) = http_server("ready\n").await;
        let (draft_prefill_port, releases) = http_server(r#"{"released":4097}"#).await;
        let draft_prefill_url = format!("http://127.0.0.1:{draft_prefill_port}");
        let options = DraftSessionOptions {
            timeout: session_limit,
            release_timeout: release_limit,
            ..options(quasar.local_addr().unwrap().port(), status_port)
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
        let (replies, mut session, _open) = accept_session(&quasar).await;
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
    /// of a request to the draft decoder. Without it, the adapter refuses a
    /// request that has a cache salt and opens no session.
    #[tokio::test]
    async fn cache_salt_goes_to_the_draft_decoder_only_with_the_capability() {
        let salted = |salt: &str| {
            let mut request = request("http://127.0.0.1:9");
            request.routing_mut().cache_namespace = Some(salt.to_string());
            request
        };
        let quasar = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (status_port, _status) = http_server("ready\n").await;
        let session_port = quasar.local_addr().unwrap().port();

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
            let (_replies, _session, open) = accept_session(&quasar).await;
            assert_eq!(open["cache_salt"], json!(salt));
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
        let no_session = timeout(Duration::from_millis(100), quasar.accept()).await;
        assert!(no_session.is_err(), "the adapter must open no session");
    }

    /// A draft decoder that is not rank 0 answers `rank`. The adapter then
    /// does not register.
    #[tokio::test]
    async fn adapter_does_not_register_with_a_draft_decoder_of_a_different_rank() {
        let (status_port, mut status) = http_server("rank\n").await;
        let connect = DraftSessionEngine::connect(options(9, status_port));
        let registered = timeout(Duration::from_millis(500), connect).await;
        assert!(registered.is_err(), "the adapter must not register");
        let request = status.recv().await.unwrap().to_ascii_lowercase();
        assert!(request.starts_with("get /readyz http/1.1\r\n"), "{request}");
        // The adapter does not ask again.
        assert!(status.try_recv().is_err());
    }
}
