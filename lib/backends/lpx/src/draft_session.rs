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
//! find the session on the draft decoder. A draft prefill server computes the
//! draft state of the prompt and keeps a mirror of the prompt for the session.
//! The adapter releases the mirror when the session is gone.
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
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;
use tracing::Instrument as _;

use crate::prefilled_relay::{PrefilledRelay, RelayedSession};
use crate::quasar::{Prompt, Quasar, Session};

/// The key of the speculative decoding block in a model card, in the
/// `extra_args` of a request, and in the first frame of the adapter.
pub(crate) const BLOCK_KEY: &str = "disagg_spec_decode";
/// The version of the block.
pub(crate) const BLOCK_VERSION: u32 = 1;
/// The key of the model role in a model card.
pub(crate) const MODEL_ROLE_KEY: &str = "model_role";
/// The role of a worker of the draft model.
pub(crate) const DRAFT_ROLE: &str = "draft";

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
    /// The URLs of the draft prefill servers, in the producer order of the
    /// draft decoder.
    pub draft_prefill_urls: Vec<String>,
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
    /// The limit of each wait for the draft decoder or for a draft prefill
    /// server.
    pub timeout: Duration,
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

        let block = json!({
            "version": BLOCK_VERSION,
            "pairing": options.pairing,
            "sessions": options.sessions,
        });
        let engine_config = EngineConfig {
            model: name.clone(),
            served_model_name: Some(name.clone()),
            runtime_data: HashMap::from([
                (MODEL_ROLE_KEY.to_string(), json!(DRAFT_ROLE)),
                (BLOCK_KEY.to_string(), block),
            ]),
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
            http,
            draft_prefill_urls: options
                .draft_prefill_urls
                .iter()
                .map(|url| url.trim_end_matches('/').to_owned())
                .collect(),
            api_key: options.api_key,
            timeout: options.timeout,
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
    http: reqwest::Client,
    draft_prefill_urls: Vec<String>,
    api_key: Option<String>,
    timeout: Duration,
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
        let producer_index = producer_index(request);
        let draft_prefill_url = producer_index
            .map(|index| {
                self.draft_prefill_urls.get(index as usize).ok_or_else(|| {
                    invalid_argument(format!("no draft prefill server has the index {index}"))
                })
            })
            .transpose()?;

        let open = async {
            let socket = self.quasar.connect().await?;
            Session::open(socket, &prompt, producer_index).await
        };
        let mut session = timeout(self.timeout, open).await.map_err(|_| {
            connection_timeout("the draft decoder did not open the session in time")
        })??;
        tracing::debug!(
            request_id = ctx.id(),
            session = session.request_id,
            mirror = session.mirror_id,
            producer_index,
            "Draft session is open"
        );

        // The relay must know the session before a target decoder has the
        // descriptor.
        let relayed = self.relay.session(session.request_id);
        let descriptor = json!({
            "request_id": session.request_id,
            "prompt_sha256": prompt.sha256(),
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
    async fn close(
        &self,
        session: Session,
        draft_prefill_url: Option<&String>,
    ) -> Result<(), DynamoError> {
        let mirror_id = session.mirror_id;
        let released = match timeout(self.timeout, session.close()).await {
            Ok(released) => released,
            Err(_) => Err(connection_timeout(
                "the draft decoder did not release the session in time",
            )),
        };
        // The mirror uses memory of the draft prefill server, thus release it
        // also when the session failed.
        let mirror = match (draft_prefill_url, mirror_id) {
            (Some(url), Some(mirror_id)) => self.release_mirror(url, mirror_id).await,
            _ => Ok(()),
        };
        released.and(mirror)
    }

    async fn release_mirror(&self, url: &str, mirror_id: u64) -> Result<(), DynamoError> {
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

/// The draft prefill server that the frontend selected for the request.
fn producer_index(request: &PreprocessedRequest) -> Option<u32> {
    let index = request
        .extra_args
        .as_ref()?
        .get(BLOCK_KEY)?
        .get("producer_index")?
        .as_u64()?;
    u32::try_from(index).ok()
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
            draft_prefill_urls: Vec::new(),
            api_key: Some("test-key".to_string()),
            pod_address: "127.0.0.1".to_string(),
            prefilled_relay_port: 0,
            timeout: Duration::from_secs(5),
            worker: WorkerConfig {
                namespace: "test-namespace".to_string(),
                ..Default::default()
            },
        }
    }

    fn request() -> PreprocessedRequest {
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
            .extra_args(Some(
                json!({BLOCK_KEY: {"version": 1, "producer_index": 1}}),
            ))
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
        let options = DraftSessionOptions {
            draft_prefill_urls: vec![
                "http://127.0.0.1:9".to_string(),
                format!("http://127.0.0.1:{draft_prefill_port}/"),
            ],
            ..options(quasar.local_addr().unwrap().port(), status_port)
        };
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
                "model_role": "draft",
                "disagg_spec_decode": {"version": 1, "pairing": "group-0", "sessions": 24},
            })
        );

        // The open and the first frame.
        let ctx = dynamo_backend_common::testing::mock_context();
        let mut stream = engine
            .generate(request(), GenerateContext::new(ctx.clone(), None))
            .await
            .unwrap();
        let (mut replies, mut session, open) = accept_session(&quasar).await;
        assert_eq!(
            open,
            json!({
                "version": 2, "token_ids": [5, 0, 200008], "temperature": 1.0, "top_p": 0.5,
                "top_k": 0, "seed": 7, "max_output_tokens": 9,
                "include_mirror_id": true, "producer_index": 1,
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
                    "prompt_sha256":
                        "9030b73c19c7f5352d399b7d5ce7586c56a4fe7d3d1061ec9686fa45cec85935",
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
            .generate(request(), GenerateContext::new(ctx, None))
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
