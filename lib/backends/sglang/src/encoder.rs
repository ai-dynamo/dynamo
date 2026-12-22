// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Dynamo encode worker for SGLang's native HTTP encoder, and the
//! encoder result its language workers forward to SGLang.
//!
//! The encode worker sends the encoder one `/encode` request per modality,
//! under request IDs `{rid}_local_part_{index}`. The rid is the encode's own,
//! the Dynamo request ID plus a random suffix: SGLang and its encoder tell
//! two requests apart by ID only, and a retry of a request encodes again.
//! `/encode` answers only after the embedding reached a language worker, so
//! the encode terminal is yielded while those requests are still open. The
//! language worker then runs the generation under that rid, and SGLang
//! registers its receive address with the encoder under it.
//!
//! Dynamo's encoder router releases an encode whose request never reached a
//! language worker. The release closes this worker's open `/encode` requests.
//! SGLang's encoder has no cancel request, so the release does not revoke
//! the encode there: the encoder keeps the embedding until its own send
//! timeout (`SGLANG_ENCODER_SEND_TIMEOUT`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::time::Duration;

use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig, HttpEndpoint};
use dynamo_backend_common::{
    BackendError, DynamoError, EngineConfig, ErrorType, FinishReason, GenerateContext,
    LLMEngineOutput, PreprocessedRequest,
};
use dynamo_frontend_protocols::worker::preprocessor::{
    ENCODER_RESULT_RELEASE_SUPPORTED, REQUIRES_ENCODER_RESULT,
};
use dynamo_model_card::media_config::MediaFetcher;
use dynamo_preprocessor::media::MediaFetcherPolicy;
use futures::stream::BoxStream;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::oneshot;
use tokio::task::AbortHandle;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

use crate::client;
use crate::listeners::dispatch_rid;
use crate::native_http::{self, NativeHttp};
use crate::protocol;

/// How long an encode may fail before its terminal is yielded. Covers an
/// unreachable encoder and a request the encoder refuses before it starts to
/// encode. A later failure, such as media it cannot download, is only logged.
const ENCODE_FAILURE_GRACE: Duration = Duration::from_millis(200);

/// Above the native encoder's own 180 s limit, so its error arrives first.
const ENCODE_TIMEOUT: Duration = Duration::from_secs(200);

/// `/health` runs a dummy encode on an idle encoder, so it is polled less
/// often than a language worker's metadata RPC.
const HEALTH_POLL_INTERVAL: Duration = Duration::from_secs(5);

/// Above the 30 s the native encoder gives that dummy encode, so its own
/// answer arrives first.
const HEALTH_POLL_TIMEOUT: Duration = Duration::from_secs(35);

/// Mark a `--route-to-encoder` language worker as unable to encode media
/// itself: SGLang then takes media only through an encoder.
pub(crate) fn require_encoder_result(config: &mut EngineConfig) {
    config
        .runtime_data
        .insert(REQUIRES_ENCODER_RESULT.into(), true.into());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Modality {
    Image,
    Video,
    Audio,
}

impl Modality {
    /// The order in which a request's parts are numbered.
    const ALL: [Self; 3] = [Self::Image, Self::Video, Self::Audio];

    fn media_key(self) -> &'static str {
        match self {
            Self::Image => "image_url",
            Self::Video => "video_url",
            Self::Audio => "audio_url",
        }
    }

    /// The native encoder's `modality` value.
    fn native(self) -> &'static str {
        match self {
            Self::Image => "IMAGE",
            Self::Video => "VIDEO",
            Self::Audio => "AUDIO",
        }
    }
}

/// One modality of a request: one native encode request.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Part {
    modality: Modality,
    items: usize,
}

/// The encode terminal's `encoder_result`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Descriptor {
    /// Where the language worker reaches the encoder, as `http://host:port`.
    encoder_url: String,
    /// The request the parts were encoded for.
    request_id: String,
    /// This encode's own suffix. The parts were encoded under the rid these
    /// two make ([`dispatch_rid`]), which SGLang must get as `rid`. A retry
    /// encodes again under another, and the release of the first must not
    /// close the second.
    token: u32,
    /// In part-index order.
    parts: Vec<Part>,
}

impl Descriptor {
    fn parse(result: &Value) -> Result<Self, DynamoError> {
        let descriptor = Self::deserialize(result)
            .map_err(|e| client::invalid_argument(format!("invalid SGLang encoder_result: {e}")))?;
        let mut seen = [false; 3];
        let distinct = descriptor.parts.iter().all(|part| {
            part.items > 0 && !std::mem::replace(&mut seen[part.modality as usize], true)
        });
        if !distinct
            || descriptor.parts.is_empty()
            || descriptor.request_id.is_empty()
            || !descriptor.encoder_url.starts_with("http://")
        {
            return Err(client::invalid_request(
                "invalid SGLang encoder_result request, encoder, or parts",
            ));
        }
        Ok(descriptor)
    }

    /// Item counts as `[images, videos, audios]`.
    fn counts(&self) -> [usize; 3] {
        let mut counts = [0; 3];
        for part in &self.parts {
            counts[part.modality as usize] = part.items;
        }
        counts
    }
}

/// SGLang's `encoder_handoff` for the encoder result of a request.
pub(crate) fn handoff(result: &Value) -> Result<Value, DynamoError> {
    let descriptor = Descriptor::parse(result)?;
    Ok(serde_json::json!({
        "encoder_url": descriptor.encoder_url,
        "parts": descriptor.parts,
    }))
}

/// Count original source items as `[images, videos, audios]`. Each source
/// list preserves its own placeholder order.
fn media_counts(request: &PreprocessedRequest) -> Result<[usize; 3], DynamoError> {
    let Some(media) = &request.multi_modal_data else {
        return Ok([0; 3]);
    };
    if media.iter().any(|(key, items)| {
        !Modality::ALL.iter().any(|m| m.media_key() == key.as_str()) && !items.is_empty()
    }) {
        return Err(client::invalid_request(
            "SGLang encoders require image, video, or audio URLs",
        ));
    }
    Ok(Modality::ALL.map(|m| media.get(m.media_key()).map_or(0, Vec::len)))
}

/// Check what a language worker received for `request_id`, and return the
/// rid suffix of its encode when it has one. `required` is
/// `--route-to-encoder`: SGLang then takes media only through an encoder.
pub(crate) fn validate_consumer(
    request: &PreprocessedRequest,
    request_id: &str,
    required: bool,
) -> Result<Option<u32>, DynamoError> {
    if let Some(result) = &request.encoder_result {
        if !required {
            return Err(client::invalid_request(
                "this SGLang worker consumes encoder_result only with --route-to-encoder",
            ));
        }
        let descriptor = Descriptor::parse(result)?;
        if descriptor.request_id != request_id {
            return Err(client::invalid_request(
                "encoder_result was produced for another request",
            ));
        }
        // SGLang counts placeholders in the token IDs. When Dynamo retains
        // the sources, also check each modality's count.
        if request.multi_modal_data.is_some() && media_counts(request)? != descriptor.counts() {
            return Err(client::invalid_request(
                "encoder_result does not match the request's media counts",
            ));
        }
        return Ok(Some(descriptor.token));
    } else if required
        && (request
            .multi_modal_data
            .iter()
            .flat_map(|m| m.values())
            .any(|v| !v.is_empty())
            || request
                .extra_args
                .as_ref()
                .and_then(|v| v.get(crate::generate_format::PAYLOAD_KEY))
                .is_some_and(|body| {
                    ["image_data", "video_data", "audio_data"]
                        .iter()
                        .any(|key| {
                            body.get(*key).is_some_and(|v| {
                                !v.is_null() && v.as_array().is_none_or(|v| !v.is_empty())
                            })
                        })
                }))
    {
        // A caller that bypasses the encoder router still needs a result.
        media_counts(request)?;
        for source in request
            .multi_modal_data
            .iter()
            .flat_map(|m| m.values())
            .flatten()
        {
            protocol::media_source(source)?;
        }
        // Unavailable lets migration retry through the encoder router; the reason
        // keeps PushRouter from quarantining this healthy worker.
        return Err(DynamoError::encoder_result_missing(
            "multimodal request requires a successful Dynamo encoder_result",
        ));
    }
    Ok(None)
}

/// Fixed client text for a media URL the policy refuses; the policy's own
/// text, which can name the host, goes only to the log.
pub(crate) const MEDIA_POLICY_REFUSAL: &str = "the media URL is not allowed by this deployment's media policy; send the media inline as a data: URL";

/// The media policy from the environment (`DYN_MM_*`), read once, so that a
/// malformed setting is logged once rather than on every encode.
pub(crate) static MEDIA_POLICY: LazyLock<MediaFetcher> = LazyLock::new(MediaFetcher::from_env);

pub(crate) fn check_media_source(source: &str, policy: &MediaFetcher) -> Result<(), DynamoError> {
    if source.starts_with("data:") {
        return Ok(());
    }
    let url = url::Url::parse(source).map_err(|_| client::invalid_request("invalid media URL"))?;
    policy.check_if_url_allowed(&url).map_err(|error| {
        tracing::warn!(%error, "media policy refused an SGLang source");
        DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::InvalidArgument))
            .message(MEDIA_POLICY_REFUSAL)
            .public_message(MEDIA_POLICY_REFUSAL)
            .build()
    })
}

/// The native encoder's `/encode` body.
#[derive(Debug, Serialize)]
struct EncodeRequest {
    mm_items: Vec<String>,
    num_parts: usize,
    part_idx: usize,
    req_id: String,
    modality: &'static str,
    // The language worker registers its own receive address, so these stay null.
    prefill_host: Option<String>,
    embedding_port: Option<u16>,
}

/// One encode request per modality the request carries, numbered in
/// [`Modality::ALL`] order under `rid`, and the parts they announce. The
/// native encoder fetches remote URLs itself, so each must pass `policy`.
fn encode_requests(
    request: PreprocessedRequest,
    rid: &str,
    policy: &MediaFetcher,
) -> Result<(Vec<Part>, Vec<EncodeRequest>), DynamoError> {
    let counts = media_counts(&request)?;
    if counts == [0; 3] || request.encoder_result.is_some() {
        return Err(client::invalid_request(
            "SGLang encode requires unencoded media",
        ));
    }
    protocol::validate_request(&request)?;
    if request.media_io_kwargs.is_some() {
        return Err(client::invalid_request(
            "the SGLang encoder cannot apply media_io_kwargs",
        ));
    }
    let num_parts = counts.iter().filter(|count| **count > 0).count();
    let mut media = request
        .multi_modal_data
        .map(Arc::unwrap_or_clone)
        .unwrap_or_default();
    let mut parts = Vec::with_capacity(num_parts);
    let mut requests = Vec::with_capacity(num_parts);
    for modality in Modality::ALL {
        let sources = media.remove(modality.media_key()).unwrap_or_default();
        if sources.is_empty() {
            continue;
        }
        let mm_items = sources
            .into_iter()
            .map(|item| {
                let source = protocol::into_media_source(item)?;
                check_media_source(&source, policy)?;
                Ok(source)
            })
            .collect::<Result<Vec<_>, DynamoError>>()?;
        let part_idx = requests.len();
        parts.push(Part {
            modality,
            items: mm_items.len(),
        });
        requests.push(EncodeRequest {
            mm_items,
            num_parts,
            part_idx,
            req_id: format!("{rid}_local_part_{part_idx}"),
            modality: modality.native(),
            prefill_host: None,
            embedding_port: None,
        });
    }
    Ok((parts, requests))
}

/// `http://host:port` at which language workers reach the encoder.
fn advertised_url(raw: &str) -> Result<String, DynamoError> {
    let endpoint = GrpcEndpoint::parse(raw, "--encoder-advertise-endpoint")?;
    if !endpoint.as_str().starts_with("http://") {
        return Err(client::invalid_argument(
            "an encoder must advertise a TCP endpoint reachable by its language workers",
        ));
    }
    if matches!(endpoint.authority_host(), "0.0.0.0" | "[::]" | "*") {
        return Err(client::invalid_argument(
            "cannot advertise a wildcard encoder address",
        ));
    }
    let port = url::Url::parse(endpoint.as_str())
        .ok()
        .and_then(|u| u.port_or_known_default())
        .filter(|port| *port != 0)
        .ok_or_else(|| client::invalid_argument("invalid encoder port"))?;
    // GrpcEndpoint normalizes the default HTTP port away. SGLang matches the
    // URL against its --encoder-urls as text, so the port stays explicit.
    Ok(format!("http://{}:{port}", endpoint.authority_host()))
}

/// Each running encode's token and task, by request ID.
type Inflight = Arc<Mutex<HashMap<String, (u32, AbortHandle)>>>;

/// Each critical section is one map operation, so a poisoned lock is still
/// safe to use.
fn lock(inflight: &Inflight) -> MutexGuard<'_, HashMap<String, (u32, AbortHandle)>> {
    inflight.lock().unwrap_or_else(|e| e.into_inner())
}

/// Removes a running encode's entry when its task ends or is aborted.
struct Entry {
    inflight: Inflight,
    request_id: String,
    token: u32,
}

impl Drop for Entry {
    fn drop(&mut self) {
        let mut inflight = lock(&self.inflight);
        // A later encode of the same request ID owns the entry.
        if inflight
            .get(&self.request_id)
            .is_some_and(|(token, _)| *token == self.token)
        {
            inflight.remove(&self.request_id);
        }
    }
}

/// Aborts an encode whose terminal was never yielded.
struct AbortUnlessYielded(Option<AbortHandle>);

impl AbortUnlessYielded {
    fn abort(&mut self) {
        if let Some(task) = self.0.take() {
            task.abort();
        }
    }
}

impl Drop for AbortUnlessYielded {
    fn drop(&mut self) {
        self.abort();
    }
}

/// What the wait for an early encode failure saw.
enum Early {
    Stopped,
    /// The encode ended; `Err` when its task was aborted.
    Ended(Result<Result<(), DynamoError>, oneshot::error::RecvError>),
    Running,
}

pub(crate) struct Encoder {
    model_path: String,
    served_model_name: Option<String>,
    endpoint: HttpEndpoint,
    /// `encoder_url` of every descriptor.
    advertised: String,
    http: reqwest::Client,
    inflight: Inflight,
    /// How many encodes the encoder has answered with success.
    finished: Arc<AtomicU64>,
    /// [`ENCODE_FAILURE_GRACE`], unless a test sets another.
    failure_grace: Duration,
}

impl Encoder {
    /// `endpoint` is the encoder's HTTP listener. `advertised` defaults to it.
    pub(crate) fn new(
        endpoint: &GrpcEndpoint,
        advertised: Option<&str>,
        model_path: String,
        served_model_name: Option<String>,
        connect_timeout: Duration,
    ) -> Result<Self, DynamoError> {
        if !endpoint.as_str().starts_with("http://") {
            return Err(client::invalid_argument(
                "an encode worker reaches SGLang's encoder over HTTP at --grpc-endpoint host:port",
            ));
        }
        // The encoder's HTTP server closes idle connections as the Rust server's does.
        let http = native_http::build_http_client(connect_timeout)?;
        Ok(Self {
            model_path,
            served_model_name,
            advertised: advertised_url(advertised.unwrap_or(endpoint.as_str()))?,
            endpoint: HttpEndpoint::parse(endpoint.as_str(), "--grpc-endpoint")?,
            http,
            inflight: Inflight::default(),
            finished: Arc::default(),
            failure_grace: ENCODE_FAILURE_GRACE,
        })
    }

    /// The URL at which language workers reach the encoder.
    pub(crate) fn advertised(&self) -> &str {
        &self.advertised
    }

    /// Wait until the encoder is healthy, then describe the encode worker.
    pub(crate) async fn start(
        &self,
        transport: &GrpcTransportConfig,
    ) -> Result<EngineConfig, DynamoError> {
        let deadline = Instant::now() + transport.startup_deadline;
        let health = self.endpoint.with_path("/health");
        NativeHttp::await_health(&self.http, health, deadline, transport.retry_interval).await?;
        Ok(EngineConfig {
            model: self.model_path.clone(),
            served_model_name: self.served_model_name.clone(),
            llm: Some(Default::default()),
            ..Default::default()
        })
    }

    /// Polls `/health` and resolves with the reason once the encoder cannot be
    /// reached, or once [`client::SERVING_POLL_FAILURES`] polls in a row fail
    /// otherwise or, with no encode finished since the poll before, time out.
    pub(crate) fn watch_serving(&self) -> impl Future<Output = String> + Send + 'static {
        self.watch_health(HEALTH_POLL_INTERVAL, HEALTH_POLL_TIMEOUT)
    }

    fn watch_health(
        &self,
        interval: Duration,
        poll_timeout: Duration,
    ) -> impl Future<Output = String> + Send + 'static {
        let http = self.http.clone();
        let health = self.endpoint.with_path("/health");
        let finished = self.finished.clone();
        async move {
            let mut failures = 0;
            let mut seen = finished.load(Ordering::Relaxed);
            loop {
                tokio::time::sleep(interval).await;
                let poll = http.get(health.clone()).send();
                let answer = tokio::time::timeout(poll_timeout, poll).await;
                // `/health` waits its turn behind the encodes that run the
                // model, so a late answer does not count while encodes still
                // finish. A stuck encoder finishes none, however many wait.
                let now = finished.load(Ordering::Relaxed);
                let encoding = std::mem::replace(&mut seen, now) != now;
                let failure = match answer {
                    Ok(Ok(response)) if response.status().is_success() => {
                        failures = 0;
                        continue;
                    }
                    Ok(Ok(response)) => format!("/health returned HTTP {}", response.status()),
                    Ok(Err(error)) if error.is_connect() => return format!("/health: {error}"),
                    Ok(Err(error)) => format!("/health: {error}"),
                    Err(_) if encoding => continue,
                    Err(_) => format!("/health did not answer in {poll_timeout:?}"),
                };
                failures += 1;
                tracing::debug!(failures, %failure, "SGLang encoder health poll failed");
                if failures == client::SERVING_POLL_FAILURES {
                    return format!("{failure}; {failures} polls in a row failed");
                }
            }
        }
    }

    /// Start the request's encodes and yield their descriptor, or handle the
    /// release of an earlier one.
    pub(crate) fn encode(
        &self,
        request: PreprocessedRequest,
        ctx: GenerateContext,
        stop: CancellationToken,
    ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
        if request.is_encoder_result_release() {
            return self.release(&request, &ctx);
        }
        if request.is_probe {
            return Ok(self.probe());
        }
        let request_id = ctx.id().to_string();
        let token = rand::random::<u32>();
        let (parts, requests) =
            encode_requests(request, &dispatch_rid(&request_id, token), &MEDIA_POLICY)?;
        let descriptor = Descriptor {
            encoder_url: self.advertised.clone(),
            request_id: request_id.clone(),
            token,
            parts,
        };
        let Value::Object(result) = serde_json::to_value(&descriptor)
            .map_err(|error| client::protocol_error(error.to_string()))?
        else {
            unreachable!("the descriptor is a struct")
        };
        let http = self.http.clone();
        let url = self.endpoint.with_path("/encode");
        let inflight = self.inflight.clone();
        let finished = self.finished.clone();
        let failure_grace = self.failure_grace;
        Ok(Box::pin(async_stream::try_stream! {
            if stop.is_cancelled() || ctx.is_stopped() {
                yield LLMEngineOutput::cancelled();
                return;
            }
            let (task, mut ended) =
                spawn_encode(&inflight, finished, token, &request_id, http, url, requests);
            let mut task = AbortUnlessYielded(Some(task));
            let early = tokio::select! {
                biased;
                _ = stop.cancelled() => Early::Stopped,
                _ = ctx.stopped() => Early::Stopped,
                result = &mut ended => Early::Ended(result),
                _ = tokio::time::sleep(failure_grace) => Early::Running,
            };
            let outcome = match early {
                Early::Stopped | Early::Ended(Err(_)) => None,
                Early::Ended(Ok(result)) => Some(result),
                Early::Running => {
                    // A failure may land between the grace expiring and this close.
                    ended.close();
                    Some(ended.try_recv().unwrap_or(Ok(())))
                }
            };
            let Some(outcome) = outcome else {
                task.abort();
                yield LLMEngineOutput::cancelled();
                return;
            };
            outcome?;
            if stop.is_cancelled() || ctx.is_stopped() {
                task.abort();
                yield LLMEngineOutput::cancelled();
                return;
            }
            tracing::debug!(request_id = %request_id, "native SGLang encoder is encoding");
            // Dynamo's encoder router releases the encode from here on.
            task.0 = None;
            let mut terminal = LLMEngineOutput::encode_terminal(result);
            terminal.extra_args = Some(Box::new(
                serde_json::json!({ (ENCODER_RESULT_RELEASE_SUPPORTED): true }),
            ));
            yield terminal;
        }))
    }

    /// Close the `/encode` requests of the encode a cancelled or rejected
    /// request left running. The encoder cannot be told to drop the encode
    /// itself. The release names the encode by its descriptor: it runs under
    /// an ID of its own. Releasing an encode that already ended, or that a
    /// retry of the request replaced, is a no-op.
    fn release(
        &self,
        request: &PreprocessedRequest,
        ctx: &GenerateContext,
    ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
        let descriptor = request
            .encoder_result
            .as_ref()
            .and_then(|result| Descriptor::parse(result).ok())
            .ok_or_else(|| client::invalid_request("encoder release requires an encoder result"))?;
        // Only an encode this worker started can be released here.
        if descriptor.encoder_url != self.advertised {
            return Err(client::invalid_request(
                "encoder release does not match its original encode",
            ));
        }
        let mut inflight = lock(&self.inflight);
        let running = if inflight
            .get(&descriptor.request_id)
            .is_some_and(|(token, _)| *token == descriptor.token)
        {
            inflight.remove(&descriptor.request_id)
        } else {
            // A retry of the request owns the entry.
            None
        };
        drop(inflight);
        if let Some((_, task)) = running {
            task.abort();
        }
        ctx.notify_first_token();
        Ok(Box::pin(futures::stream::iter([Ok(acknowledgement())])))
    }

    /// Answer a health probe from the encoder's own `/health`. A probe has no
    /// language worker to take its embeddings, so it is never encoded.
    fn probe(&self) -> BoxStream<'static, Result<LLMEngineOutput, DynamoError>> {
        let health = self.endpoint.with_path("/health");
        let poll = self
            .http
            .get(health.clone())
            .timeout(client::SERVING_POLL_TIMEOUT);
        Box::pin(futures::stream::once(async move {
            let response = poll.send().await.map_err(|error| {
                client::cannot_connect(format!("SGLang encoder {health}: {error}"))
            })?;
            if !response.status().is_success() {
                return Err(client::cannot_connect(format!(
                    "SGLang encoder {health} returned HTTP {}",
                    response.status()
                )));
            }
            Ok(acknowledgement())
        }))
    }
}

/// The terminal of a release or a probe, which carries no encoder result.
fn acknowledgement() -> LLMEngineOutput {
    LLMEngineOutput {
        finish_reason: Some(FinishReason::Stop),
        ..Default::default()
    }
}

/// Run the encode in a task of its own and record it. The receiver gets the
/// outcome while it still listens; a later failure is logged.
fn spawn_encode(
    inflight: &Inflight,
    finished: Arc<AtomicU64>,
    token: u32,
    request_id: &str,
    http: reqwest::Client,
    url: url::Url,
    requests: Vec<EncodeRequest>,
) -> (AbortHandle, oneshot::Receiver<Result<(), DynamoError>>) {
    let (ended_tx, ended_rx) = oneshot::channel();
    let entry = Entry {
        inflight: inflight.clone(),
        request_id: request_id.to_string(),
        token,
    };
    // Held across the spawn, so that the task removes its entry after the insert.
    let mut running = lock(inflight);
    let encode = async move {
        // Every part at once. The first failure drops the other requests.
        let posts = requests
            .into_iter()
            .map(|request| post_part(http.clone(), url.clone(), request));
        let result = futures::future::try_join_all(posts).await.map(|_| ());
        if result.is_ok() {
            finished.fetch_add(1, Ordering::Relaxed);
        }
        let request_id = entry.request_id.clone();
        drop(entry);
        if let Err(Err(error)) = ended_tx.send(result) {
            tracing::warn!(%request_id, %error, "SGLang encoder failed after its encode terminal");
        }
    };
    let task = tokio::spawn(encode.in_current_span()).abort_handle();
    let earlier = running.insert(request_id.to_string(), (token, task.clone()));
    drop(running);
    // A repeat is a retry, which encodes under a rid of its own. The attempt
    // it replaces is over, so its requests are closed.
    if let Some((_, earlier)) = earlier {
        earlier.abort();
    }
    (task, ended_rx)
}

async fn post_part(
    http: reqwest::Client,
    url: url::Url,
    request: EncodeRequest,
) -> Result<(), DynamoError> {
    let pending = http.post(url).timeout(ENCODE_TIMEOUT).json(&request);
    // `/encode` stays open until the embedding is taken. The body is already
    // serialized, so the media is not held a second time for that long.
    let part = request.req_id.clone();
    drop(request);
    let response = pending.send().await.map_err(request_error)?;
    let status = response.status();
    if status.is_success() {
        return Ok(());
    }
    let detail = response
        .text()
        .await
        .unwrap_or_else(|error| format!("could not read error response: {error}"));
    Err(status_error(&part, status, &detail))
}

fn request_error(error: reqwest::Error) -> DynamoError {
    if error.is_timeout() {
        client::connection_timeout(format!("SGLang encoder /encode timed out: {error}"))
    } else if error.is_connect() {
        client::cannot_connect(format!("could not connect to the SGLang encoder: {error}"))
    } else {
        client::protocol_error(format!("SGLang encoder /encode request failed: {error}"))
    }
}

/// An `/encode` error status for the part `part`. The encoder answers
/// `{"status": "error", "message": ...}`; a 4xx names media or a modality it
/// cannot encode.
fn status_error(part: &str, status: StatusCode, detail: &str) -> DynamoError {
    let body = serde_json::from_str::<Value>(detail).ok();
    let reason = body
        .as_ref()
        .and_then(|body| body.get("message"))
        .and_then(Value::as_str)
        .unwrap_or(detail);
    if status.is_client_error() {
        // The encoder's text may name internal addresses, and SGLang's native
        // `/generate` format relays the message of an invalid request to the
        // client. The reason is therefore logged, not carried.
        tracing::warn!(part, %status, reason, "SGLang encoder rejected /encode");
        return client::invalid_request("the SGLang encoder rejected the request's media");
    }
    let message = format!("SGLang encoder /encode returned HTTP {status}: {reason}");
    if status == StatusCode::GATEWAY_TIMEOUT {
        client::connection_timeout(message)
    } else if matches!(status.as_u16(), 502 | 503) {
        client::cannot_connect(message)
    } else {
        client::protocol_error(message)
    }
}

#[cfg(test)]
mod tests {
    use dynamo_backend_common::testing::mock_context;
    use dynamo_backend_common::{
        BackendError, ErrorType, MultimodalData, OutputOptions, SamplingOptions, StopConditions,
    };
    use dynamo_frontend_protocols::worker::preprocessor::RELEASE_ENCODER_RESULT;
    use futures::StreamExt;
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    const IMAGE: &str = "data:image/png;base64,AAAA";

    fn request(media: &[(&str, &[&str])]) -> PreprocessedRequest {
        let mut request = PreprocessedRequest::builder()
            .model("model".to_string())
            .token_ids(vec![1, 2, 3])
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .stop_conditions(StopConditions::default())
            .build()
            .unwrap();
        request.multi_modal_data = Some(Arc::new(
            media
                .iter()
                .map(|(key, sources)| {
                    let items = sources
                        .iter()
                        .map(|source| MultimodalData::RawUrl(source.to_string()))
                        .collect();
                    (key.to_string(), items)
                })
                .collect(),
        ));
        request
    }

    fn descriptor(request_id: &str, parts: Value) -> Value {
        json!({
            "encoder_url": "http://e:30000", "request_id": request_id, "token": 0, "parts": parts
        })
    }

    #[test]
    fn parts_are_numbered_image_video_audio_under_the_rid() {
        let clip = "https://example.test/a.mp4";
        let sound = "https://example.test/a.wav";
        let mixed = request(&[
            ("audio_url", &[sound]),
            ("image_url", &[IMAGE, "https://example.test/b.png"]),
            ("video_url", &[clip]),
        ]);
        let (parts, requests) = encode_requests(mixed, "req", &MediaFetcher::default()).unwrap();
        assert_eq!(
            serde_json::to_value(&parts).unwrap(),
            json!([
                {"modality": "image", "items": 2},
                {"modality": "video", "items": 1},
                {"modality": "audio", "items": 1}
            ])
        );
        assert_eq!(
            serde_json::to_value(&requests).unwrap(),
            json!([
                {"mm_items": [IMAGE, "https://example.test/b.png"], "num_parts": 3,
                 "part_idx": 0, "req_id": "req_local_part_0", "modality": "IMAGE",
                 "prefill_host": null, "embedding_port": null},
                {"mm_items": [clip], "num_parts": 3, "part_idx": 1,
                 "req_id": "req_local_part_1", "modality": "VIDEO",
                 "prefill_host": null, "embedding_port": null},
                {"mm_items": [sound], "num_parts": 3, "part_idx": 2,
                 "req_id": "req_local_part_2", "modality": "AUDIO",
                 "prefill_host": null, "embedding_port": null}
            ])
        );

        // A modality the request lacks takes no part index.
        let audio = request(&[("image_url", &[]), ("audio_url", &[sound])]);
        let (parts, requests) = encode_requests(audio, "req", &MediaFetcher::default()).unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!((requests[0].num_parts, requests[0].part_idx), (1, 0));
        assert_eq!(requests[0].req_id, "req_local_part_0");
        assert_eq!(requests[0].modality, "AUDIO");
    }

    #[test]
    fn encode_refuses_what_the_native_encoder_cannot_take() {
        let policy = MediaFetcher::default();
        assert!(encode_requests(request(&[]), "req", &policy).is_err());
        assert!(
            encode_requests(
                request(&[("image_url", &["file:///a.png"])]),
                "req",
                &policy
            )
            .is_err()
        );
        assert!(encode_requests(request(&[("chemistry", &[IMAGE])]), "req", &policy).is_err());
        let mut encoded = request(&[("image_url", &[IMAGE])]);
        encoded.encoder_result = Some(json!({}));
        assert!(encode_requests(encoded, "req", &policy).is_err());

        let remote = "https://example.test/b.png";
        let local_only = MediaFetcher {
            allow_remote_urls: false,
            ..MediaFetcher::default()
        };
        let refused = encode_requests(
            request(&[("image_url", &[IMAGE, remote])]),
            "req",
            &local_only,
        )
        .unwrap_err();
        assert_eq!(
            refused.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert_eq!(refused.public_message(), Some(MEDIA_POLICY_REFUSAL));
        assert_eq!(refused.message(), MEDIA_POLICY_REFUSAL);
        use dynamo_generate_format::{ErrorPhase, GenerateFormat};
        let format = crate::generate_format::SglangFormat::native();
        for phase in [
            ErrorPhase::Dispatch,
            ErrorPhase::Stream { cancelled: false },
        ] {
            let rendered = format.worker_error(&refused, phase);
            assert_eq!(rendered.status, StatusCode::BAD_REQUEST);
            assert_eq!(rendered.message, MEDIA_POLICY_REFUSAL);
        }
        encode_requests(request(&[("image_url", &[IMAGE])]), "req", &local_only).unwrap();
        for blocked in ["http://127.0.0.1/a.png", "http://localhost/a.png"] {
            assert!(
                encode_requests(request(&[("image_url", &[blocked])]), "req", &policy).is_err(),
                "{blocked}"
            );
        }
    }

    #[test]
    fn consumer_checks_the_descriptor_against_its_own_request() {
        let mut req = request(&[("image_url", &[IMAGE, IMAGE]), ("audio_url", &[IMAGE])]);

        // A media request that bypassed the encoder is unavailable, not invalid,
        // under a reason that keeps the worker in routing.
        let missing = validate_consumer(&req, "public", true).unwrap_err();
        assert_eq!(missing.class(), ErrorType::Unavailable);
        assert_eq!(missing.reason().as_str(), "backend.unavailable");
        assert_eq!(
            std::error::Error::source(&missing)
                .unwrap()
                .downcast_ref::<DynamoError>()
                .unwrap()
                .reason()
                .as_str(),
            "backend.encoder_result_missing"
        );
        assert_eq!(
            dynamo_error::http::http_action_for_error(&missing),
            dynamo_error::http::ClientErrorAction::Respond {
                status: StatusCode::SERVICE_UNAVAILABLE,
                public_message: "Service temporarily unavailable",
            }
        );
        let decoded: DynamoError =
            serde_json::from_value(serde_json::to_value(&missing).unwrap()).unwrap();
        assert_eq!(decoded.reason(), missing.reason());
        validate_consumer(&req, "public", false).unwrap();

        let parts = json!([{"modality": "image", "items": 2}, {"modality": "audio", "items": 1}]);
        req.encoder_result = Some(descriptor("public", parts.clone()));
        // The generation runs under the rid of its encode.
        assert_eq!(validate_consumer(&req, "public", true).unwrap(), Some(0));
        assert!(validate_consumer(&req, "other", true).is_err());
        // Without --route-to-encoder SGLang would ignore the handoff.
        assert!(validate_consumer(&req, "public", false).is_err());

        for parts in [
            json!([]),
            json!([{"modality": "image", "items": 2}]),
            json!([{"modality": "image", "items": 3}, {"modality": "audio", "items": 1}]),
            json!([{"modality": "image", "items": 2}, {"modality": "video", "items": 1}]),
            json!([{"modality": "image", "items": 2}, {"modality": "image", "items": 1}]),
            json!([{"modality": "image", "items": 0}, {"modality": "audio", "items": 1}]),
            json!([{"modality": "text", "items": 2}]),
        ] {
            req.encoder_result = Some(descriptor("public", parts.clone()));
            assert!(validate_consumer(&req, "public", true).is_err(), "{parts}");
        }
        let mut unknown = descriptor("public", parts.clone());
        unknown["signature"] = json!("ab");
        req.encoder_result = Some(unknown);
        assert!(validate_consumer(&req, "public", true).is_err());

        // A request that kept no sources is checked by SGLang's placeholder count.
        req.multi_modal_data = None;
        req.encoder_result = Some(descriptor("public", parts));
        validate_consumer(&req, "public", true).unwrap();

        // Text requests need no encoder.
        assert_eq!(
            validate_consumer(&request(&[]), "public", true).unwrap(),
            None
        );
        // Native /generate envelopes may carry media without canonical media slots.
        let mut native = request(&[]);
        native.multi_modal_data = None;
        native.extra_args = Some(json!({
            (crate::generate_format::PAYLOAD_KEY): {"image_data": IMAGE}
        }));
        assert!(validate_consumer(&native, "public", true).is_err());
    }

    #[test]
    fn sglang_gets_the_encoder_and_parts_without_the_request_id() {
        let parts = json!([{"modality": "video", "items": 1}, {"modality": "image", "items": 2}]);
        assert_eq!(
            handoff(&descriptor("public", parts.clone())).unwrap(),
            json!({"encoder_url": "http://e:30000", "parts": parts})
        );
        assert!(handoff(&json!({"encoder_url": "http://e:30000"})).is_err());
    }

    #[test]
    fn language_workers_require_a_result_and_encoders_advertise_a_reachable_url() {
        let mut config = EngineConfig::default();
        require_encoder_result(&mut config);
        assert_eq!(config.runtime_data[REQUIRES_ENCODER_RESULT], json!(true));

        assert_eq!(advertised_url("e:30000").unwrap(), "http://e:30000");
        assert_eq!(advertised_url("http://e").unwrap(), "http://e:80");
        assert_eq!(advertised_url("[::1]:9").unwrap(), "http://[::1]:9");
        for unreachable in ["0.0.0.0:30000", "[::]:30000", "unix:///run/e.sock"] {
            assert!(advertised_url(unreachable).is_err(), "{unreachable}");
        }
    }

    /// An encoder that answers every request with `reply`, or never.
    async fn fake_encoder(reply: Option<String>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let reply = reply.clone();
                tokio::spawn(async move {
                    let mut received = vec![0; 65536];
                    let _ = socket.read(&mut received).await;
                    match reply {
                        Some(reply) => {
                            let _ = socket.write_all(reply.as_bytes()).await;
                        }
                        None => std::future::pending::<()>().await,
                    }
                });
            }
        });
        address
    }

    fn encoder_at(address: &str) -> Encoder {
        let endpoint = GrpcEndpoint::parse(address, "--grpc-endpoint").unwrap();
        Encoder::new(
            &endpoint,
            None,
            "model".into(),
            None,
            Duration::from_secs(5),
        )
        .unwrap()
    }

    /// `encoder` with a grace that a failure or a stop cannot lose a race to.
    fn patient(mut encoder: Encoder) -> Encoder {
        encoder.failure_grace = Duration::from_secs(30);
        encoder
    }

    #[tokio::test]
    async fn an_immediate_encoder_rejection_fails_the_encode() {
        let body = r#"{"status":"error","message":"unsupported modality: VIDEO"}"#;
        let reply = format!(
            "HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\n\
             content-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        let encoder = patient(encoder_at(&fake_encoder(Some(reply)).await));
        let ctx = GenerateContext::new(mock_context(), None);
        let mut stream = encoder
            .encode(
                request(&[("image_url", &[IMAGE])]),
                ctx,
                CancellationToken::new(),
            )
            .unwrap();
        let error = stream.next().await.unwrap().err().unwrap();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        // The encoder's own text is logged, not relayed.
        assert_eq!(
            error.message(),
            "the SGLang encoder rejected the request's media"
        );
        assert_eq!(error.public_message(), Some(error.message()));
        assert!(lock(&encoder.inflight).is_empty());
    }

    #[tokio::test]
    async fn an_unreachable_encoder_fails_the_encode_as_unavailable() {
        // Bound, then closed: nothing listens on the port.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        drop(listener);
        let encoder = patient(encoder_at(&address));
        let ctx = GenerateContext::new(mock_context(), None);
        let mut stream = encoder
            .encode(
                request(&[("image_url", &[IMAGE])]),
                ctx,
                CancellationToken::new(),
            )
            .unwrap();
        let error = stream.next().await.unwrap().err().unwrap();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::CannotConnect)
        );
    }

    #[tokio::test]
    async fn a_running_encode_yields_its_descriptor_and_release_aborts_it() {
        let address = fake_encoder(None).await;
        let encoder = encoder_at(&address);
        let ctx = GenerateContext::new(mock_context(), None);
        let request_id = ctx.id().to_string();
        let mut stream = encoder
            .encode(
                request(&[("image_url", &[IMAGE])]),
                ctx,
                CancellationToken::new(),
            )
            .unwrap();
        let terminal = stream.next().await.unwrap().unwrap();
        assert_eq!(terminal.finish_reason, Some(FinishReason::Stop));
        let result = *terminal.encoder_result.unwrap();
        // Drawn at random for each encode.
        let token = result["token"].as_u64().unwrap();
        assert_eq!(
            result,
            json!({
                "encoder_url": format!("http://{address}"),
                "request_id": request_id,
                "token": token,
                "parts": [{"modality": "image", "items": 1}]
            })
        );
        assert_eq!(
            terminal.extra_args.unwrap()[ENCODER_RESULT_RELEASE_SUPPORTED],
            true
        );
        assert!(stream.next().await.is_none());
        // The encode outlives its stream until the encoder answers.
        drop(stream);
        assert!(lock(&encoder.inflight).contains_key(&request_id));

        // The encoder router's release: no tokens, no media, under an ID of its own.
        let release = |result: Value| {
            let cleanup = PreprocessedRequest::builder()
                .model("model".to_string())
                .token_ids(Vec::new())
                .stop_conditions(Default::default())
                .sampling_options(Default::default())
                .output_options(Default::default())
                .encoder_result(Some(result))
                .extra_args(Some(json!({ (RELEASE_ENCODER_RESULT): true })))
                .build()
                .unwrap();
            let ctx = GenerateContext::new(mock_context(), None);
            encoder.encode(cleanup, ctx, CancellationToken::new())
        };
        // A release names its own encoder.
        let mut foreign = result.clone();
        foreign["encoder_url"] = json!("http://other:1");
        assert!(release(foreign).is_err());
        // Another request's release leaves this encode running.
        let mut other = result.clone();
        other["request_id"] = json!("other");
        let mut acknowledged = release(other).unwrap();
        let ack = acknowledged.next().await.unwrap().unwrap();
        assert_eq!(ack.finish_reason, Some(FinishReason::Stop));
        assert!(lock(&encoder.inflight).contains_key(&request_id));
        // So does the release of an earlier encode of this request: a retry
        // encodes again before that release arrives.
        let mut earlier = result.clone();
        earlier["token"] = json!(token ^ 1);
        let mut acknowledged = release(earlier).unwrap();
        let ack = acknowledged.next().await.unwrap().unwrap();
        assert_eq!(ack.finish_reason, Some(FinishReason::Stop));
        assert!(lock(&encoder.inflight).contains_key(&request_id));

        // Releasing twice is safe: the second finds nothing to abort.
        for _ in 0..2 {
            let mut acknowledged = release(result.clone()).unwrap();
            let ack = acknowledged.next().await.unwrap().unwrap();
            assert_eq!(ack.finish_reason, Some(FinishReason::Stop));
            assert!(ack.encoder_result.is_none());
            assert!(lock(&encoder.inflight).is_empty());
        }
    }

    #[tokio::test]
    async fn a_late_health_answer_counts_unless_encodes_still_finish() {
        // `/health` never answers, as when it waits behind an encode.
        let encoder = encoder_at(&fake_encoder(None).await);
        let finished = encoder.finished.clone();
        let traffic = tokio::spawn(async move {
            loop {
                finished.fetch_add(1, Ordering::Relaxed);
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        });
        let watch = encoder.watch_health(Duration::from_millis(10), Duration::from_millis(50));
        let mut lost = std::pin::pin!(watch);
        // Long enough for the three polls that a stuck encoder is lost after.
        let busy = tokio::time::timeout(Duration::from_millis(300), &mut lost).await;
        assert!(busy.is_err(), "lost while encodes finish: {busy:?}");

        // A stuck encoder finishes none, though an encode is in progress.
        traffic.abort();
        let encode = tokio::spawn(std::future::pending::<()>()).abort_handle();
        lock(&encoder.inflight).insert("request".into(), (0, encode));
        let reason = tokio::time::timeout(Duration::from_secs(10), lost)
            .await
            .expect("an encoder that stays silent and finishes no encode is lost");
        assert!(reason.contains("polls in a row failed"), "{reason}");
    }

    #[tokio::test]
    async fn an_encode_the_encoder_answers_counts_as_finished() {
        let reply = "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
        let encoder = patient(encoder_at(&fake_encoder(Some(reply.into())).await));
        let ctx = GenerateContext::new(mock_context(), None);
        let mut stream = encoder
            .encode(
                request(&[("image_url", &[IMAGE])]),
                ctx,
                CancellationToken::new(),
            )
            .unwrap();
        let terminal = stream.next().await.unwrap().unwrap();
        assert!(terminal.encoder_result.is_some());
        assert_eq!(encoder.finished.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn a_probe_checks_the_encoder_health_and_encodes_nothing() {
        let reply = "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
        let encoder = encoder_at(&fake_encoder(Some(reply.into())).await);
        let mut probe = request(&[("image_url", &[IMAGE])]);
        probe.is_probe = true;
        let ctx = GenerateContext::new(mock_context(), None);
        let mut stream = encoder
            .encode(probe, ctx, CancellationToken::new())
            .unwrap();
        let ack = stream.next().await.unwrap().unwrap();
        assert_eq!(ack.finish_reason, Some(FinishReason::Stop));
        assert!(ack.encoder_result.is_none());
        assert!(lock(&encoder.inflight).is_empty());
    }

    #[tokio::test]
    async fn a_request_stopped_before_its_terminal_aborts_the_encode() {
        let encoder = patient(encoder_at(&fake_encoder(None).await));
        let stop = CancellationToken::new();
        let ctx = GenerateContext::new(mock_context(), None);
        let mut stream = encoder
            .encode(request(&[("image_url", &[IMAGE])]), ctx, stop.clone())
            .unwrap();
        // Stop while the encode waits out its failure grace.
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            stop.cancel();
        });
        let cancelled = stream.next().await.unwrap().unwrap();
        assert_eq!(cancelled.finish_reason, Some(FinishReason::Cancelled));
        drop(stream);
        // The aborted task removes its entry when the runtime drops it.
        for _ in 0..100 {
            if lock(&encoder.inflight).is_empty() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the stopped encode is still running");
    }
}
