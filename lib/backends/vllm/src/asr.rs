// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Experimental adapter for one manually committed vLLM transcription utterance.
//! Each Dynamo request owns one upstream WebSocket; no conversation scheduler,
//! VAD, speech synthesis, or token-pipeline control is provided.

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use base64::{Engine, prelude::BASE64_STANDARD};
use dynamo_backend_common::error::{
    cannot_connect, connection_timeout, engine_shutdown, invalid_argument,
};
use dynamo_backend_common::{
    BackendError, BidirectionalEngine, DynamoError, EngineConfig, ErrorType, GenerateContext,
};
use dynamo_sidecar_common::HttpEndpoint;
use futures::{Sink, SinkExt, Stream, StreamExt, stream::BoxStream};
use serde_json::{Value, json};
use tokio::{
    net::TcpStream,
    sync::{Notify, mpsc},
};
use tokio_tungstenite::{
    Connector, MaybeTlsStream, WebSocketStream,
    tungstenite::{Message, protocol::WebSocketConfig},
};
use tokio_util::{sync::CancellationToken, task::TaskTracker};
use url::Url;

mod audio;
mod catalog;
use audio::{AsrAudio, OPENAI_PCM_RATE, decode_pcm16};

const RESAMPLE_INPUT_BYTES: usize = 96 * 1024;
const MAX_AUDIO_BYTES: usize = 60 * OPENAI_PCM_RATE * 2;
const MAX_EVENT_BYTES: usize = 64 * 1024;
const OUTPUT_EVENTS: usize = 8;
const IO_TIMEOUT: Duration = Duration::from_secs(30);
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(120);

/// The HTTP base URL must serve the vLLM model catalog and transcription WebSocket.
/// Authentication, custom headers, and proxy configuration are outside this experiment.
#[derive(Clone, Debug)]
pub struct AsrOptions {
    pub http_endpoint: HttpEndpoint,
    /// Restrict discovery to this served model ID. By default, publish the base model and aliases.
    pub model: Option<String>,
}

impl AsrOptions {
    pub fn validate(&self) -> Result<(), DynamoError> {
        if self.model.as_ref().is_some_and(|id| id.trim().is_empty()) {
            return Err(invalid_argument("ASR requires a nonempty served model"));
        }
        Ok(())
    }
}

pub struct AsrEngine {
    model_config: Arc<EngineConfig>,
    websocket_url: Url,
    connector: Connector,
    shutdown: CancellationToken,
    tasks: TaskTracker,
}

impl AsrEngine {
    /// Resolve the served model ID and check the transcription greeting before registration.
    pub async fn connect(options: AsrOptions) -> Result<Self, DynamoError> {
        options.validate()?;
        let base_url = options.http_endpoint.as_str().trim_end_matches('/');
        let mut url = Url::parse(&format!("{base_url}/v1/realtime"))
            .map_err(|_| invalid_argument("invalid ASR URL"))?;
        let secure = url.scheme() == "https";
        url.set_scheme(if secure { "wss" } else { "ws" })
            .map_err(|_| invalid_argument("invalid ASR WebSocket URL"))?;
        let connector = if secure {
            tokio::task::spawn_blocking(tls_connector)
                .await
                .map_err(|_| cannot_connect("ASR TLS setup failed"))??
        } else {
            Connector::Plain
        };
        let model_config = catalog::resolve_model(
            &format!("{base_url}/v1/models"),
            options.model.as_deref(),
            &connector,
        )
        .await?;
        let mut probe = open_socket(url.clone(), &model_config.model, connector.clone()).await?;
        let _ = tokio::time::timeout(Duration::from_secs(1), probe.close(None)).await;
        Ok(Self {
            model_config: Arc::new(model_config),
            websocket_url: url,
            connector,
            shutdown: CancellationToken::new(),
            tasks: TaskTracker::new(),
        })
    }
}

#[async_trait::async_trait]
impl BidirectionalEngine for AsrEngine {
    async fn start(&self, _: u64) -> Result<EngineConfig, DynamoError> {
        Ok((*self.model_config).clone())
    }

    async fn generate(
        &self,
        requests: BoxStream<'static, Value>,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<Value, DynamoError>>, DynamoError> {
        let shutdown = self.shutdown.clone();
        let (output, mut responses) = mpsc::channel(OUTPUT_EVENTS);
        let (url, model_config, connector) = (
            self.websocket_url.clone(),
            self.model_config.clone(),
            self.connector.clone(),
        );
        let task = self.tasks.spawn(async move {
            tokio::select! {
                _ = shutdown.cancelled() => Ok(()),
                _ = ctx.stopped() => Ok(()),
                _ = ctx.killed() => Ok(()),
                _ = output.closed() => Ok(()),
                result = session(url, &model_config, connector, requests, &output) => result,
            }
        });
        Ok(Box::pin(async_stream::try_stream! {
            while let Some(event) = responses.recv().await {
                yield event;
            }
            // Return a terminal failure after draining queued events, even when
            // the queue was full. Dropping the receiver wakes output.closed().
            task.await.map_err(|_| engine_shutdown("ASR session task failed"))??;
        }))
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.shutdown.cancel();
        self.tasks.close();
        self.tasks.wait().await;
        Ok(())
    }
}

#[derive(Default)]
struct AudioBuffer {
    pending: Vec<u8>,
    received: usize,
}

#[derive(Default)]
struct Input {
    audio: Mutex<AudioBuffer>,
    changed: Notify,
    committed: CancellationToken,
    final_sent: CancellationToken,
}

async fn session(
    url: Url,
    model_config: &EngineConfig,
    connector: Connector,
    mut requests: BoxStream<'static, Value>,
    output: &mpsc::Sender<Value>,
) -> Result<(), DynamoError> {
    let first = tokio::time::timeout(IO_TIMEOUT, requests.next())
        .await
        .map_err(|_| connection_timeout("waiting for ASR session.update"))?
        .ok_or_else(|| invalid_argument("ASR requires session.update before audio"))?;
    let model = match validate_session(&first, model_config) {
        Ok(model) => model,
        Err(error) => {
            emit(output, error_event(error, first["event_id"].as_str())).await?;
            return reject_remaining(&mut requests, output).await;
        }
    };
    // Echo only supported configuration, never arbitrary null-valued fields
    // or other payload supplied by a raw caller.
    emit(output, event("session.updated", json!({"session": {
        "type": "transcription", "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": OPENAI_PCM_RATE},
            "transcription": {"model": model, "language": first["session"]["audio"]["input"]["transcription"]["language"]},
            "noise_reduction": null, "turn_detection": null
        }}
    }}))).await?;
    drop(first);
    let input = Arc::new(Input::default());
    let item = format!("item_{}", uuid::Uuid::new_v4().simple());
    let mut upstream = Box::pin(upstream(
        url,
        model,
        connector,
        input.clone(),
        output,
        &item,
    ));
    let early = tokio::select! {
        result = read_input(&mut requests, &input) => result.err(),
        result = &mut upstream => Some(result.unwrap_or_else(|error| error_event(error, None))),
    };
    drop(input);
    if let Some(event) = early {
        drop(upstream);
        emit(output, event).await?;
        return reject_remaining(&mut requests, output).await;
    }

    // Keep the accepted turn running across later client events and input EOF.
    // Start the deadline at commit, including handshake, writes and output backpressure.
    let finish = async {
        let (ack, result) = tokio::join!(biased;
            emit(output, event("input_audio_buffer.committed", json!({
                "item_id": item, "previous_item_id": null
            }))),
            tokio::time::timeout(RESPONSE_TIMEOUT, upstream),
        );
        ack?;
        let terminal = result
            .unwrap_or_else(|_| Err(connection_timeout("ASR completion timed out")))
            .unwrap_or_else(|error| event("conversation.item.input_audio_transcription.failed", json!({
                "item_id": item, "content_index": 0, "error": {
                    "type": "server_error", "code": "transcription_error", "message": error.to_string()
                }
            })));
        emit(output, terminal).await
    };
    // Keep the session open after termination to avoid frontend migration.
    tokio::try_join!(biased; finish, reject_remaining(&mut requests, output))?;
    Ok(())
}

async fn reject_remaining(
    requests: &mut BoxStream<'static, Value>,
    output: &mpsc::Sender<Value>,
) -> Result<(), DynamoError> {
    while let Some(request) = requests.next().await {
        emit(
            output,
            error_event(
                invalid_argument("ASR accepts one utterance per WebSocket; open a new session"),
                request["event_id"].as_str(),
            ),
        )
        .await?;
    }
    Ok(())
}

async fn read_input(requests: &mut BoxStream<'static, Value>, input: &Input) -> Result<(), Value> {
    let mut next = requests.next().await;
    while let Some(request) = next {
        accept_input(&request, input)
            .map_err(|error| error_event(error, request["event_id"].as_str()))?;
        drop(request);
        if input.committed.is_cancelled() {
            return Ok(());
        }
        next = tokio::time::timeout(IO_TIMEOUT, requests.next())
            .await
            .map_err(|_| error_event(connection_timeout("ASR input audio timed out"), None))?;
    }
    Err(error_event(
        invalid_argument("ASR input ended without a manual commit"),
        None,
    ))
}

fn accept_input(request: &Value, input: &Input) -> Result<(), DynamoError> {
    match request["type"].as_str() {
        Some("input_audio_buffer.append") => {
            allowed(request, &["type", "event_id", "audio"])?;
            let encoded = request["audio"]
                .as_str()
                .ok_or_else(|| invalid_argument("ASR audio must be base64 PCM16"))?;
            let remaining = MAX_AUDIO_BYTES.saturating_sub(input.audio.lock().unwrap().received);
            let pcm = decode_pcm16(encoded, remaining)?;
            let mut audio = input.audio.lock().unwrap();
            audio.received += pcm.len();
            audio.pending.extend_from_slice(&pcm);
            drop(audio);
            input.changed.notify_one();
        }
        Some("input_audio_buffer.commit") => {
            allowed(request, &["type", "event_id"])?;
            if input.audio.lock().unwrap().received == 0 {
                return Err(invalid_argument(
                    "ASR requires exactly one nonempty manual commit",
                ));
            }
            input.committed.cancel();
            input.changed.notify_one();
        }
        Some("response.cancel" | "input_audio_buffer.clear") => {
            return Err(invalid_argument(
                "ASR clear/cancel events are unsupported; close the WebSocket to cancel the utterance",
            ));
        }
        _ => {
            return Err(invalid_argument(
                "unsupported event in one-utterance ASR session",
            ));
        }
    }
    Ok(())
}

async fn upstream(
    url: Url,
    model: &str,
    connector: Connector,
    input: Arc<Input>,
    output: &mpsc::Sender<Value>,
    item: &str,
) -> Result<Value, DynamoError> {
    // Session configuration alone must not allocate upstream model work.
    loop {
        let changed = input.changed.notified();
        if input.audio.lock().unwrap().received != 0 {
            break;
        }
        changed.await;
    }
    let mut socket = open_socket(url, model, connector).await?;
    send(
        &mut socket,
        json!({"type": "session.update", "model": model}),
    )
    .await?;
    send(
        &mut socket,
        json!({"type": "input_audio_buffer.commit", "final": false}),
    )
    .await?;
    let (mut writer, mut reader) = socket.split();
    let ((), terminal) = tokio::try_join!(
        write_audio(&mut writer, &input),
        read_transcript(&mut reader, &input, output, item)
    )?;
    Ok(terminal)
}

async fn open_socket(
    mut url: Url,
    model: &str,
    connector: Connector,
) -> Result<WebSocketStream<MaybeTlsStream<TcpStream>>, DynamoError> {
    url.query_pairs_mut().append_pair("model", model);
    let config = WebSocketConfig::default()
        .max_message_size(Some(MAX_EVENT_BYTES))
        .max_frame_size(Some(MAX_EVENT_BYTES));
    let (mut socket, _) = tokio::time::timeout(
        IO_TIMEOUT,
        tokio_tungstenite::connect_async_tls_with_config(
            url.as_str(),
            Some(config),
            false,
            Some(connector),
        ),
    )
    .await
    .map_err(|_| connection_timeout("ASR WebSocket handshake timed out"))?
    .map_err(|_| cannot_connect("could not connect to ASR WebSocket"))?;
    let greeting = tokio::time::timeout(IO_TIMEOUT, receive(&mut socket))
        .await
        .map_err(|_| connection_timeout("ASR session greeting timed out"))??;
    if greeting["type"] != "session.created"
        || !greeting["id"].is_string()
        || greeting.get("session").is_some()
    {
        return Err(engine_shutdown(
            "upstream is not a vLLM transcription WebSocket",
        ));
    }
    Ok(socket)
}

async fn write_audio<W>(writer: &mut W, input: &Input) -> Result<(), DynamoError>
where
    W: Sink<Message, Error = tokio_tungstenite::tungstenite::Error> + Unpin,
{
    let mut resampler = AsrAudio::new()?;
    loop {
        let changed = input.changed.notified();
        let pcm = std::mem::take(&mut input.audio.lock().unwrap().pending);
        if !pcm.is_empty() {
            for block in pcm.chunks(RESAMPLE_INPUT_BYTES) {
                append(writer, resampler.append(block)?).await?;
            }
        } else if input.committed.is_cancelled() {
            append(writer, resampler.finish()?).await?;
            send(
                writer,
                json!({"type": "input_audio_buffer.commit", "final": true}),
            )
            .await?;
            input.final_sent.cancel();
            return Ok(());
        } else {
            changed.await;
        }
    }
}

async fn read_transcript<R>(
    reader: &mut R,
    input: &Input,
    output: &mpsc::Sender<Value>,
    item: &str,
) -> Result<Value, DynamoError>
where
    R: Stream<Item = Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    loop {
        let value = receive(reader).await?;
        match value["type"].as_str() {
            Some("transcription.delta") => {
                let text = value["delta"]
                    .as_str()
                    .ok_or_else(|| engine_shutdown("ASR delta is missing text"))?;
                emit(output, event("conversation.item.input_audio_transcription.delta", json!({"item_id": item, "content_index": 0, "delta": text, "logprobs": null}))).await?;
            }
            Some("transcription.done") => {
                if !input.final_sent.is_cancelled() {
                    return Err(engine_shutdown("ASR completed before final commit"));
                }
                let received = input.audio.lock().unwrap().received;
                return completed(&value, item, received);
            }
            Some("session.updated") => {}
            Some("error") if value["code"] == "model_not_found" => {
                return Err(engine_shutdown(
                    "upstream vLLM does not serve the configured ASR model",
                ));
            }
            Some("error") => return Err(engine_shutdown("upstream vLLM rejected the ASR session")),
            _ => return Err(engine_shutdown("unexpected upstream ASR event")),
        }
    }
}

async fn append<W>(writer: &mut W, pcm: Vec<u8>) -> Result<(), DynamoError>
where
    W: Sink<Message, Error = tokio_tungstenite::tungstenite::Error> + Unpin,
{
    // 100 ms of 16 kHz PCM16 per upstream append, independent of how much
    // client audio accumulated while the socket was backpressured.
    for block in pcm.chunks(3_200) {
        send(
            writer,
            json!({"type": "input_audio_buffer.append", "audio": BASE64_STANDARD.encode(block)}),
        )
        .await?;
    }
    Ok(())
}

async fn send<W>(writer: &mut W, value: Value) -> Result<(), DynamoError>
where
    W: Sink<Message, Error = tokio_tungstenite::tungstenite::Error> + Unpin,
{
    tokio::time::timeout(
        IO_TIMEOUT,
        writer.send(Message::Text(value.to_string().into())),
    )
    .await
    .map_err(|_| connection_timeout("ASR upstream write timed out"))?
    .map_err(|_| engine_shutdown("ASR upstream write failed"))
}

async fn receive<R>(reader: &mut R) -> Result<Value, DynamoError>
where
    R: Stream<Item = Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    loop {
        match reader.next().await {
            Some(Ok(Message::Text(text))) => {
                return serde_json::from_str(&text)
                    .map_err(|_| engine_shutdown("ASR upstream sent invalid JSON"));
            }
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
            _ => {
                return Err(engine_shutdown(
                    "ASR WebSocket closed or sent a non-text event",
                ));
            }
        }
    }
}

async fn emit(output: &mpsc::Sender<Value>, event: Value) -> Result<(), DynamoError> {
    output
        .send(event)
        .await
        .map_err(|_| dynamo_sidecar_common::cancelled("ASR response closed"))
}

fn completed(upstream: &Value, item: &str, audio_bytes: usize) -> Result<Value, DynamoError> {
    let invalid = || engine_shutdown("malformed ASR completion");
    let text = upstream["text"].as_str().ok_or_else(invalid)?;
    let usage = if upstream["usage"].is_null() {
        json!({"type": "duration", "seconds": audio_bytes as f64 / (OPENAI_PCM_RATE * 2) as f64})
    } else {
        let count = |key: &str| {
            upstream["usage"][key]
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(invalid)
        };
        let input = count("prompt_tokens")?;
        let output = count("completion_tokens")?;
        let total = input.checked_add(output).ok_or_else(invalid)?;
        json!({"type": "tokens", "input_tokens": input, "output_tokens": output,
            "total_tokens": total})
    };
    Ok(event(
        "conversation.item.input_audio_transcription.completed",
        json!({
            "item_id": item, "content_index": 0, "transcript": text, "logprobs": null, "usage": usage
        }),
    ))
}

fn error_event(error: DynamoError, client_event_id: Option<&str>) -> Value {
    let invalid = error.error_type() == ErrorType::Backend(BackendError::InvalidArgument);
    event(
        "error",
        json!({"error": {
            "type": if invalid { "invalid_request_error" } else { "server_error" },
            "code": if invalid { "invalid_asr_request" } else { "asr_error" },
            "message": error.to_string(), "event_id": client_event_id
        }}),
    )
}

fn event(kind: &str, mut value: Value) -> Value {
    value["type"] = kind.into();
    value["event_id"] = format!("event_{}", uuid::Uuid::new_v4().simple()).into();
    value
}

fn allowed(value: &Value, fields: &[&str]) -> Result<(), DynamoError> {
    let object = value
        .as_object()
        .ok_or_else(|| invalid_argument("ASR event and session fields must be objects"))?;
    if object
        .iter()
        .any(|(key, value)| !value.is_null() && !fields.contains(&key.as_str()))
    {
        return Err(invalid_argument("unsupported ASR session or event option"));
    }
    Ok(())
}

fn validate_session<'a>(request: &Value, models: &'a EngineConfig) -> Result<&'a str, DynamoError> {
    allowed(request, &["type", "event_id", "session"])?;
    let session = &request["session"];
    allowed(session, &["type", "audio"])?;
    let input = &session["audio"]["input"];
    allowed(&session["audio"], &["input"])?;
    allowed(
        input,
        &[
            "format",
            "transcription",
            "noise_reduction",
            "turn_detection",
        ],
    )?;
    allowed(&input["format"], &["type", "rate"])?;
    let transcription = &input["transcription"];
    allowed(transcription, &["model", "language", "prompt"])?;
    if request["type"] != "session.update"
        || session["type"] != "transcription"
        || input["format"]["type"] != "audio/pcm"
        || input["format"]["rate"] != OPENAI_PCM_RATE
    {
        return Err(invalid_argument(
            "ASR requires a transcription session for the served model with mono PCM16 at 24000 Hz",
        ));
    }
    // Retain the bundled client's default hint; vLLM's transcription protocol
    // does not expose a language-selection or prompt command.
    if (!transcription["language"].is_null() && transcription["language"] != "en")
        || (!transcription["prompt"].is_null() && transcription["prompt"] != "")
        || !input["noise_reduction"].is_null()
        || !input["turn_detection"].is_null()
    {
        return Err(invalid_argument(
            "ASR supports only the default language hint, no prompt/noise reduction, and manual turn detection",
        ));
    }
    std::iter::once(&models.model)
        .chain(&models.model_aliases)
        .map(String::as_str)
        .find(|name| Some(*name) == transcription["model"].as_str())
        .ok_or_else(|| invalid_argument("ASR requires a transcription model served by this worker"))
}

fn tls_connector() -> Result<Connector, DynamoError> {
    let certs = rustls_native_certs::load_native_certs().certs;
    if certs.is_empty() {
        return Err(cannot_connect(
            "no native root certificates available for ASR",
        ));
    }
    let mut roots = rustls::RootCertStore::empty();
    roots.add_parsable_certificates(certs);
    let provider = rustls::crypto::CryptoProvider::get_default()
        .cloned()
        .unwrap_or_else(|| Arc::new(rustls::crypto::ring::default_provider()));
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|_| cannot_connect("ASR TLS setup failed"))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Connector::Rustls(Arc::new(config)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn waiting_to_speak_does_not_time_out_the_session() {
        let mut requests = async_stream::stream! {
            tokio::time::sleep(IO_TIMEOUT + Duration::from_secs(1)).await;
            yield json!({"type": "input_audio_buffer.append", "audio": "AAA="});
            yield json!({"type": "input_audio_buffer.commit"});
        }
        .boxed();
        let input = Input::default();
        read_input(&mut requests, &input).await.unwrap();
        assert!(input.committed.is_cancelled());
    }

    #[tokio::test(start_paused = true)]
    async fn capture_still_times_out_after_audio_is_appended() {
        let mut requests = futures::stream::iter([json!({
            "type": "input_audio_buffer.append", "audio": "AAA="
        })])
        .chain(futures::stream::pending())
        .boxed();
        let error = read_input(&mut requests, &Input::default())
            .await
            .unwrap_err();
        assert_eq!(error["error"]["type"], "server_error");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("ASR input audio timed out")
        );
    }

    #[tokio::test]
    async fn unknown_upstream_model_reports_configuration_error() {
        let upstream = json!({"type":"error", "code":"model_not_found", "error":"unknown ID"});
        let mut reader = futures::stream::iter([Ok(Message::text(upstream.to_string()))]);
        let (output, _receiver) = mpsc::channel(1);
        let error = read_transcript(&mut reader, &Input::default(), &output, "item")
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("does not serve the configured ASR model")
        );
    }

    #[test]
    fn transcription_scope_rejects_unsupported_options() {
        let session = json!({"type": "session.update", "session": {
            "type": "transcription", "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"model": "model", "language": "en"},
                "turn_detection": null, "noise_reduction": null
            }}
        }});
        let models = EngineConfig {
            model: "model".into(),
            model_aliases: vec!["alias".into()],
            ..Default::default()
        };
        assert_eq!(validate_session(&session, &models).unwrap(), "model");
        let mut aliased = session.clone();
        aliased["session"]["audio"]["input"]["transcription"]["model"] = json!("alias");
        assert_eq!(validate_session(&aliased, &models).unwrap(), "alias");
        for (path, value) in [
            ("/session/audio/input/format/rate", json!(16000)),
            ("/session/audio/input/transcription/model", json!("other")),
            ("/session/audio/input/transcription/language", json!("fr")),
            (
                "/session/audio/input/turn_detection",
                json!({"type": "server_vad"}),
            ),
        ] {
            let mut invalid = session.clone();
            *invalid.pointer_mut(path).unwrap() = value;
            assert!(validate_session(&invalid, &models).is_err(), "{path}");
        }
        let mut invalid = session;
        invalid["session"]["include"] = json!(["item.input_audio_transcription.logprobs"]);
        assert!(validate_session(&invalid, &models).is_err());
    }

    #[test]
    fn completion_usage_round_trips_through_the_public_schema() {
        for usage in [
            Value::Null,
            json!({"prompt_tokens": 9, "completion_tokens": 3}),
        ] {
            let output =
                completed(&json!({"text": "hello", "usage": usage}), "item", 9_600).unwrap();
            if usage.is_null() {
                assert_eq!(output["usage"], json!({"type": "duration", "seconds": 0.2}));
            } else {
                assert_eq!(output["usage"]["total_tokens"], 12);
                assert!(output["usage"].get("input_token_details").is_none());
            }
            serde_json::from_value::<dynamo_protocols::types::realtime::RealtimeServerEvent>(
                output,
            )
            .unwrap();
        }
        assert!(completed(&json!({"text": "hello", "usage": {}}), "item", 0).is_err());
        assert!(
            completed(
                &json!({"text": "hello", "usage": {
                    "prompt_tokens": u32::MAX, "completion_tokens": 1
                }}),
                "item",
                0
            )
            .is_err()
        );
    }
}
