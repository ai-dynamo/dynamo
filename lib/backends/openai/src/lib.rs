// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A direct-mode engine for one model served by an OpenAI-compatible HTTP server.

use std::sync::OnceLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use dynamo_backend_common::{
    BackendError, DynamoError, EngineConfig, ErrorType, GenerateContext, RawEngine,
    direct::RAW_ENDPOINT_METADATA_KEY,
    error::{
        backend_error, cannot_connect, connection_timeout, invalid_argument, stream_incomplete,
    },
};
use dynamo_frontend_protocols::codec::SseLineCodec;
use futures::{Stream, StreamExt, TryStreamExt, stream::BoxStream};
use reqwest::{Client, Response, StatusCode, Url};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio_util::{codec::FramedRead, io::StreamReader};

pub mod plugin;

const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const PROBE_INTERVAL: Duration = Duration::from_secs(10);

/// Canonical API root, including the trailing slash for relative URL joins.
pub fn normalize_url(url: &str) -> anyhow::Result<Url> {
    let mut base = Url::parse(url)?;
    anyhow::ensure!(
        matches!(base.scheme(), "http" | "https")
            && base.has_host()
            && base.username().is_empty()
            && base.password().is_none()
            && base.query().is_none()
            && base.fragment().is_none()
            && matches!(base.path(), "/" | "/v1" | "/v1/"),
        "expected an HTTP(S) server URL with an optional /v1 path and no credentials, query or fragment"
    );
    base.set_path("/v1/");
    Ok(base)
}

/// One connection pool per engine URL, shared across probes and requests.
pub struct OpenAiEngine {
    base: Url,
    client: Client,
    model: OnceLock<String>,
}

#[derive(Deserialize)]
struct Models {
    data: Vec<Model>,
}

#[derive(Deserialize)]
struct Model {
    id: String,
}

impl Models {
    fn single_id(self, registered: Option<&str>) -> Result<String, DynamoError> {
        let [model]: [Model; 1] = self
            .data
            .try_into()
            .map_err(|_| invalid_argument("expected exactly one model from /v1/models"))?;
        if model.id.trim().is_empty() {
            return Err(invalid_argument("empty model ID from /v1/models"));
        }
        if registered.is_some_and(|id| id != model.id) {
            return Err(invalid_argument("registered model changed in /v1/models"));
        }
        Ok(model.id)
    }
}

impl OpenAiEngine {
    pub fn new(url: &str) -> anyhow::Result<Self> {
        let base = normalize_url(url)?;
        let client = Client::builder()
            .connect_timeout(PROBE_TIMEOUT)
            .read_timeout(Duration::from_secs(300))
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()?;
        Ok(Self {
            base,
            client,
            model: OnceLock::new(),
        })
    }

    async fn probe(&self) -> Result<String, DynamoError> {
        let response = self
            .client
            .get(self.base.join("models").expect("static path"))
            .timeout(PROBE_TIMEOUT)
            .send()
            .await
            .map_err(transport_error)?;
        check_status(&response)?;
        let models = response.json::<Models>().await.map_err(transport_error)?;
        models.single_id(self.model.get().map(String::as_str))
    }
}

fn transport_error(error: reqwest::Error) -> DynamoError {
    if error.is_timeout() {
        connection_timeout("OpenAI upstream timed out")
    } else if error.is_connect() {
        cannot_connect("could not connect to OpenAI upstream")
    } else {
        stream_incomplete(format!("OpenAI transport failure: {}", error.without_url()))
    }
}

fn check_status(response: &Response) -> Result<(), DynamoError> {
    let status = response.status();
    if status.is_success() {
        return Ok(());
    }
    let kind = match status {
        StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE => {
            BackendError::WorkerOverloaded
        }
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY => BackendError::InvalidArgument,
        StatusCode::REQUEST_TIMEOUT | StatusCode::GATEWAY_TIMEOUT => BackendError::ResponseTimeout,
        _ => BackendError::Unknown,
    };
    Err(backend_error(
        kind,
        format!("OpenAI upstream returned HTTP {status}"),
    ))
}

#[async_trait]
impl RawEngine for OpenAiEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        let id = self.probe().await?;
        let model = self.model.get_or_init(|| id).clone();
        Ok(EngineConfig {
            model,
            ..Default::default()
        })
    }

    async fn engine_lost(&self) -> DynamoError {
        loop {
            tokio::time::sleep(PROBE_INTERVAL).await;
            if let Err(error) = self.probe().await {
                return error;
            }
        }
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }

    async fn generate(
        &self,
        mut request: Value,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<Value, DynamoError>>, DynamoError> {
        let model = self
            .model
            .get()
            .ok_or_else(|| cannot_connect("OpenAI engine has not started"))?;
        let endpoint = ctx
            .metadata()
            .get(RAW_ENDPOINT_METADATA_KEY)
            .ok_or_else(|| invalid_argument("missing direct endpoint"))?;
        let path = prepare_request(&mut request, model, endpoint)?;
        let url = self.base.join(path).expect("static path");
        let post = self.client.post(url).json(&request).send();
        let speech = (path == "audio/speech").then(|| {
            (
                ctx.id().to_owned(),
                request["model"].take(),
                request["response_format"].take(),
            )
        });
        drop(request);
        let response = tokio::select! {
            biased;
            _ = cancelled(&ctx) => return Err(backend_error(BackendError::Cancelled, "OpenAI request cancelled")),
            result = post => result.map_err(transport_error)?,
        };
        if matches!(
            response.status(),
            StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED | StatusCode::NOT_IMPLEMENTED
        ) {
            let message = format!(
                "OpenAI upstream rejected POST /v1/{path} (HTTP {})",
                response.status()
            );
            return Err(DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                .message(&message)
                .public_message(message)
                .build());
        }
        check_status(&response)?;

        // The stream owns the HTTP response. Stopping or dropping it releases
        // the connection without a forwarding task or an unbounded queue.
        let stop = async move { cancelled(&ctx).await };
        if let Some((id, model, format)) = speech {
            let audio = speech_stream(response, id, model, format);
            Ok(audio.take_until(stop).boxed())
        } else {
            let body = StreamReader::new(response.bytes_stream().map_err(std::io::Error::other));
            Ok(completion_stream(body).take_until(stop).boxed())
        }
    }
}

async fn cancelled(ctx: &GenerateContext) {
    tokio::select! {
        _ = ctx.stopped() => {},
        _ = ctx.killed() => {},
    }
}

fn prepare_request(
    request: &mut Value,
    model: &str,
    endpoint: &str,
) -> Result<&'static str, DynamoError> {
    let fields = request
        .as_object_mut()
        .ok_or_else(|| invalid_argument("expected an OpenAI request object"))?;
    if fields.get("model").and_then(Value::as_str) != Some(model) {
        return Err(invalid_argument(
            "request model does not match the registered OpenAI model",
        ));
    }
    fields.remove("nvext");
    let path = match endpoint {
        "chat" => {
            if let Some(args) = fields.remove("chat_template_args") {
                fields.insert("chat_template_kwargs".into(), args);
            }
            "chat/completions"
        }
        "completion" => "completions",
        "audios" => {
            prepare_speech(fields)?;
            return Ok("audio/speech");
        }
        _ => return Err(invalid_argument("unsupported OpenAI endpoint")),
    };

    // The frontend folds deltas into a unary response when requested.
    if fields.insert("stream".into(), Value::Bool(true)) != Some(Value::Bool(true)) {
        fields.insert("stream_options".into(), json!({"include_usage": true}));
    }
    Ok(path)
}

fn prepare_speech(fields: &mut serde_json::Map<String, Value>) -> Result<(), DynamoError> {
    if fields
        .remove("data_source")
        .as_ref()
        .and_then(Value::as_str)
        == Some("url")
    {
        return Err(invalid_argument(
            "OpenAI speech requires binary audio delivery",
        ));
    }
    if let Some(Value::Object(mut extra)) = fields.remove("extra_args")
        && let Some(Value::Object(passthrough)) = extra.remove("media_passthrough")
    {
        for (key, value) in passthrough {
            if fields.contains_key(&key)
                || matches!(key.as_str(), "nvext" | "data_source" | "extra_args")
            {
                return Err(invalid_argument(
                    "speech extension conflicts with a request field",
                ));
            }
            fields.insert(key, value);
        }
    }
    if fields
        .get("stream_format")
        .is_some_and(|format| format != "audio")
    {
        return Err(invalid_argument(
            "OpenAI speech requires stream_format=audio",
        ));
    }
    // The Dynamo default is WAV, while some upstreams default to MP3.
    fields
        .entry("response_format")
        .or_insert_with(|| "wav".into());
    Ok(())
}

fn completion_stream(
    reader: impl tokio::io::AsyncRead + Unpin,
) -> impl Stream<Item = Result<Value, DynamoError>> {
    async_stream::try_stream! {
        let mut events = FramedRead::new(reader, SseLineCodec::new());
        // SseLineCodec consumes [DONE]. Require a terminal choice so that a
        // connection lost mid-generation cannot silently truncate the output.
        let mut finished = false;
        while let Some(event) = events.next().await {
            let event = event.map_err(|_| stream_incomplete("invalid OpenAI event stream"))?;
            if event.event.as_deref() == Some("error") {
                Err(stream_incomplete("OpenAI upstream sent an error event"))?;
            }
            let Some(data) = event.data else { continue };
            let chunk: Value = serde_json::from_str(&data)
                .map_err(|_| stream_incomplete("invalid JSON in OpenAI event"))?;
            if chunk.get("error").is_some_and(|e| !e.is_null()) {
                Err(stream_incomplete("OpenAI upstream reported a generation error"))?;
            }
            // Transformers Serve closes the SSE stream after the terminal choice.
            if let Some(choices) = chunk["choices"].as_array().filter(|c| !c.is_empty()) {
                finished = choices.iter().all(|choice| choice["finish_reason"].is_string());
            }
            yield chunk;
        }
        if !finished {
            Err(stream_incomplete("OpenAI event stream ended before the final choice"))?;
        }
    }
}

fn speech_stream(
    response: Response,
    id: String,
    model: Value,
    format: Value,
) -> impl Stream<Item = Result<Value, DynamoError>> {
    async_stream::try_stream! {
        let mime = response.headers().get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(';').next())
            .unwrap_or_default();
        if !mime.starts_with("audio/") && mime != "application/octet-stream" {
            Err(stream_incomplete("expected binary audio from OpenAI speech"))?;
        }
        let created = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
        let mut body = response.bytes_stream();
        let mut received = false;
        while let Some(chunk) = body.next().await {
            let chunk = chunk.map_err(transport_error)?;
            if chunk.is_empty() { continue; }
            let mut item = json!({
                "id": id, "model": model, "created": created,
                "data": [{"output_format": format}]
            });
            item["data"][0]["b64_json"] = Value::String(STANDARD.encode(chunk));
            received = true;
            yield item;
        }
        if !received {
            Err(stream_incomplete("empty OpenAI speech response"))?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_frontend_protocols::openai::audios::NvAudioSpeechResponse;
    use futures::stream;

    #[test]
    fn canonical_api_root() {
        let root = normalize_url("https://HOST:443").unwrap();
        assert_eq!(root.as_str(), "https://host/v1/");
        assert_eq!(root, normalize_url("https://host/v1").unwrap());
        for url in [
            "unix:///tmp/test",
            "http://host/v1/models",
            "https://user:pass@host",
            "http://host?key=value",
            "http://host/v1/#fragment",
        ] {
            assert!(normalize_url(url).is_err());
        }
    }

    #[test]
    fn probes_require_one_stable_model_id() {
        let models = |ids: &[&str]| Models {
            data: ids.iter().map(|id| Model { id: (*id).into() }).collect(),
        };
        assert_eq!(models(&["a"]).single_id(None).unwrap(), "a");
        assert_eq!(models(&["a"]).single_id(Some("a")).unwrap(), "a");
        assert!(models(&["b"]).single_id(Some("a")).is_err());
        for ids in [&[][..], &[" "], &["a", "b"]] {
            assert!(models(ids).single_id(None).is_err());
            assert!(models(ids).single_id(Some("a")).is_err());
        }
    }

    #[test]
    fn typed_requests_preserve_stream_options_and_audio_passthrough() {
        use dynamo_frontend_protocols::openai::{
            audios::NvCreateAudioSpeechRequest, chat_completions::NvCreateChatCompletionRequest,
            completions::NvCreateCompletionRequest,
        };

        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model":"org/model", "messages":[{"role":"user","content":"hello"}],
            "stream":false, "chat_template_kwargs":{"enable_thinking":false}
        }))
        .unwrap();
        let mut chat = serde_json::to_value(request).unwrap();
        assert_eq!(
            prepare_request(&mut chat, "org/model", "chat").unwrap(),
            "chat/completions"
        );
        assert_eq!(chat["stream"], true);
        assert_eq!(chat["stream_options"]["include_usage"], true);
        assert_eq!(chat["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(chat["messages"][0]["content"], "hello");

        let request: NvCreateCompletionRequest = serde_json::from_value(json!({
            "model":"org/model","prompt":"abc","stream":true,"stream_options":{"include_usage":false}
        })).unwrap();
        let mut completion = serde_json::to_value(request).unwrap();
        assert_eq!(
            prepare_request(&mut completion, "org/model", "completion").unwrap(),
            "completions"
        );
        assert_eq!(completion["stream_options"]["include_usage"], false);

        let mut request: NvCreateAudioSpeechRequest = serde_json::from_value(json!({
            "model":"org/model", "input":"abc","data_source":"b64_json", "nvext":{}, "language_id":1,
            "voice":null, "response_format":null
        })).unwrap();
        request.nest_passthrough();
        let mut speech = serde_json::to_value(request).unwrap();
        assert_eq!(
            prepare_request(&mut speech, "org/model", "audios").unwrap(),
            "audio/speech"
        );
        assert_eq!(
            speech,
            json!({
                "model":"org/model","input":"abc","language_id":1,"response_format":"wav","speed":1.0
            })
        );
    }

    #[test]
    fn route_comes_from_dispatch_even_when_fields_overlap() {
        let mut request = json!({"model":"m","input":"abc","prompt":"foo"});
        assert_eq!(
            prepare_request(&mut request, "m", "audios").unwrap(),
            "audio/speech"
        );
        assert!(prepare_request(&mut request, "m", "embedding").is_err());
    }

    #[test]
    fn refuses_model_overrides_and_unsupported_audio_delivery() {
        for mut unsupported in [
            json!({"model":"m","input":"abc", "data_source":"url"}),
            json!({"model":"m","input":"abc", "extra_args":{"media_passthrough":{"stream_format":"sse"}}}),
            json!({"model":"m","input":"abc", "extra_args":{"media_passthrough":{"model":"other"}}}),
            json!({"model":"m","input":"abc", "extra_args":{"media_passthrough":{"input":"other"}}}),
            json!({"model":"other","input":"abc"}),
            json!({"input":"abc"}),
        ] {
            assert!(prepare_request(&mut unsupported, "m", "audios").is_err());
        }
    }

    #[tokio::test]
    async fn completion_accepts_split_events_and_done_marker() {
        let data = b": ping\r\n\r\ndata: {\r\ndata: \"choices\":[{\"finish_reason\":\"stop\"}] }\r\n\r\ndata: [DONE]\n\n";
        let reader = StreamReader::new(stream::iter(data.chunks(3).map(Ok::<_, std::io::Error>)));
        let chunks: Vec<_> = completion_stream(reader).try_collect().await.unwrap();
        assert_eq!(chunks, vec![json!({"choices":[{"finish_reason":"stop"}]})]);
    }

    #[tokio::test]
    async fn transformers_serve_closes_after_the_final_choice() {
        let data = "data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\n";
        let chunks: Vec<_> = completion_stream(data.as_bytes())
            .try_collect()
            .await
            .unwrap();
        assert_eq!(chunks.len(), 1);
    }

    #[tokio::test]
    async fn completion_errors_are_terminal() {
        for event in [
            "data: {}\n\n",
            "data: [DONE]\n\n",
            "data: invalid\n\ndata: [DONE]\n\n",
            "data: {\"error\":{\"message\":\"failed\"}}\n\ndata: [DONE]\n\n",
            "event: error\ndata: {}\n\ndata: [DONE]\n\n",
        ] {
            let chunks = completion_stream(event.as_bytes())
                .collect::<Vec<_>>()
                .await;
            assert!(chunks.last().unwrap().is_err());
        }
    }

    #[tokio::test]
    async fn speech_preserves_binary_chunks_in_the_frontend_wire_format() {
        let body = reqwest::Body::wrap_stream(stream::iter([
            Ok::<_, std::io::Error>(vec![0, 255]),
            Ok(vec![42]),
        ]));
        let response = http::Response::builder()
            .header("Content-Type", "audio/pcm")
            .body(body)
            .unwrap();
        let chunks: Vec<_> =
            speech_stream(response.into(), "id".into(), json!("model"), json!("pcm"))
                .try_collect()
                .await
                .unwrap();
        assert_eq!(chunks.len(), 2);
        let mut bytes = vec![];
        for chunk in chunks {
            let audio: NvAudioSpeechResponse = serde_json::from_value(chunk).unwrap();
            assert_eq!(audio.data[0].output_format, "pcm");
            bytes.extend(
                STANDARD
                    .decode(audio.data[0].b64_json.as_ref().unwrap())
                    .unwrap(),
            );
        }
        assert_eq!(bytes, [0, 255, 42]);
    }

    #[test]
    fn upstream_http_status_is_categorized_without_exposing_body() {
        let response = http::Response::builder()
            .status(429)
            .body("secret")
            .unwrap();
        let err = check_status(&response.into()).unwrap_err();
        assert!(matches!(
            err.error_type(),
            dynamo_backend_common::ErrorType::Backend(BackendError::WorkerOverloaded)
        ));
        assert!(!err.to_string().contains("secret"));
    }
}
