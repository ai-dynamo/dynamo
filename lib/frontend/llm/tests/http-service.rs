// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Error;
use async_stream::stream;
use base64::Engine as _;
use dynamo_discovery::types::openai::audios::OpenAIAudiosStreamingEngine;
use dynamo_discovery::types::openai::chat_completions::OpenAIChatCompletionsStreamingEngine;
use dynamo_error::http::HttpError;
use dynamo_frontend_protocols::{
    Annotated,
    annotations::LLMMetricAnnotation,
    codec::SseLineCodec,
    convert_sse_stream,
    nvext::NvExt,
    openai::{
        audios::{AudioData, NvAudioSpeechResponse, NvCreateAudioSpeechRequest},
        chat_completions::{NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse},
        completions::{NvCreateCompletionRequest, NvCreateCompletionResponse},
    },
};
use dynamo_llm::http::service::service_v2::{BackendErrorCheck, HttpService};
use dynamo_metrics::request::{Endpoint, ErrorType, Metrics, RequestType, Status};
use dynamo_model_card::{endpoint_type::EndpointType, model_card::ModelDeploymentCard};
use dynamo_runtime::metrics::prometheus_names::{frontend_service, name_prefix};
use dynamo_runtime::{
    CancellationToken,
    error::{DynamoError, ErrorType as DynamoErrorType},
    pipeline::{
        AsyncEngine, AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn, async_trait,
    },
};
use futures::StreamExt;
use prometheus::{Registry, proto::MetricType};
use reqwest::StatusCode;
use std::{
    io::Cursor,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use tokio::time::timeout;
use tokio_util::codec::FramedRead;

#[path = "common/ports.rs"]
mod ports;
use ports::bind_random_port;

#[allow(dead_code)]
#[path = "common/http_harness.rs"]
mod http_harness;
#[allow(dead_code)]
#[path = "common/scripted_chat_engine.rs"]
mod scripted_chat_engine;

struct CounterEngine {}

#[derive(Default)]
struct NvExtCaptureEngine {
    nvext: std::sync::Mutex<Option<Option<NvExt>>>,
    messages: std::sync::Mutex<Option<serde_json::Value>>,
}

impl NvExtCaptureEngine {
    fn take_nvext(&self) -> Option<NvExt> {
        self.nvext
            .lock()
            .unwrap()
            .take()
            .expect("engine did not receive a request")
    }
}

struct FirstTokenGateEngine {
    release: Arc<tokio::sync::Notify>,
}

fn audio_response(
    request_id: &str,
    model: &str,
    output_format: &str,
    bytes: &[u8],
    status: &str,
) -> Annotated<NvAudioSpeechResponse> {
    Annotated::from_data(NvAudioSpeechResponse {
        id: request_id.to_string(),
        object: "audio.speech".to_string(),
        model: model.to_string(),
        status: status.to_string(),
        progress: 100,
        created: 0,
        data: vec![AudioData {
            output_format: output_format.to_string(),
            url: None,
            b64_json: Some(base64::engine::general_purpose::STANDARD.encode(bytes)),
        }],
        error: None,
        inference_time_s: None,
    })
}

#[derive(Default)]
struct ChunkedAudioEngine {
    release: Arc<tokio::sync::Notify>,
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateAudioSpeechRequest>,
        ManyOut<Annotated<NvAudioSpeechResponse>>,
        Error,
    > for ChunkedAudioEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateAudioSpeechRequest>,
    ) -> Result<ManyOut<Annotated<NvAudioSpeechResponse>>, Error> {
        let (request, context) = request.transfer(());
        let ctx = context.context();
        let response_ctx = ctx.clone();
        let request_id = ctx.id().to_string();
        assert_eq!(
            request
                .nvext
                .and_then(|nvext| nvext.frontend_accepts_audio_chunks),
            Some(true)
        );
        let model = request.model.unwrap_or_default();
        let release = self.release.clone();
        let stream = stream! {
            yield audio_response(&request_id, &model, "pcm", b"first-", "in_progress");
            release.notified().await;
            yield audio_response(&request_id, &model, "pcm", b"second", "completed");
        };

        Ok(ResponseStream::new(Box::pin(stream), response_ctx))
    }
}

#[derive(Default)]
struct CompleteAudioEngine {
    waiting: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateAudioSpeechRequest>,
        ManyOut<Annotated<NvAudioSpeechResponse>>,
        Error,
    > for CompleteAudioEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateAudioSpeechRequest>,
    ) -> Result<ManyOut<Annotated<NvAudioSpeechResponse>>, Error> {
        let (request, context) = request.transfer(());
        let ctx = context.context();
        let response_ctx = ctx.clone();
        let request_id = ctx.id().to_string();
        assert_ne!(
            request
                .nvext
                .as_ref()
                .and_then(|nvext| nvext.frontend_accepts_audio_chunks),
            Some(true)
        );
        let output_format = request.response_format.unwrap_or_else(|| "wav".to_string());
        let model = request.model.unwrap_or_default();
        let waiting = self.waiting.clone();
        let release = self.release.clone();
        let stream = stream! {
            yield Annotated::from_data(NvAudioSpeechResponse::empty());
            waiting.notify_one();
            release.notified().await;
            yield audio_response(
                &request_id,
                &model,
                &output_format,
                b"complete-audio",
                "completed",
            );
        };

        Ok(ResponseStream::new(Box::pin(stream), response_ctx))
    }
}

#[derive(Default)]
struct FirstAudioGateEngine {
    started: Arc<tokio::sync::Notify>,
    cancelled: Arc<tokio::sync::Notify>,
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateAudioSpeechRequest>,
        ManyOut<Annotated<NvAudioSpeechResponse>>,
        Error,
    > for FirstAudioGateEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateAudioSpeechRequest>,
    ) -> Result<ManyOut<Annotated<NvAudioSpeechResponse>>, Error> {
        let (_request, context) = request.transfer(());
        let ctx = context.context();
        let response_ctx = ctx.clone();
        let started = self.started.clone();
        let cancelled = self.cancelled.clone();
        let stream = stream! {
            started.notify_one();
            ctx.stopped().await;
            cancelled.notify_one();
            yield Annotated::from_data(NvAudioSpeechResponse::empty());
        };

        Ok(ResponseStream::new(Box::pin(stream), response_ctx))
    }
}

async fn start_audio_service(
    engine: OpenAIAudiosStreamingEngine,
) -> (
    u16,
    CancellationToken,
    tokio::task::JoinHandle<anyhow::Result<()>>,
) {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder().port(port).build().unwrap();
    service
        .enable_model_endpoint(EndpointType::Audios, true)
        .unwrap();
    let card = ModelDeploymentCard::with_name_only("audio-model");
    service
        .state_clone()
        .manager()
        .add_audios_model("audio-model", card.mdcsum(), engine)
        .unwrap();

    let token = CancellationToken::new();
    let task = service.spawn_with_listener(token.clone(), listener).await;
    wait_for_service_ready(port).await;
    (port, token, task)
}

// Add a new long-running test engine
struct LongRunningEngine {
    delay_ms: u64,
    started: Arc<AtomicBool>,
    cancelled: Arc<AtomicBool>,
    started_notify: Arc<tokio::sync::Notify>,
    cancelled_notify: Arc<tokio::sync::Notify>,
}

impl LongRunningEngine {
    fn new(delay_ms: u64) -> Self {
        Self {
            delay_ms,
            started: Arc::new(AtomicBool::new(false)),
            cancelled: Arc::new(AtomicBool::new(false)),
            started_notify: Arc::new(tokio::sync::Notify::new()),
            cancelled_notify: Arc::new(tokio::sync::Notify::new()),
        }
    }

    async fn wait_for_started(&self) {
        wait_for_signal(&self.started, &self.started_notify, "engine start").await;
    }

    async fn wait_for_cancellation(&self) {
        wait_for_signal(
            &self.cancelled,
            &self.cancelled_notify,
            "engine cancellation",
        )
        .await;
    }
}

async fn wait_for_signal(flag: &AtomicBool, notify: &tokio::sync::Notify, signal: &str) {
    timeout(std::time::Duration::from_secs(3), async {
        while !flag.load(Ordering::Acquire) {
            notify.notified().await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {signal}"));
}

struct StreamCancellationGuard {
    cancelled: Arc<AtomicBool>,
    cancelled_notify: Arc<tokio::sync::Notify>,
    completed: bool,
}

impl Drop for StreamCancellationGuard {
    fn drop(&mut self) {
        if self.completed {
            return;
        }

        self.cancelled.store(true, Ordering::Release);
        self.cancelled_notify.notify_one();
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for FirstTokenGateEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        let (request, context) = request.transfer(());
        let ctx = context.context();
        let mut generator = request.response_generator(ctx.id().to_string());
        let release = self.release.clone();

        let stream = stream! {
            release.notified().await;
            let output = generator.create_choice(0, Some("choice 0".to_string()), None, None);
            yield Annotated::from_data(output);
        };

        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for CounterEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        let (request, context) = request.transfer(());
        let ctx = context.context();

        // ALLOW: max_tokens is deprecated in favor of completion_usage_tokens
        #[allow(deprecated)]
        let max_tokens = request.inner.max_tokens.unwrap_or(0) as u64;

        // let generator = NvCreateChatCompletionStreamResponse::generator(request.model.clone());
        let mut generator = request.response_generator(ctx.id().to_string());

        let stream = stream! {
            // Emit the first token immediately so the frontend's initial
            // stream-peek (check_for_backend_error) unblocks quickly — this
            // matches real engines (TTFT < 1s) rather than pathologically
            // delaying every event by max_tokens ms.
            let first = generator.create_choice(0, Some("choice 0".to_string()), None, None);
            yield Annotated::from_data(first);

            tokio::time::sleep(std::time::Duration::from_millis(max_tokens)).await;
            for i in 1..10 {
                let output = generator.create_choice(i, Some(format!("choice {i}")), None, None);

                yield Annotated::from_data(output);
            }
        };

        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for NvExtCaptureEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        self.nvext.lock().unwrap().replace(request.nvext.clone());
        self.messages
            .lock()
            .unwrap()
            .replace(serde_json::to_value(&request.inner.messages)?);
        CounterEngine {}.generate(request).await
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for LongRunningEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        let (_request, context) = request.transfer(());
        let ctx = context.context();

        tracing::info!(
            "LongRunningEngine: Starting generation with {}ms delay",
            self.delay_ms
        );

        let started = self.started.clone();
        let cancelled = self.cancelled.clone();
        let started_notify = self.started_notify.clone();
        let cancelled_notify = self.cancelled_notify.clone();
        let delay_ms = self.delay_ms;

        let ctx_clone = ctx.clone();
        let stream = async_stream::stream! {
            let mut cancellation_guard = StreamCancellationGuard {
                cancelled,
                cancelled_notify,
                completed: false,
            };
            started.store(true, Ordering::Release);
            started_notify.notify_one();

            tokio::select! {
                _ = tokio::time::sleep(std::time::Duration::from_millis(delay_ms)) => {
                    cancellation_guard.completed = true;
                }
                _ = ctx_clone.stopped() => {}
            }

            yield Annotated::<NvCreateChatCompletionStreamResponse>::from_annotation("event.dynamo.test.sentinel", &"DONE".to_string()).expect("Failed to create annotated response");
        };

        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

struct AlwaysFailEngine {}

const INVALID_ARGUMENT_MESSAGE: &str =
    "Received multimodal data but multimodal processing is not enabled";

/// Engine that yields a single `Backend(InvalidArgument)` error frame as the
/// first stream event after `delay` — modeling a text-only model refusing
/// multimodal input. A non-zero delay models a backend that fails only after
/// the frontend's bounded peek window has elapsed.
struct InvalidArgumentEngine {
    delay: std::time::Duration,
}

/// Engine that rejects during request admission, before a response stream exists.
struct AdmissionInvalidArgumentEngine {}

fn invalid_argument_error_frame<T>() -> Annotated<T> {
    use dynamo_runtime::error::{BackendError, ErrorType as DynErrorType};
    Annotated {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: None,
        error: Some(
            DynamoError::builder()
                .error_type(DynErrorType::Backend(BackendError::InvalidArgument))
                .message(INVALID_ARGUMENT_MESSAGE)
                .public_message(INVALID_ARGUMENT_MESSAGE)
                .build(),
        ),
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for InvalidArgumentEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        let (_request, context) = request.transfer(());
        let ctx = context.context();
        let delay = self.delay;
        let stream = stream! {
            tokio::time::sleep(delay).await;
            yield invalid_argument_error_frame();
        };
        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateCompletionRequest>,
        ManyOut<Annotated<NvCreateCompletionResponse>>,
        Error,
    > for InvalidArgumentEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateCompletionResponse>>, Error> {
        let (_request, context) = request.transfer(());
        let ctx = context.context();
        let delay = self.delay;
        let stream = stream! {
            tokio::time::sleep(delay).await;
            yield invalid_argument_error_frame();
        };
        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for AdmissionInvalidArgumentEngine
{
    async fn generate(
        &self,
        _request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        Err(DynamoError::builder()
            .error_type(DynamoErrorType::InvalidArgument)
            .message("request exceeds strict token budget")
            .public_message("request exceeds strict token budget")
            .build()
            .into())
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for AlwaysFailEngine
{
    async fn generate(
        &self,
        _request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        Err(HttpError {
            code: 403,
            message: "Always fail".to_string(),
        })?
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateCompletionRequest>,
        ManyOut<Annotated<NvCreateCompletionResponse>>,
        Error,
    > for AlwaysFailEngine
{
    async fn generate(
        &self,
        _request: SingleIn<NvCreateCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateCompletionResponse>>, Error> {
        Err(HttpError {
            code: 401,
            message: "Always fail".to_string(),
        })?
    }
}

fn compare_counter(
    metrics: &Metrics,
    model: &str,
    endpoint: &Endpoint,
    request_type: &RequestType,
    status: &Status,
    error_type: &ErrorType,
    expected: u64,
) {
    assert_eq!(
        metrics.get_request_counter(model, endpoint, request_type, status, error_type),
        expected,
        "model: {}, endpoint: {:?}, request_type: {:?}, status: {:?}, error_type: {:?}",
        model,
        endpoint.as_str(),
        request_type.as_str(),
        status.as_str(),
        error_type.as_str()
    );
}

fn compute_index(endpoint: &Endpoint, request_type: &RequestType, status: &Status) -> usize {
    let endpoint = match endpoint {
        Endpoint::Completions => 0,
        Endpoint::ChatCompletions => 1,
        Endpoint::Embeddings => todo!(),
        Endpoint::Classify => todo!(),
        Endpoint::Rerank => todo!(),
        Endpoint::Pooling => todo!(),
        Endpoint::Responses => todo!(),
        Endpoint::AnthropicMessages => todo!(),
        Endpoint::Tensor => todo!(),
        Endpoint::Images => todo!(),
        Endpoint::Videos => todo!(),
        Endpoint::Audios => todo!(),
        Endpoint::Transcriptions => todo!(),
        Endpoint::Generate => todo!(),
        Endpoint::SystemOne | Endpoint::Decisions => {
            unreachable!("this fixture indexes only completion endpoints")
        }
    };

    let request_type = match request_type {
        RequestType::Unary => 0,
        RequestType::Stream => 1,
    };

    let status = match status {
        Status::Success => 0,
        Status::Error => 1,
    };

    endpoint * 4 + request_type * 2 + status
}

fn compare_counters(metrics: &Metrics, model: &str, expected: &[u64; 8]) {
    for endpoint in &[Endpoint::Completions, Endpoint::ChatCompletions] {
        for request_type in &[RequestType::Unary, RequestType::Stream] {
            for status in &[Status::Success, Status::Error] {
                let index = compute_index(endpoint, request_type, status);
                let error_type = match status {
                    Status::Success => &ErrorType::None,
                    Status::Error => &ErrorType::Validation, // Test engines return 4xx errors
                };
                compare_counter(
                    metrics,
                    model,
                    endpoint,
                    request_type,
                    status,
                    error_type,
                    expected[index],
                );
            }
        }
    }
}

fn inc_counter(
    endpoint: Endpoint,
    request_type: RequestType,
    status: Status,
    expected: &mut [u64; 8],
) {
    let index = compute_index(&endpoint, &request_type, &status);
    expected[index] += 1;
}

#[tokio::test]
async fn test_zstd_chat_request_body() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_chat_endpoints(true)
        .build()
        .unwrap();
    let card = ModelDeploymentCard::with_name_only("foo");
    service
        .model_manager()
        .add_chat_completions_model("foo", card.mdcsum(), Arc::new(CounterEngine {}))
        .unwrap();

    let token = CancellationToken::new();
    let task = service.spawn_with_listener(token.clone(), listener).await;
    wait_for_service_ready(port).await;

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()
        .unwrap();
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let json = br#"{"model":"foo","messages":[{"role":"user","content":"Hello"}],"max_tokens":3}"#;
    let compressed = zstd::stream::encode_all(json.as_slice(), 0).unwrap();
    for encoding in ["zstd", "Zstd"] {
        let response = client
            .post(&url)
            .header("content-type", "application/json")
            .header("content-encoding", encoding)
            .body(compressed.clone())
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        let response: serde_json::Value = response.json().await.unwrap();
        assert_eq!(response["model"], "foo");
    }

    // Valid JSON padded past the decoded limit. Generate the padding as a stream.
    use std::io::Read as _;
    let limit = dynamo_http_server::request::get_body_limit();
    let padded_json = json
        .as_slice()
        .chain(std::io::repeat(b' ').take(limit as u64));
    let oversized = zstd::stream::encode_all(padded_json, 0).unwrap();
    assert!(oversized.len() < limit);
    let response = client
        .post(&url)
        .header("content-type", "application/json")
        .header("content-encoding", "zstd")
        .body(oversized)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);

    token.cancel();
    timeout(std::time::Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

#[allow(deprecated)]
#[tokio::test]
async fn test_http_service() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_chat_endpoints(true)
        .enable_cmpl_endpoints(true)
        .build()
        .unwrap();
    let state = service.state_clone();
    let manager = state.manager();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task =
        tokio::spawn(async move { service.run_with_listener(token.clone(), listener).await });

    // Wait for the service to be ready before proceeding
    wait_for_service_ready(port).await;

    let registry = Registry::new();

    // TODO: Shouldn't this test know the card before it registers a model?
    let card = ModelDeploymentCard::with_name_only("foo");
    let counter = Arc::new(CounterEngine {});
    let result = manager.add_chat_completions_model("foo", card.mdcsum(), counter);
    assert!(result.is_ok());

    let failure = Arc::new(AlwaysFailEngine {});
    let card = ModelDeploymentCard::with_name_only("bar");
    let result = manager.add_chat_completions_model("bar", card.mdcsum(), failure.clone());
    assert!(result.is_ok());

    let result = manager.add_completions_model("bar", card.mdcsum(), failure);
    assert!(result.is_ok());

    let card = ModelDeploymentCard::with_name_only("invalid-argument");
    let result = manager.add_chat_completions_model(
        "invalid-argument",
        card.mdcsum(),
        Arc::new(AdmissionInvalidArgumentEngine {}),
    );
    assert!(result.is_ok());

    let metrics = state.metrics_clone();
    metrics.register(&registry).unwrap();

    let mut foo_counters = [0u64; 8];
    let mut bar_counters = [0u64; 8];

    compare_counters(&metrics, "foo", &foo_counters);
    compare_counters(&metrics, "bar", &bar_counters);

    let client = reqwest::Client::new();

    let message = dynamo_protocols::types::ChatCompletionRequestMessage::User(
        dynamo_protocols::types::ChatCompletionRequestUserMessage {
            content: dynamo_protocols::types::ChatCompletionRequestUserMessageContent::Text(
                "hi".to_string(),
            ),
            name: None,
        },
    );

    let mut request = dynamo_protocols::types::CreateChatCompletionRequestArgs::default()
        .model("foo")
        .messages(vec![message])
        .build()
        .expect("Failed to build request");

    // let mut request = ChatCompletionRequest::builder()
    //     .model("foo")
    //     .add_user_message("hi")
    //     .build()
    //     .unwrap();

    // ==== ChatCompletions / Stream / Success ====
    request.stream = Some(true);

    // ALLOW: max_tokens is deprecated in favor of completion_usage_tokens
    request.max_tokens = Some(3000);

    let response = client
        .post(format!("http://localhost:{}/v1/chat/completions", port))
        .json(&request)
        .send()
        .await
        .unwrap();

    assert!(response.status().is_success(), "{:?}", response);

    tokio::time::sleep(tokio::time::Duration::from_millis(1000)).await;
    assert_eq!(metrics.get_inflight_count("foo"), 1);

    // process byte stream
    let _ = response.bytes().await.unwrap();

    inc_counter(
        Endpoint::ChatCompletions,
        RequestType::Stream,
        Status::Success,
        &mut foo_counters,
    );
    compare_counters(&metrics, "foo", &foo_counters);
    compare_counters(&metrics, "bar", &bar_counters);

    // check registry and look or the request duration histogram
    let families = registry.gather();
    let histogram_metric_family = families
        .into_iter()
        .find(|m| {
            m.get_name()
                == format!(
                    "{}_{}",
                    name_prefix::FRONTEND,
                    frontend_service::REQUEST_DURATION_SECONDS
                )
        })
        .expect("Histogram metric not found");

    assert_eq!(
        histogram_metric_family.get_field_type(),
        MetricType::HISTOGRAM
    );

    let histogram_metric = histogram_metric_family.get_metric();

    assert_eq!(histogram_metric.len(), 1); // We have one metric with label model

    let metric = &histogram_metric[0];
    let histogram = metric.get_histogram();

    let buckets = histogram.get_bucket();

    let mut found = false;
    let mut expected_count = 0;
    for bucket_idx in 1..buckets.len() {
        if buckets[bucket_idx].get_upper_bound() >= 2.5
            && buckets[bucket_idx - 1].get_upper_bound() < 2.5
        {
            found = true;
            assert_eq!(
                buckets[bucket_idx].get_cumulative_count(),
                1,
                "Observation should be counted in the bucket containing 2.5"
            );
            expected_count = 1;
        } else {
            assert_eq!(
                buckets[bucket_idx].get_cumulative_count(),
                expected_count,
                "No observations should be in this bucket"
            );
        }
    }

    assert!(found, "The expected bucket was not found");
    // ==== ChatCompletions / Stream / Success ====

    // ==== ChatCompletions / Unary / Success ====
    request.stream = Some(false);

    // Use the smallest valid value to keep the CounterEngine delay minimal.
    request.max_tokens = Some(1);

    let future = client
        .post(format!("http://localhost:{}/v1/chat/completions", port))
        .json(&request)
        .send();

    let response = future.await.unwrap();

    assert!(response.status().is_success(), "{:?}", response);
    inc_counter(
        Endpoint::ChatCompletions,
        RequestType::Unary,
        Status::Success,
        &mut foo_counters,
    );
    compare_counters(&metrics, "foo", &foo_counters);
    compare_counters(&metrics, "bar", &bar_counters);
    // ==== ChatCompletions / Unary / Success ====

    // ==== ChatCompletions / Stream / Error ====
    request.model = "bar".to_string();

    // Keep this request valid so authorization, rather than validation, rejects it.
    request.max_tokens = Some(1);
    request.stream = Some(true);

    let response = client
        .post(format!("http://localhost:{}/v1/chat/completions", port))
        .json(&request)
        .send()
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    inc_counter(
        Endpoint::ChatCompletions,
        RequestType::Stream,
        Status::Error,
        &mut bar_counters,
    );
    compare_counters(&metrics, "foo", &foo_counters);
    compare_counters(&metrics, "bar", &bar_counters);
    // ==== ChatCompletions / Stream / Error ====

    // ==== ChatCompletions / Unary / Error ====
    request.stream = Some(false);

    let response = client
        .post(format!("http://localhost:{}/v1/chat/completions", port))
        .json(&request)
        .send()
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    inc_counter(
        Endpoint::ChatCompletions,
        RequestType::Unary,
        Status::Error,
        &mut bar_counters,
    );
    compare_counters(&metrics, "foo", &foo_counters);
    compare_counters(&metrics, "bar", &bar_counters);
    // ==== ChatCompletions / Unary / Error ====

    // ==== ChatCompletions / Stream / InvalidArgument ====
    // Admission failures must be returned as an HTTP error before a streaming
    // 200 response is committed.
    request.model = "invalid-argument".to_string();
    request.stream = Some(true);

    let response = client
        .post(format!("http://localhost:{}/v1/chat/completions", port))
        .json(&request)
        .send()
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(
        response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.starts_with("application/json"))
    );
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["code"], StatusCode::BAD_REQUEST.as_u16());
    assert_eq!(body["message"], "request exceeds strict token budget");
    compare_counter(
        &metrics,
        "invalid-argument",
        &Endpoint::ChatCompletions,
        &RequestType::Stream,
        &Status::Error,
        &ErrorType::Validation,
        1,
    );
    // ==== ChatCompletions / Stream / InvalidArgument ====

    // ==== Completions / Unary / Error ====
    let mut request = dynamo_protocols::types::CreateCompletionRequestArgs::default()
        .model("bar")
        .prompt("hi")
        .build()
        .unwrap();

    let response = client
        .post(format!("http://localhost:{}/v1/completions", port))
        .json(&request)
        .send()
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    inc_counter(
        Endpoint::Completions,
        RequestType::Unary,
        Status::Error,
        &mut bar_counters,
    );
    compare_counters(&metrics, "foo", &foo_counters);
    compare_counters(&metrics, "bar", &bar_counters);
    // ==== Completions / Unary / Error ====

    // ==== Completions / Stream / Error ====
    request.stream = Some(true);

    let response = client
        .post(format!("http://localhost:{}/v1/completions", port))
        .json(&request)
        .send()
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    inc_counter(
        Endpoint::Completions,
        RequestType::Stream,
        Status::Error,
        &mut bar_counters,
    );
    compare_counters(&metrics, "foo", &foo_counters);
    compare_counters(&metrics, "bar", &bar_counters);
    // ==== Completions / Stream / Error ====

    // =========== Test Invalid Request ===========
    // send a completion request to a chat endpoint
    request.stream = Some(false);

    let response = client
        .post(format!("http://localhost:{}/v1/chat/completions", port))
        .json(&request)
        .send()
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{:?}", response);

    // =========== Query /metrics endpoint ===========
    let response = client
        .get(format!("http://localhost:{}/metrics", port))
        .send()
        .await
        .unwrap();

    assert!(response.status().is_success(), "{:?}", response);
    println!("{}", response.text().await.unwrap());

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

// === HTTP Client Tests ===

/// Captures `dynamo_*` log events together with the fields their `http-request` span
/// carries when each event fires.
mod request_log {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use tracing::field::{Field, Visit};
    use tracing_subscriber::Layer;
    use tracing_subscriber::layer::{Context, SubscriberExt};
    use tracing_subscriber::registry::LookupSpan;

    #[derive(Debug)]
    pub struct Event {
        pub level: tracing::Level,
        pub target: String,
        pub fields: HashMap<String, String>,
        /// Fields of the enclosing `http-request` span when the event fired.
        pub span_fields: HashMap<String, String>,
    }

    impl Event {
        pub fn is_request_completed(&self) -> bool {
            self.fields.get("message").map(String::as_str) == Some("request completed")
        }
    }

    struct FieldRecorder<'a>(&'a mut HashMap<String, String>);

    impl Visit for FieldRecorder<'_> {
        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.insert(field.name().to_string(), value.to_string());
        }

        fn record_u64(&mut self, field: &Field, value: u64) {
            self.0.insert(field.name().to_string(), value.to_string());
        }

        fn record_i64(&mut self, field: &Field, value: i64) {
            self.0.insert(field.name().to_string(), value.to_string());
        }

        fn record_bool(&mut self, field: &Field, value: bool) {
            self.0.insert(field.name().to_string(), value.to_string());
        }

        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            self.0
                .insert(field.name().to_string(), format!("{value:?}"));
        }
    }

    #[derive(Default)]
    pub struct Captured {
        pub events: Mutex<Vec<Event>>,
        spans: Mutex<HashMap<u64, HashMap<String, String>>>,
    }

    impl Captured {
        /// A streaming completion line fires when the server-side stream drops, which can
        /// trail the client reading the last byte.
        pub async fn wait_for_completed(&self, count: usize) {
            let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
            loop {
                let completed = self
                    .events
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|event| event.is_request_completed())
                    .count();
                if completed >= count || tokio::time::Instant::now() >= deadline {
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        }
    }

    struct CaptureLayer(Arc<Captured>);

    impl<S> Layer<S> for CaptureLayer
    where
        S: tracing::Subscriber + for<'lookup> LookupSpan<'lookup>,
    {
        fn on_new_span(
            &self,
            attrs: &tracing::span::Attributes<'_>,
            id: &tracing::span::Id,
            _ctx: Context<'_, S>,
        ) {
            if attrs.metadata().name() == "http-request" {
                let mut fields = HashMap::new();
                attrs.record(&mut FieldRecorder(&mut fields));
                self.0.spans.lock().unwrap().insert(id.into_u64(), fields);
            }
        }

        fn on_record(
            &self,
            id: &tracing::span::Id,
            values: &tracing::span::Record<'_>,
            _ctx: Context<'_, S>,
        ) {
            if let Some(fields) = self.0.spans.lock().unwrap().get_mut(&id.into_u64()) {
                values.record(&mut FieldRecorder(fields));
            }
        }

        fn on_event(&self, event: &tracing::Event<'_>, ctx: Context<'_, S>) {
            let metadata = event.metadata();
            if !metadata.target().starts_with("dynamo_") {
                return;
            }
            let mut fields = HashMap::new();
            event.record(&mut FieldRecorder(&mut fields));
            let span_fields = ctx
                .event_scope(event)
                .and_then(|mut scope| scope.find(|span| span.name() == "http-request"))
                .and_then(|span| {
                    self.0
                        .spans
                        .lock()
                        .unwrap()
                        .get(&span.id().into_u64())
                        .cloned()
                })
                .unwrap_or_default();
            self.0.events.lock().unwrap().push(Event {
                level: *metadata.level(),
                target: metadata.target().to_string(),
                fields,
                span_fields,
            });
        }
    }

    /// Capture only around the requests so startup logging is excluded. The service runs
    /// on the test's current-thread runtime, so a thread-local default subscriber sees
    /// every event the request path emits.
    pub fn capture() -> (Arc<Captured>, tracing::subscriber::DefaultGuard) {
        // With at most one live dispatcher, tracing-core registers a new callsite without
        // its dispatcher lock, so another test's thread can store a stale `never` interest
        // after the rebuild below. Two dispatchers that live for the whole process keep
        // every registration on the locked path.
        static KEEP_LOCKED_REGISTRATION: std::sync::OnceLock<[tracing::Dispatch; 2]> =
            std::sync::OnceLock::new();
        KEEP_LOCKED_REGISTRATION.get_or_init(|| {
            [
                tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default()),
                tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default()),
            ]
        });
        let captured = Arc::new(Captured::default());
        let guard = tracing::subscriber::set_default(
            tracing_subscriber::registry().with(CaptureLayer(captured.clone())),
        );
        // Callsite interest is process-global. A callsite first hit on another test's
        // thread while this subscriber was being registered can keep the interest
        // computed without it, which disables the span or event here.
        tracing::callsite::rebuild_interest_cache();
        (captured, guard)
    }
}

#[tokio::test]
async fn test_frontend_emits_one_info_line_per_request() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .enable_chat_endpoints(true)
        .port(port)
        .build()
        .unwrap();
    let state = service.state_clone();
    let manager = state.manager();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let card = ModelDeploymentCard::with_name_only("one-line");
    manager
        .add_chat_completions_model("one-line", card.mdcsum(), Arc::new(CounterEngine {}))
        .unwrap();

    let (captured, guard) = request_log::capture();

    let client = reqwest::Client::new();
    for stream in [true, false] {
        let request_json = serde_json::json!({
            "model": "one-line",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": stream,
            "max_tokens": 5,
        });
        let response = client
            .post(format!("http://localhost:{}/v1/chat/completions", port))
            .header("x-dynamo-session-id", "session-one-line")
            .header("x-dynamo-parent-session-id", "parent-one-line")
            .json(&request_json)
            .send()
            .await
            .expect("request should succeed");
        assert!(response.status().is_success(), "{response:?}");
        let _ = response.bytes().await.unwrap();
    }

    captured.wait_for_completed(2).await;
    drop(guard);

    // Scope the guard so it is released before the shutdown await below.
    {
        let events = captured.events.lock().unwrap();
        let events: Vec<_> = events
            .iter()
            .filter(|event| event.level == tracing::Level::INFO)
            .collect();
        assert_eq!(
            events.len(),
            2,
            "expected exactly one INFO line per request, got {events:#?}"
        );
        let request_types: std::collections::HashSet<&str> = events
            .iter()
            .filter_map(|event| event.fields.get("request_type").map(String::as_str))
            .collect();
        assert_eq!(
            request_types,
            [
                frontend_service::request_type::STREAM,
                frontend_service::request_type::UNARY,
            ]
            .into_iter()
            .collect(),
            "{events:#?}"
        );
        for event in events.iter() {
            assert!(
                event.target.starts_with("dynamo_metrics::request"),
                "{event:?}"
            );
            assert!(event.is_request_completed(), "{event:?}");
            assert_eq!(
                event.fields.get("status").map(String::as_str),
                Some("success")
            );
            for key in ["start_time", "end_time", "elapsed_ms"] {
                assert!(event.fields.contains_key(key), "missing {key}: {event:?}");
            }
            // Exporters that read only the event, such as OTLP logs, need the identity;
            // the readable formatter drops the copy the span already shows.
            assert_eq!(
                event.fields.get("model").map(String::as_str),
                Some("one-line"),
                "{event:?}"
            );
            assert_eq!(
                event.fields.get("request_id"),
                event.span_fields.get("request_id"),
                "{event:?}"
            );

            // The readable formatter merges these span fields into the line, so
            // they must already be recorded when the event fires.
            let span = &event.span_fields;
            let expect = [
                ("http_status", "200"),
                ("model", "one-line"),
                ("request.outcome", "success"),
                ("session_id", "session-one-line"),
                ("agent_session_id", "session-one-line"),
                ("parent_session_id", "parent-one-line"),
            ];
            for (key, value) in expect {
                assert_eq!(
                    span.get(key).map(String::as_str),
                    Some(value),
                    "{key}: {event:?}"
                );
            }
            assert!(span.contains_key("request_id"), "{event:?}");
        }
    }

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

/// Rerank and classify, like embeddings and pooling, record the request's model, status,
/// and session on the `http-request` span, including a 400 returned before generation.
#[tokio::test]
async fn test_pooling_family_completion_line_carries_request_fields() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder().port(port).build().unwrap();
    for endpoint in [EndpointType::Classify, EndpointType::Rerank] {
        service.enable_model_endpoint(endpoint, true).unwrap();
    }
    let state = service.state_clone();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let card = ModelDeploymentCard::with_name_only("foo");
    let engine = Arc::new(UncalledPoolingFamilyEngine {});
    state
        .manager()
        .add_classify_model("foo", card.mdcsum(), engine.clone())
        .unwrap();
    state
        .manager()
        .add_rerank_model("foo", card.mdcsum(), engine)
        .unwrap();

    let (captured, guard) = request_log::capture();
    let client = reqwest::Client::new();
    let response = client
        .post(format!("http://localhost:{port}/v1/rerank"))
        .header("x-dynamo-session-id", "session-rerank")
        .header("x-dynamo-parent-session-id", "parent-rerank")
        .json(&serde_json::json!({
            "model": "foo",
            "query": "query",
            "documents": ["first", "second"]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let response = client
        .post(format!("http://localhost:{port}/v1/classify"))
        .json(&serde_json::json!({"model": "foo", "input": "hi", "cache_salt": ""}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    captured.wait_for_completed(2).await;
    drop(guard);

    {
        let events = captured.events.lock().unwrap();
        let completed = |endpoint: &str| {
            let matching: Vec<_> = events
                .iter()
                .filter(|event| {
                    event.is_request_completed()
                        && event.fields.get("endpoint").map(String::as_str) == Some(endpoint)
                })
                .collect();
            assert_eq!(matching.len(), 1, "{endpoint}: {events:#?}");
            matching[0]
        };
        let expectations = [
            (
                completed("rerank"),
                vec![
                    ("model", "foo"),
                    ("http_status", "200"),
                    ("request.outcome", "success"),
                    ("session_id", "session-rerank"),
                    ("agent_session_id", "session-rerank"),
                    ("parent_session_id", "parent-rerank"),
                ],
            ),
            (
                completed("classify"),
                vec![
                    ("model", "foo"),
                    ("http_status", "400"),
                    ("request.outcome", "error"),
                ],
            ),
        ];
        for (event, expect) in expectations {
            for (key, value) in expect {
                assert_eq!(
                    event.span_fields.get(key).map(String::as_str),
                    Some(value),
                    "{key}: {event:?}"
                );
            }
        }
    }

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

/// The capture enables every level, so the `responses` handler's debug span, which has
/// no `model` or `http_status` field, is current when the guard is created.
#[tokio::test]
async fn test_completion_line_keeps_model_under_handler_span() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .enable_chat_endpoints(true)
        .port(port)
        .build()
        .unwrap();
    let state = service.state_clone();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let card = ModelDeploymentCard::with_name_only("spanned");
    state
        .manager()
        .add_chat_completions_model("spanned", card.mdcsum(), Arc::new(CounterEngine {}))
        .unwrap();

    let (captured, guard) = request_log::capture();
    let response = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/responses"))
        .json(&serde_json::json!({"model": "spanned", "input": "hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let _ = response.bytes().await.unwrap();
    captured.wait_for_completed(1).await;
    drop(guard);

    {
        let events = captured.events.lock().unwrap();
        let completed: Vec<_> = events
            .iter()
            .filter(|event| event.is_request_completed())
            .collect();
        assert_eq!(completed.len(), 1, "{events:#?}");
        let event = completed[0];
        for (key, value) in [("model", "spanned"), ("http_status", "200")] {
            assert_eq!(
                event.span_fields.get(key).map(String::as_str),
                Some(value),
                "{key}: {event:?}"
            );
        }
    }

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

/// Completions engine whose stream ends with the router timing a worker reports.
struct TimedCompletionEngine {}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateCompletionRequest>,
        ManyOut<Annotated<NvCreateCompletionResponse>>,
        Error,
    > for TimedCompletionEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateCompletionResponse>>, Error> {
        let (request, context) = request.transfer(());
        let ctx = context.context();
        let generator = request.response_generator(ctx.id().to_string());
        let choice = generator.create_choice(
            0,
            Some("done".to_string()),
            Some(dynamo_protocols::types::CompletionFinishReason::Stop),
            None,
        );
        let metrics = LLMMetricAnnotation {
            output_tokens: 1,
            cached_tokens: Some(3),
            decode_worker_id: Some(7),
            decode_dp_rank: Some(2),
            timing: Some(serde_json::from_value(serde_json::json!({
                "request_received_ms": 0,
                "prefill_time_ms": 12.5,
            }))?),
            ..Default::default()
        }
        .to_annotation::<NvCreateCompletionResponse>()?;
        let stream = stream! {
            yield Annotated::from_data(choice);
            yield metrics;
        };
        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

/// A batch routes each prompt on its own, so no one prompt's router timing, cache count, or
/// worker is reported as the request's.
#[tokio::test]
async fn test_batch_completion_line_omits_prompt_timing() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_cmpl_endpoints(true)
        .build()
        .unwrap();
    let state = service.state_clone();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let card = ModelDeploymentCard::with_name_only("timed");
    state
        .manager()
        .add_completions_model("timed", card.mdcsum(), Arc::new(TimedCompletionEngine {}))
        .unwrap();

    let (captured, guard) = request_log::capture();
    let client = reqwest::Client::new();
    for prompt in [serde_json::json!("a"), serde_json::json!(["a", "b"])] {
        let response = client
            .post(format!("http://localhost:{port}/v1/completions"))
            .json(&serde_json::json!({"model": "timed", "prompt": prompt, "max_tokens": 1}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let _ = response.bytes().await.unwrap();
    }
    captured.wait_for_completed(2).await;
    drop(guard);

    {
        let events = captured.events.lock().unwrap();
        let completed: Vec<_> = events
            .iter()
            .filter(|event| event.is_request_completed())
            .collect();
        assert_eq!(completed.len(), 2, "{events:#?}");
        let (single, batch) = (&completed[0].span_fields, &completed[1].span_fields);
        for span in [single, batch] {
            assert_eq!(span.get("model").map(String::as_str), Some("timed"));
            assert_eq!(span.get("http_status").map(String::as_str), Some("200"));
        }
        for (key, value) in [
            ("prefill_ms", "12.50"),
            ("cached_tokens", "3"),
            ("decode_worker_id", "7"),
            ("decode_dp_rank", "2"),
        ] {
            assert_eq!(
                single.get(key).map(String::as_str),
                Some(value),
                "{key}: {single:?}"
            );
            assert!(!batch.contains_key(key), "{key}: {batch:?}");
        }
    }

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

/// `/generate` creates the guard inside its own `generate` span, which has no
/// `http_status` field; a rejection still records the status on the request span.
#[tokio::test]
async fn test_generate_rejection_records_http_status() {
    dynamo_generate_format::test_formats::install();
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_engine_apis(true)
        .build()
        .unwrap();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let (captured, guard) = request_log::capture();
    let response = reqwest::Client::new()
        .post(format!("http://localhost:{port}/generate"))
        .json(&serde_json::json!({
            "input_ids": [1, 2],
            "sampling_params": {"max_new_tokens": 1},
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let _ = response.bytes().await.unwrap();
    captured.wait_for_completed(1).await;
    drop(guard);

    {
        let events = captured.events.lock().unwrap();
        let completed: Vec<_> = events
            .iter()
            .filter(|event| event.is_request_completed())
            .collect();
        assert_eq!(completed.len(), 1, "{events:#?}");
        let event = completed[0];
        assert_eq!(
            event.span_fields.get("http_status").map(String::as_str),
            Some("404"),
            "{event:?}"
        );
        assert_eq!(
            event.fields.get("error_type").map(String::as_str),
            Some("not_found"),
            "{event:?}"
        );
    }

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

/// Wait for the HTTP service to be ready by checking its health endpoint
async fn wait_for_service_ready(port: u16) {
    let start = tokio::time::Instant::now();
    let timeout = tokio::time::Duration::from_secs(5);
    loop {
        match reqwest::get(&format!("http://localhost:{}/health", port)).await {
            Ok(_) => break,
            Err(_) if start.elapsed() < timeout => {
                tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
            }
            Err(e) => panic!("Service failed to start within timeout: {}", e),
        }
    }
}

#[tokio::test]
async fn test_draining_http1_rejection_closes_keepalive_without_cutting_admitted_stream() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let scenario = async {
        let (listener, port) = bind_random_port().await;
        let service = HttpService::builder()
            .port(port)
            .enable_chat_endpoints(true)
            .streaming_backend_error_check(BackendErrorCheck::Skip)
            .build()
            .unwrap();
        let state = service.state_clone();
        let release = Arc::new(tokio::sync::Notify::new());
        let card = ModelDeploymentCard::with_name_only("drain-model");
        state
            .manager()
            .add_chat_completions_model(
                "drain-model",
                card.mdcsum(),
                Arc::new(FirstTokenGateEngine {
                    release: release.clone(),
                }),
            )
            .unwrap();
        let cancel = CancellationToken::new();
        let _cancel_on_drop = cancel.clone().drop_guard();
        let server_cancel = cancel.clone();
        let server =
            tokio::spawn(async move { service.run_with_listener(server_cancel, listener).await });
        let client = reqwest::Client::builder()
            .no_proxy()
            .http1_only()
            .build()
            .unwrap();
        let admitted = client
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .json(&serde_json::json!({
                "model": "drain-model", "stream": true,
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(admitted.status(), StatusCode::OK);

        cancel.cancel();
        while state.is_ready() {
            tokio::task::yield_now().await;
        }
        for version in ["HTTP/1.1", "HTTP/1.0"] {
            let mut connection = tokio::net::TcpStream::connect(("127.0.0.1", port))
                .await
                .unwrap();
            let request = format!(
                "POST /v1/chat/completions {version}\r\n\
                 Host: localhost\r\nContent-Type: application/json\r\n\
                 Connection: keep-alive\r\nContent-Length: 2\r\n\r\n{{}}"
            );
            connection.write_all(request.as_bytes()).await.unwrap();
            let mut rejected = String::new();
            timeout(
                std::time::Duration::from_secs(1),
                connection.read_to_string(&mut rejected),
            )
            .await
            .unwrap_or_else(|_| panic!("draining {version} connection stayed open after rejection"))
            .unwrap();
            assert!(
                rejected.starts_with(&format!("{version} 503")),
                "{rejected}"
            );
            assert!(
                rejected
                    .to_ascii_lowercase()
                    .contains("connection: close\r\n"),
                "{rejected}"
            );
            let body: serde_json::Value =
                serde_json::from_str(rejected.split_once("\r\n\r\n").unwrap().1).unwrap();
            assert_eq!(body["message"], "Service is not ready");
            assert!(
                !server.is_finished(),
                "admitted stream must keep the frontend draining"
            );
        }

        release.notify_one();
        let body = admitted.text().await.unwrap();
        assert!(body.contains("choice 0"), "{body}");
        assert!(body.contains("data: [DONE]"), "{body}");
        server.await.unwrap().unwrap();
    };
    timeout(std::time::Duration::from_secs(5), scenario)
        .await
        .expect("HTTP/1 drain regression timed out");
}

#[tokio::test]
async fn test_sse_keep_alive_emits_comments_during_idle_stream() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_chat_endpoints(true)
        .sse_keep_alive(std::time::Duration::from_millis(25))
        .build()
        .unwrap();
    let state = service.state_clone();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let first_token_gate = Arc::new(tokio::sync::Notify::new());
    let card = ModelDeploymentCard::with_name_only("idle-stream-model");
    state
        .manager()
        .add_chat_completions_model(
            "idle-stream-model",
            card.mdcsum(),
            Arc::new(FirstTokenGateEngine {
                release: first_token_gate.clone(),
            }),
        )
        .unwrap();

    let message = dynamo_protocols::types::ChatCompletionRequestMessage::User(
        dynamo_protocols::types::ChatCompletionRequestUserMessage {
            content: dynamo_protocols::types::ChatCompletionRequestUserMessageContent::Text(
                "hi".to_string(),
            ),
            name: None,
        },
    );
    let mut request = dynamo_protocols::types::CreateChatCompletionRequestArgs::default()
        .model("idle-stream-model")
        .messages(vec![message])
        .build()
        .expect("failed to build request");
    request.stream = Some(true);

    let response = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/chat/completions"))
        .json(&request)
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success(), "{response:?}");

    let mut stream = response.bytes_stream();
    let mut body = Vec::new();
    loop {
        let chunk = timeout(std::time::Duration::from_secs(5), stream.next())
            .await
            .expect("idle stream did not emit an SSE comment frame")
            .expect("idle stream ended before emitting an SSE comment frame")
            .expect("failed to read stream");
        body.extend_from_slice(&chunk);

        let body_text = String::from_utf8_lossy(&body);
        if body_text.contains(":\n\n") {
            assert!(
                !body_text.contains("data:"),
                "model data arrived before the keep-alive comment: {body_text}"
            );
            break;
        }
    }

    first_token_gate.notify_one();
    while let Some(chunk) = timeout(std::time::Duration::from_secs(5), stream.next())
        .await
        .expect("stream did not finish")
    {
        body.extend_from_slice(&chunk.expect("failed to read stream"));
    }

    let body = String::from_utf8(body).expect("SSE response was not UTF-8");
    assert!(
        body.contains("data:"),
        "stream did not emit model data: {body}"
    );
    assert!(
        body.contains("data: [DONE]"),
        "stream did not terminate with [DONE]: {body}"
    );

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_disabled_batch_api_routes_are_hidden() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder().port(port).build().unwrap();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let client = reqwest::Client::new();
    let base = format!("http://localhost:{port}");
    let openapi: serde_json::Value = client
        .get(format!("{base}/openapi.json"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    for path in [
        "/v1/files",
        "/v1/files/{file_id}/content",
        "/v1/batches",
        "/v1/batches/{batch_id}",
    ] {
        assert!(
            openapi["paths"].get(path).is_none(),
            "disabled Batch API route is documented: {path}"
        );
    }

    for (method, path) in [
        (reqwest::Method::POST, "/v1/files"),
        (reqwest::Method::GET, "/v1/files/file-123/content"),
        (reqwest::Method::POST, "/v1/batches"),
        (reqwest::Method::GET, "/v1/batches/batch-123"),
    ] {
        let response = client
            .request(method, format!("{base}{path}"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{path}");
    }

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_enabled_batch_api_routes_are_documented_and_return_not_implemented() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_batch_endpoints(true)
        .build()
        .unwrap();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let client = reqwest::Client::new();
    let base = format!("http://localhost:{port}");
    let openapi: serde_json::Value = client
        .get(format!("{base}/openapi.json"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    for path in [
        "/v1/files",
        "/v1/files/{file_id}/content",
        "/v1/batches",
        "/v1/batches/{batch_id}",
    ] {
        assert!(
            openapi["paths"].get(path).is_some(),
            "enabled Batch API route is missing from OpenAPI: {path}"
        );
    }

    let response = client
        .post(format!("{base}/v1/files"))
        .body("{\"custom_id\":\"r1\"}\n")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["code"], 501);
    assert_eq!(
        body["message"],
        "Batch file storage is not implemented yet."
    );

    let response = client
        .post(format!("{base}/v1/batches"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body("not valid JSON")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["code"], 501);
    assert_eq!(
        body["message"],
        "Batch job lifecycle persistence is not implemented yet."
    );

    let response = client
        .get(format!("{base}/v1/batches/batch-123"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["code"], 501);
    assert_eq!(
        body["message"],
        "Batch job lifecycle persistence is not implemented yet."
    );

    let response = client
        .get(format!("{base}/v1/files/file-123/content"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(
        body["message"],
        "Batch output file retrieval is not implemented yet."
    );

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

// NOTE: BYOT (Bring Your Own Type) client tests were removed during the
// upstream async-openai migration. They depended on the forked
// dynamo_protocols::config and http::client modules which no longer exist.
// TODO: Rewrite these tests using the upstream async-openai client.
async fn check_client_disconnect_cancellation(stream: bool) {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .enable_chat_endpoints(true)
        .enable_cmpl_endpoints(true)
        .port(port)
        .build()
        .unwrap();
    let state = service.state_clone();
    let manager = state.manager();

    let token = CancellationToken::new();
    let cancel_token = token.clone();

    // Start the service
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });

    // Wait for service to be ready
    wait_for_service_ready(port).await;

    // Create a long-running engine (10 seconds)
    let card = ModelDeploymentCard::with_name_only("slow-model");
    let long_running_engine = Arc::new(LongRunningEngine::new(10_000));
    manager
        .add_chat_completions_model("slow-model", card.mdcsum(), long_running_engine.clone())
        .unwrap();

    let client = reqwest::Client::new();

    let message = dynamo_protocols::types::ChatCompletionRequestMessage::User(
        dynamo_protocols::types::ChatCompletionRequestUserMessage {
            content: dynamo_protocols::types::ChatCompletionRequestUserMessageContent::Text(
                "This will take a long time".to_string(),
            ),
            name: None,
        },
    );

    let request = dynamo_protocols::types::CreateChatCompletionRequestArgs::default()
        .model("slow-model")
        .messages(vec![message])
        .stream(stream)
        .build()
        .expect("Failed to build request");

    let request_task = tokio::spawn(async move {
        client
            .post(format!("http://localhost:{}/v1/chat/completions", port))
            .json(&request)
            .send()
            .await
    });

    long_running_engine.wait_for_started().await;
    request_task.abort();
    assert!(request_task.await.unwrap_err().is_cancelled());
    long_running_engine.wait_for_cancellation().await;

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_client_disconnect_cancellation() {
    dynamo_runtime::logging::init();
    for stream in [false, true] {
        check_client_disconnect_cancellation(stream).await;
    }
}

#[tokio::test]
async fn test_request_id_annotation() {
    // TODO(ryan): make better fixtures, this is too much to test sometime so simple
    dynamo_runtime::logging::init();

    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .enable_chat_endpoints(true)
        .enable_cmpl_endpoints(true)
        .port(port)
        .build()
        .unwrap();
    let state = service.state_clone();
    let manager = state.manager();

    let token = CancellationToken::new();
    let cancel_token = token.clone();

    // Start the service
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });

    // Wait for service to be ready
    wait_for_service_ready(port).await;

    // Add a counter engine for this test
    let card = ModelDeploymentCard::with_name_only("test-model");
    let counter_engine = Arc::new(CounterEngine {});
    manager
        .add_chat_completions_model("test-model", card.mdcsum(), counter_engine)
        .unwrap();

    // Create reqwest client directly
    let client = reqwest::Client::new();

    // Generate a UUID for the request ID
    let request_uuid = uuid::Uuid::new_v4();

    // Create the request JSON directly
    let request_json = serde_json::json!({
        "model": "test-model",
        "messages": [
            {
                "role": "user",
                "content": "Test request with annotation"
            }
        ],
        "stream": true,
        "max_tokens": 50,
        "nvext": {
            "annotations": ["request_id"]
        }
    });

    // Make the streaming request with custom header
    let response = client
        .post(format!("http://localhost:{}/v1/chat/completions", port))
        .header("x-dynamo-request-id", request_uuid.to_string())
        .json(&request_json)
        .send()
        .await
        .expect("Request should succeed");

    assert!(
        response.status().is_success(),
        "Response should be successful"
    );

    // Collect the entire response body as bytes first
    let body_bytes = response
        .bytes()
        .await
        .expect("Failed to read response body");
    let body_text = String::from_utf8_lossy(&body_bytes);

    // Create a cursor from the text and use SseLineCodec to parse it
    let cursor = Cursor::new(body_text.to_string());
    let framed = FramedRead::new(cursor, SseLineCodec::new());
    let annotated_stream = convert_sse_stream::<NvCreateChatCompletionStreamResponse>(framed);

    // Look for the annotation in the stream
    let mut found_request_id_annotation = false;
    let mut received_request_id = None;

    // Process the annotated stream and look for the request_id annotation
    let mut annotated_stream = std::pin::pin!(annotated_stream);
    while let Some(annotated_response) = annotated_stream.next().await {
        // Check if this is a request_id annotation
        if let Some(event) = &annotated_response.event
            && event == "request_id"
        {
            found_request_id_annotation = true;
            // Extract the request ID from the annotation
            if let Some(comments) = &annotated_response.comment
                && let Some(comment) = comments.first()
            {
                // The comment contains a JSON-encoded string, so we need to parse it
                if let Ok(parsed_value) = serde_json::from_str::<String>(comment) {
                    received_request_id = Some(parsed_value);
                } else {
                    // Fallback: remove quotes manually if JSON parsing fails
                    received_request_id = Some(comment.trim_matches('"').to_string());
                }
            }
            break;
        }
    }

    // Verify we found the annotation
    assert!(
        found_request_id_annotation,
        "Should have received request_id annotation in the stream"
    );

    // Verify the request ID matches what we sent
    assert!(
        received_request_id.is_some(),
        "Should have received the request ID in the annotation"
    );

    let received_uuid_str = received_request_id.unwrap();
    assert!(
        uuid::Uuid::parse_str(&received_uuid_str).is_ok(),
        "request_id annotation should be a UUID, got {received_uuid_str}"
    );
    assert_ne!(
        received_uuid_str,
        request_uuid.to_string(),
        "client-supplied x-dynamo-request-id must not become the request id"
    );

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

/// Echoes each request's messages back and holds every request until `barrier` releases them
/// together, so concurrent requests overlap in the frontend. Records each request's context id.
struct ConcurrentEchoChatEngine {
    barrier: tokio::sync::Barrier,
    context_ids: std::sync::Mutex<Vec<String>>,
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for ConcurrentEchoChatEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        let (request, context) = request.transfer(());
        let ctx = context.context();
        self.context_ids.lock().unwrap().push(ctx.id().to_string());
        self.barrier.wait().await;

        let echo = serde_json::to_string(&request.inner.messages)?;
        let mut generator = request.response_generator(ctx.id().to_string());
        let output = generator.create_choice(
            0,
            Some(echo),
            Some(dynamo_protocols::types::FinishReason::Stop),
            None,
        );
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter([Annotated::from_data(output)])),
            ctx,
        ))
    }
}

/// Two concurrent requests on each OpenAI-compatible route share client-supplied
/// `x-dynamo-request-id` and `request-id` headers. Each must complete with its own output, and
/// the engine must see distinct server-minted context ids rather than the client's id.
#[tokio::test]
async fn test_concurrent_requests_with_shared_client_request_id() {
    use dynamo_runtime::pipeline::{ServiceBackend, ServiceFrontend, Source};

    const MODEL: &str = "concurrent-echo-model";
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_chat_endpoints(true)
        .enable_responses_endpoints(true)
        .build()
        .unwrap();
    let state = service.state_clone();
    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let engine = Arc::new(ConcurrentEchoChatEngine {
        barrier: tokio::sync::Barrier::new(2),
        context_ids: std::sync::Mutex::new(Vec::new()),
    });
    // Discovery-built pipelines start with a frontend source that matches responses to callers
    // by request id; serve the engine through one so the test exercises that map.
    let frontend = ServiceFrontend::<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
    >::new();
    let pipeline = frontend
        .link(ServiceBackend::from_engine(engine.clone()))
        .unwrap()
        .link_terminal(frontend)
        .unwrap();
    let card = ModelDeploymentCard::with_name_only(MODEL);
    state
        .manager()
        .add_chat_completions_model(MODEL, card.mdcsum(), pipeline)
        .unwrap();

    let client_id = uuid::Uuid::new_v4().to_string();
    let client = reqwest::Client::new();
    type RequestBody = fn(&str) -> serde_json::Value;
    let routes: [(&str, RequestBody); 3] = [
        ("/v1/chat/completions", |marker| {
            serde_json::json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": marker}],
            })
        }),
        (
            "/v1/responses",
            |marker| serde_json::json!({"model": MODEL, "input": marker}),
        ),
        ("/v1/messages", |marker| {
            serde_json::json!({
                "model": MODEL,
                "max_tokens": 16,
                "messages": [{"role": "user", "content": marker}],
            })
        }),
    ];

    for (path, body) in routes {
        let send = |marker: &'static str| {
            client
                .post(format!("http://localhost:{port}{path}"))
                .header("x-dynamo-request-id", &client_id)
                .header("request-id", &client_id)
                .json(&body(marker))
                .send()
        };
        let (first, second) = timeout(
            std::time::Duration::from_secs(10),
            futures::future::join(send("alpha-marker"), send("bravo-marker")),
        )
        .await
        .unwrap_or_else(|_| panic!("{path}: concurrent requests must not hang"));

        for (response, own, other) in [
            (first, "alpha-marker", "bravo-marker"),
            (second, "bravo-marker", "alpha-marker"),
        ] {
            let response = response.unwrap();
            let status = response.status();
            let text = response.text().await.unwrap();
            assert!(status.is_success(), "{path}: status {status}, body {text}");
            assert!(text.contains(own), "{path}: missing own output: {text}");
            assert!(
                !text.contains(other),
                "{path}: got the other request's output: {text}"
            );
        }

        let context_ids = std::mem::take(&mut *engine.context_ids.lock().unwrap());
        assert_eq!(context_ids.len(), 2, "{path}");
        assert_ne!(
            context_ids[0], context_ids[1],
            "{path}: context ids must differ"
        );
        for context_id in &context_ids {
            assert_ne!(
                context_id, &client_id,
                "{path}: client id became the context id"
            );
        }
    }

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

/// Exercises the per-model readiness sub-resource `GET /v1/models/{model}/ready`
/// (Mechanism 4) end-to-end through the real router, including:
///   - the endpoint returns the structured readiness body (not the OpenAI
///     retrieve object),
///   - the old `/readiness` path is retired (404),
///   - a model literally named `.../ready` shadows the sub-resource (exact
///     model match wins), and
///   - an unknown model with a `/ready` suffix is a 404.
#[tokio::test]
async fn test_model_ready_endpoint() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_chat_endpoints(true)
        .build()
        .unwrap();
    let state = service.state_clone();
    let manager = state.manager();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    // A normal, ready in-process model.
    let card = ModelDeploymentCard::with_name_only("foo");
    manager
        .add_chat_completions_model("foo", card.mdcsum(), Arc::new(CounterEngine {}))
        .unwrap();

    // A model whose *name* ends in `/ready` — must never be shadowed by the
    // readiness sub-resource (exact-match precedence in `get_model_openai`).
    let shadow_card = ModelDeploymentCard::with_name_only("shadow/ready");
    manager
        .add_chat_completions_model(
            "shadow/ready",
            shadow_card.mdcsum(),
            Arc::new(CounterEngine {}),
        )
        .unwrap();

    let client = reqwest::Client::new();
    let base = format!("http://localhost:{}/v1/models", port);

    // 1. `/ready` returns the structured readiness body, not the retrieve object.
    let resp = client
        .get(format!("{base}/foo/ready"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "/foo/ready should be 200");
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(
        body["model"], "foo",
        "readiness body carries the model name"
    );
    assert!(
        body.get("namespaces").is_some(),
        "readiness body has a namespaces map, got: {body}"
    );
    assert!(
        body.get("object").is_none(),
        "readiness body must not be the OpenAI retrieve object, got: {body}"
    );

    // 2. The old `/readiness` path is retired — 404.
    let resp = client
        .get(format!("{base}/foo/readiness"))
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        StatusCode::NOT_FOUND,
        "old /readiness path must be gone"
    );

    // 3. A model literally named `shadow/ready` resolves to the retrieve object,
    //    NOT the readiness sub-resource of a model named `shadow`.
    let resp = client
        .get(format!("{base}/shadow/ready"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "/shadow/ready should be 200");
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(
        body["object"], "model",
        "exact model match wins over the /ready sub-resource, got: {body}"
    );
    assert_eq!(body["id"], "shadow/ready");

    // 4. Unknown model with a `/ready` suffix is a 404 (no base model to gate).
    let resp = client
        .get(format!("{base}/ghost/ready"))
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        StatusCode::NOT_FOUND,
        "/ready on an unknown model is 404"
    );

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

/// Regression: exact-match precedence must hold for a *non-displayable* model
/// whose ID ends in `/ready`. Such a model is absent from `model_display_names()`,
/// so keying the exact-match check off the displayable set (the earlier bug)
/// would fall through to the `/ready` sub-resource and return a sibling `foo`'s
/// readiness — shadowing the registered `foo/ready`. Exact match must win for
/// *any* registered model, displayable or not.
#[tokio::test]
async fn test_model_ready_endpoint_non_displayable_shadow() {
    use dynamo_discovery::WorkerSet;
    use dynamo_router_protocol::worker_type::WorkerType;

    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_chat_endpoints(true)
        .build()
        .unwrap();
    let state = service.state_clone();
    let manager = state.manager();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    // Base model `foo`: a normal, ready in-process model.
    let foo = ModelDeploymentCard::with_name_only("foo");
    manager
        .add_chat_completions_model("foo", foo.mdcsum(), Arc::new(CounterEngine {}))
        .unwrap();

    // `foo/ready`: registered but NOT displayable (no serving engine) and NOT
    // ready (decode worker type whose prefill peer is absent).
    let mut card = ModelDeploymentCard::with_name_only("foo/ready");
    card.worker_type = Some(WorkerType::Decode);
    card.needs = vec![vec![WorkerType::Prefill]];
    let ws = WorkerSet::new(
        "__nd_foo_ready".to_string(),
        card.mdcsum().to_string(),
        card,
    );
    manager.add_worker_set("foo/ready", "__nd_foo_ready", ws);

    // `GET /v1/models/foo/ready` must resolve to the registered `foo/ready`
    // model (exact match wins), NOT the readiness sub-resource of `foo`. Since
    // `foo/ready` is registered-but-not-ready, its gated retrieve returns 503 —
    // crucially *not* a 200 readiness body for `foo` (the pre-fix behavior).
    let resp = reqwest::Client::new()
        .get(format!("http://localhost:{}/v1/models/foo/ready", port))
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "exact match on registered (non-displayable) foo/ready must hit its gated retrieve (503), not foo's readiness (200)"
    );
    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(
        body.get("namespaces").is_none(),
        "must not be foo's readiness body, got: {body}"
    );

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

/// With nvext disabled, cache salting reaches the engine while all other NvExt
/// behavior stays disabled, including response `extra_fields`.
#[tokio::test]
async fn test_nvext_disabled_strips_request_and_response() {
    dynamo_runtime::logging::init();

    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .enable_chat_endpoints(true)
        .enable_nvext(false)
        .port(port)
        .build()
        .unwrap();
    let state = service.state_clone();
    let manager = state.manager();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let card = ModelDeploymentCard::with_name_only("test-model");
    let engine = Arc::new(NvExtCaptureEngine::default());
    manager
        .add_chat_completions_model("test-model", card.mdcsum(), engine.clone())
        .unwrap();

    let response = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/chat/completions"))
        .header("x-dynamo-worker-instance-id", "42")
        .header("x-dynamo-dp-rank", "3")
        .header("x-dynamo-request-priority", "7")
        .header("x-tenant-id", "tenant-header")
        .json(&serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "max_tokens": 1,
            "nvext": {
                "cache_salt": "tenant-body",
                "extra_fields": ["worker_id", "timing", "engine_data"],
                "backend_instance_id": 99
            }
        }))
        .send()
        .await
        .expect("request should succeed");
    assert!(response.status().is_success());

    let body = response.text().await.expect("read body");
    let nvext = engine
        .take_nvext()
        .expect("cache salt must reach the engine");
    assert_eq!(nvext.cache_salt.as_deref(), Some("tenant-header"));
    assert!(!nvext.has_non_cache_salt_fields());
    assert!(
        !body.contains("\"nvext\""),
        "nvext gate off: response must not contain an `nvext` field, got: {body}"
    );

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

/// Same regression for `/v1/responses`: the streaming Responses path shares
/// the peek-before-200 helper with chat_completions, so an `InvalidArgument`
/// frame at t=0 must land as HTTP 400, not HTTP 200 + generic 500 SSE.
///
/// The pre-commit peek is off by default, so the bounded window that
/// `DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS` would configure is set through the
/// builder here instead.
#[tokio::test]
async fn test_streaming_responses_returns_4xx_on_backend_invalid_argument() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_chat_endpoints(true)
        .enable_cmpl_endpoints(true)
        .streaming_backend_error_check(BackendErrorCheck::Bounded(
            std::time::Duration::from_millis(500),
        ))
        .build()
        .unwrap();
    let state = service.state_clone();
    let manager = state.manager();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task =
        tokio::spawn(async move { service.run_with_listener(token.clone(), listener).await });
    wait_for_service_ready(port).await;

    let card = ModelDeploymentCard::with_name_only("invalid-arg-model");
    manager
        .add_chat_completions_model(
            "invalid-arg-model",
            card.mdcsum(),
            Arc::new(InvalidArgumentEngine {
                delay: std::time::Duration::ZERO,
            }),
        )
        .unwrap();

    let body = serde_json::json!({
        "model": "invalid-arg-model",
        "stream": true,
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "describe this image"},
                {"type": "input_image", "image_url": "data:image/png;base64,abc"}
            ]
        }]
    });

    let response = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/responses"))
        .json(&body)
        .send()
        .await
        .expect("POST /v1/responses");

    let status = response.status();
    let text = response.text().await.unwrap_or_default();

    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "streaming Backend(InvalidArgument) on /v1/responses must land as HTTP 400 before HTTP 200 is committed; got {status}, body: {text}"
    );
    assert!(
        text.contains(INVALID_ARGUMENT_MESSAGE),
        "expected typed backend error message forwarded to client; got: {text}"
    );

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

const DELAYED_ERROR_MODEL: &str = "delayed-error-model";

/// Delay before `InvalidArgumentEngine` emits its error frame in the tests
/// below: longer than any bounded peek window they configure, shorter than
/// the request timeouts.
///
/// The margin over the 20 ms window is deliberately wide. `check_for_backend_error`
/// selects on the window and the stream without bias, so a scheduler stall
/// longer than the gap would leave both arms ready at once and let the error
/// win a window that should already have elapsed.
const BACKEND_ERROR_DELAY: std::time::Duration = std::time::Duration::from_millis(500);

async fn post_streaming_with_check(
    check: BackendErrorCheck,
    path: &str,
    body: serde_json::Value,
) -> (StatusCode, String) {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_chat_endpoints(true)
        .enable_cmpl_endpoints(true)
        .streaming_backend_error_check(check)
        .build()
        .unwrap();
    let state = service.state_clone();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let card = ModelDeploymentCard::with_name_only(DELAYED_ERROR_MODEL);
    let engine = Arc::new(InvalidArgumentEngine {
        delay: BACKEND_ERROR_DELAY,
    });
    state
        .manager()
        .add_chat_completions_model(DELAYED_ERROR_MODEL, card.mdcsum(), engine.clone())
        .unwrap();
    state
        .manager()
        .add_completions_model(DELAYED_ERROR_MODEL, card.mdcsum(), engine)
        .unwrap();

    // Bound the headers too, not just the body: under `UntilFirstEvent` the
    // status is what the wait holds, so a regression there hangs here rather
    // than at `response.text()` below.
    let response = timeout(
        std::time::Duration::from_secs(5),
        reqwest::Client::new()
            .post(format!("http://localhost:{port}{path}"))
            .json(&body)
            .send(),
    )
    .await
    .expect("response headers did not arrive")
    .expect("request failed");
    let status = response.status();
    let text = timeout(std::time::Duration::from_secs(5), response.text())
        .await
        .expect("response body did not finish")
        .unwrap_or_default();

    cancel_token.cancel();
    task.await.unwrap().unwrap();
    (status, text)
}

fn delayed_error_chat_body() -> serde_json::Value {
    serde_json::json!({
        "model": DELAYED_ERROR_MODEL,
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}],
    })
}

/// With `UntilFirstEvent` the HTTP status is not committed until the backend
/// produces its first item, and that item is still the first thing the client
/// reads: the wait must not consume it.
#[tokio::test]
async fn test_streaming_chat_until_first_event_holds_status_for_first_item() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_chat_endpoints(true)
        .streaming_backend_error_check(BackendErrorCheck::UntilFirstEvent)
        .build()
        .unwrap();
    let state = service.state_clone();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let first_token_gate = Arc::new(tokio::sync::Notify::new());
    let card = ModelDeploymentCard::with_name_only("gated-model");
    state
        .manager()
        .add_chat_completions_model(
            "gated-model",
            card.mdcsum(),
            Arc::new(FirstTokenGateEngine {
                release: first_token_gate.clone(),
            }),
        )
        .unwrap();

    let body = serde_json::json!({
        "model": "gated-model",
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}],
    });
    let client = reqwest::Client::new();
    let send = client
        .post(format!("http://localhost:{port}/v1/chat/completions"))
        .json(&body)
        .send();
    tokio::pin!(send);

    assert!(
        timeout(std::time::Duration::from_millis(300), &mut send)
            .await
            .is_err(),
        "HTTP status was committed before the backend produced its first event"
    );

    first_token_gate.notify_one();
    let response = timeout(std::time::Duration::from_secs(5), &mut send)
        .await
        .expect("response did not arrive after the first backend event")
        .expect("request failed");
    assert_eq!(response.status(), StatusCode::OK);

    let text = timeout(std::time::Duration::from_secs(5), response.text())
        .await
        .expect("stream did not finish")
        .expect("failed to read stream");
    assert!(
        text.contains("choice 0"),
        "first backend item was consumed by the wait: {text}"
    );
    assert!(
        text.contains("data: [DONE]"),
        "stream did not terminate with [DONE]: {text}"
    );

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

/// A backend error that arrives after any bounded peek window still maps to
/// its typed 4xx when the service waits for the first event. With a bounded
/// or skipped check, HTTP 200 has already been committed by then.
#[tokio::test]
async fn test_streaming_chat_delayed_backend_error_status_follows_check() {
    for (check, expected) in [
        (BackendErrorCheck::Skip, StatusCode::OK),
        (
            BackendErrorCheck::Bounded(std::time::Duration::from_millis(20)),
            StatusCode::OK,
        ),
        (BackendErrorCheck::UntilFirstEvent, StatusCode::BAD_REQUEST),
    ] {
        let (status, text) =
            post_streaming_with_check(check, "/v1/chat/completions", delayed_error_chat_body())
                .await;
        assert_eq!(status, expected, "{check:?}: body: {text}");
        if expected == StatusCode::BAD_REQUEST {
            assert!(
                text.contains(INVALID_ARGUMENT_MESSAGE),
                "{check:?}: expected typed backend error message; got: {text}"
            );
        }
    }
}

#[tokio::test]
async fn test_streaming_responses_until_first_event_returns_4xx_on_delayed_backend_error() {
    let body = serde_json::json!({
        "model": DELAYED_ERROR_MODEL,
        "stream": true,
        "input": "hi",
    });
    let (status, text) =
        post_streaming_with_check(BackendErrorCheck::UntilFirstEvent, "/v1/responses", body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {text}");
    assert!(
        text.contains(INVALID_ARGUMENT_MESSAGE),
        "expected typed backend error message; got: {text}"
    );
}

/// Streaming completions, single prompt and batch, run the same pre-commit
/// check as chat: a backend error before the first item is a typed 4xx under a
/// bounded window that covers it, and stays an HTTP 200 when the check is
/// skipped. `UntilFirstEvent` reaches this same call site and is covered by the
/// chat tests above.
#[tokio::test]
async fn test_streaming_completions_delayed_backend_error_status_follows_check() {
    for prompt in [
        serde_json::json!("hello"),
        serde_json::json!(["hello", "world"]),
    ] {
        let body = serde_json::json!({
            "model": DELAYED_ERROR_MODEL,
            "stream": true,
            "prompt": prompt,
        });
        let (status, text) = post_streaming_with_check(
            BackendErrorCheck::Bounded(std::time::Duration::from_secs(5)),
            "/v1/completions",
            body.clone(),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "Bounded prompt {prompt}: body: {text}"
        );
        assert!(
            text.contains(INVALID_ARGUMENT_MESSAGE),
            "Bounded prompt {prompt}: expected typed backend error message; got: {text}"
        );

        let (status, text) =
            post_streaming_with_check(BackendErrorCheck::Skip, "/v1/completions", body).await;
        assert_eq!(status, StatusCode::OK, "Skip prompt {prompt}: body: {text}");
    }
}

/// The inflight guard drops after the client already holds the response, so a
/// counter read straight after the request can race it.
async fn wait_for_counter(
    metrics: &Metrics,
    model: &str,
    endpoint: &Endpoint,
    request_type: &RequestType,
    status: &Status,
    error_type: &ErrorType,
    expected: u64,
) {
    timeout(std::time::Duration::from_secs(3), async {
        while metrics.get_request_counter(model, endpoint, request_type, status, error_type)
            != expected
        {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|_| {
        panic!(
            "timed out waiting for {}/{}/{}/{} to reach {expected}; got {}",
            endpoint.as_str(),
            request_type.as_str(),
            status.as_str(),
            error_type.as_str(),
            metrics.get_request_counter(model, endpoint, request_type, status, error_type)
        )
    });
}

/// Start a service that gates streaming on the first backend event, with `/v1/messages`
/// enabled and `engine` serving `DELAYED_ERROR_MODEL` as a chat model.
async fn start_anthropic_first_event_service(
    engine: OpenAIChatCompletionsStreamingEngine,
) -> (
    u16,
    Arc<Metrics>,
    CancellationToken,
    tokio::task::JoinHandle<()>,
) {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_chat_endpoints(true)
        .streaming_backend_error_check(BackendErrorCheck::UntilFirstEvent)
        .build()
        .unwrap();
    let state = service.state_clone();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task =
        tokio::spawn(async move { service.run_with_listener(token, listener).await.unwrap() });
    wait_for_service_ready(port).await;

    let metrics = state.metrics_clone();
    let card = ModelDeploymentCard::with_name_only(DELAYED_ERROR_MODEL);
    state
        .manager()
        .add_chat_completions_model(DELAYED_ERROR_MODEL, card.mdcsum(), engine)
        .unwrap();

    (port, metrics, cancel_token, task)
}

fn anthropic_stream_body() -> serde_json::Value {
    serde_json::json!({
        "model": DELAYED_ERROR_MODEL,
        "stream": true,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    })
}

/// Chat engine whose first event is a capacity rejection after `delay`.
///
/// A rejection is the pre-commit error whose classification the wire status
/// cannot reproduce: `InvalidArgumentEngine`'s bare 400 carries none, and
/// `classify_error_for_metrics` falls back to `Internal` for it — which is what
/// an unclassified guard already reports.
struct OverloadedEngine {
    delay: std::time::Duration,
}

const OVERLOADED_MESSAGE: &str = "every eligible worker is at capacity";

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for OverloadedEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        let (_request, context) = request.transfer(());
        let ctx = context.context();
        let delay = self.delay;
        let stream = stream! {
            tokio::time::sleep(delay).await;
            yield Annotated {
                data: None,
                id: None,
                event: Some("error".to_string()),
                comment: None,
                error: Some(
                    DynamoError::builder()
                        .error_type(DynamoErrorType::ResourceExhausted)
                        .message(OVERLOADED_MESSAGE)
                        .build(),
                ),
            };
        };
        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

/// What [`SilentEngine`] does with the kill a client disconnect delivers.
#[derive(Clone, Copy)]
enum OnKill {
    /// Never resolve, so only the kill arm can end the pre-commit wait.
    StayPending,
    /// End the stream, so the check resolves `Ok` in the same poll as the kill.
    EndStream,
    /// Yield an error frame, so the check resolves `Err` in the same poll as
    /// the kill.
    FailStream,
}

/// Chat engine that yields nothing until its context is killed.
struct SilentEngine {
    on_kill: OnKill,
    started: Arc<AtomicBool>,
    started_notify: Arc<tokio::sync::Notify>,
    cancelled: Arc<AtomicBool>,
    cancelled_notify: Arc<tokio::sync::Notify>,
}

impl SilentEngine {
    fn new(on_kill: OnKill) -> Self {
        Self {
            on_kill,
            started: Arc::new(AtomicBool::new(false)),
            started_notify: Arc::new(tokio::sync::Notify::new()),
            cancelled: Arc::new(AtomicBool::new(false)),
            cancelled_notify: Arc::new(tokio::sync::Notify::new()),
        }
    }

    async fn wait_for_started(&self) {
        wait_for_signal(&self.started, &self.started_notify, "engine start").await;
    }

    async fn wait_for_cancellation(&self) {
        wait_for_signal(
            &self.cancelled,
            &self.cancelled_notify,
            "engine cancellation",
        )
        .await;
    }

    /// Report the kill from the context rather than the generator: the handler
    /// drops the stream when its pre-commit check ends, so a generator that
    /// recorded cancellation after its own `stopped()` would never run again.
    fn watch_for_kill(&self, ctx: &Arc<dyn dynamo_runtime::engine::AsyncEngineContext>) {
        let ctx = ctx.clone();
        let cancelled = self.cancelled.clone();
        let cancelled_notify = self.cancelled_notify.clone();
        tokio::spawn(async move {
            ctx.killed().await;
            cancelled.store(true, Ordering::Release);
            cancelled_notify.notify_one();
        });
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for SilentEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        let (_request, context) = request.transfer(());
        let ctx = context.context();
        self.watch_for_kill(&ctx);

        let started = self.started.clone();
        let started_notify = self.started_notify.clone();
        let on_kill = self.on_kill;
        let kill_ctx = ctx.clone();
        let stream = stream! {
            started.store(true, Ordering::Release);
            started_notify.notify_one();
            match on_kill {
                OnKill::StayPending => std::future::pending::<()>().await,
                OnKill::EndStream => kill_ctx.killed().await,
                OnKill::FailStream => {
                    kill_ctx.killed().await;
                    yield invalid_argument_error_frame();
                }
            }
        };
        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

/// A backend error before the first event carries its own classification into
/// the metric.
///
/// The Anthropic gate rewrites the body into Anthropic's error format, and only
/// the status survives that rewrite. Classifying after it leaves the inflight
/// guard on its `ErrorType::Internal` default, so a capacity rejection is
/// reported as a server fault.
#[tokio::test]
async fn test_anthropic_pre_commit_backend_error_keeps_its_classification() {
    let (port, metrics, cancel_token, task) =
        start_anthropic_first_event_service(Arc::new(OverloadedEngine {
            delay: BACKEND_ERROR_DELAY,
        }))
        .await;

    let response = timeout(
        std::time::Duration::from_secs(5),
        reqwest::Client::new()
            .post(format!("http://localhost:{port}/v1/messages"))
            .json(&anthropic_stream_body())
            .send(),
    )
    .await
    .expect("response headers did not arrive")
    .unwrap();
    assert_eq!(response.status().as_u16(), 529);

    wait_for_counter(
        &metrics,
        DELAYED_ERROR_MODEL,
        &Endpoint::AnthropicMessages,
        &RequestType::Stream,
        &Status::Error,
        &ErrorType::Overload,
        1,
    )
    .await;

    cancel_token.cancel();
    task.await.unwrap();
}

/// A client that hangs up during the pre-commit wait is a cancellation, not an
/// error: same guard, same rewrite, different classification.
#[tokio::test]
async fn test_anthropic_pre_commit_disconnect_is_metered_as_cancelled() {
    let engine = Arc::new(SilentEngine::new(OnKill::StayPending));
    let (port, metrics, cancel_token, task) =
        start_anthropic_first_event_service(engine.clone()).await;

    let request_task = tokio::spawn(async move {
        reqwest::Client::new()
            .post(format!("http://localhost:{port}/v1/messages"))
            .json(&anthropic_stream_body())
            .send()
            .await
    });

    engine.wait_for_started().await;
    request_task.abort();
    assert!(request_task.await.unwrap_err().is_cancelled());
    engine.wait_for_cancellation().await;

    wait_for_counter(
        &metrics,
        DELAYED_ERROR_MODEL,
        &Endpoint::AnthropicMessages,
        &RequestType::Stream,
        &Status::Error,
        &ErrorType::Cancelled,
        1,
    )
    .await;

    cancel_token.cancel();
    task.await.unwrap();
}

/// A non-streaming response assembled after the client hung up is never
/// delivered, so it is metered as a cancellation, as chat and Responses do.
#[tokio::test]
async fn test_anthropic_unary_disconnect_is_metered_as_cancelled() {
    let engine = Arc::new(SilentEngine::new(OnKill::EndStream));
    let (port, metrics, cancel_token, task) =
        start_anthropic_first_event_service(engine.clone()).await;

    let mut body = anthropic_stream_body();
    body["stream"] = serde_json::json!(false);
    let request_task = tokio::spawn(async move {
        reqwest::Client::new()
            .post(format!("http://localhost:{port}/v1/messages"))
            .json(&body)
            .send()
            .await
    });

    engine.wait_for_started().await;
    request_task.abort();
    assert!(request_task.await.unwrap_err().is_cancelled());
    engine.wait_for_cancellation().await;

    wait_for_counter(
        &metrics,
        DELAYED_ERROR_MODEL,
        &Endpoint::AnthropicMessages,
        &RequestType::Unary,
        &Status::Error,
        &ErrorType::Cancelled,
        1,
    )
    .await;

    cancel_token.cancel();
    task.await.unwrap();
}

/// Sends one token and then fails, so a non-streaming request passes the first-event
/// check and fails while its response is aggregated.
struct FailAfterFirstTokenEngine {}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for FailAfterFirstTokenEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        let (request, context) = request.transfer(());
        let ctx = context.context();
        let mut generator = request.response_generator(ctx.id().to_string());
        let stream = stream! {
            let output = generator.create_choice(0, Some("choice 0".to_string()), None, None);
            yield Annotated::from_data(output);
            yield invalid_argument_error_frame();
        };
        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

/// The completion line of a non-streaming request that fails during aggregation carries
/// the status the client received.
#[tokio::test]
async fn test_anthropic_unary_aggregation_error_records_http_status() {
    let (port, _metrics, cancel_token, task) =
        start_anthropic_first_event_service(Arc::new(FailAfterFirstTokenEngine {})).await;

    let mut body = anthropic_stream_body();
    body["stream"] = serde_json::json!(false);
    let (captured, guard) = request_log::capture();
    let response = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/messages"))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    captured.wait_for_completed(1).await;
    drop(guard);

    {
        let events = captured.events.lock().unwrap();
        let completed: Vec<_> = events
            .iter()
            .filter(|event| event.is_request_completed())
            .collect();
        assert_eq!(completed.len(), 1, "{events:#?}");
        assert_eq!(
            completed[0]
                .span_fields
                .get("http_status")
                .map(String::as_str),
            Some("400"),
            "{events:#?}"
        );
    }

    cancel_token.cancel();
    task.await.unwrap();
}

/// A disconnect during the pre-commit wait is one disconnect, metered as a
/// cancellation, whatever the backend does with the kill.
///
/// Route handlers run detached, so a handler outlives its connection. A
/// disconnect during the wait was recorded twice: once when the armed
/// connection handle dropped, and again when the response — finished for a
/// client already gone — was dropped unpolled with its stream handle still
/// armed. A backend that ends its stream on the kill resolves the check `Ok`
/// in the same poll as the kill, and one that fails its stream resolves it
/// `Err`; both results are for a connection that is gone.
async fn assert_pre_commit_disconnect_is_recorded_once(on_kill: OnKill) {
    const MODEL: &str = "slow-first-event-model";

    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_chat_endpoints(true)
        .streaming_backend_error_check(BackendErrorCheck::UntilFirstEvent)
        .build()
        .unwrap();
    let state = service.state_clone();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let metrics = state.metrics_clone();
    let card = ModelDeploymentCard::with_name_only(MODEL);
    let engine = Arc::new(SilentEngine::new(on_kill));
    state
        .manager()
        .add_chat_completions_model(MODEL, card.mdcsum(), engine.clone())
        .unwrap();

    let request_task = tokio::spawn(async move {
        reqwest::Client::new()
            .post(format!("http://localhost:{port}/v1/chat/completions"))
            .json(&serde_json::json!({
                "model": MODEL,
                "stream": true,
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .send()
            .await
    });

    engine.wait_for_started().await;
    request_task.abort();
    assert!(request_task.await.unwrap_err().is_cancelled());
    engine.wait_for_cancellation().await;

    wait_for_counter(
        &metrics,
        MODEL,
        &Endpoint::ChatCompletions,
        &RequestType::Stream,
        &Status::Error,
        &ErrorType::Cancelled,
        1,
    )
    .await;
    // The request counter moves when the handler's guard drops; a second
    // disconnect, if the handler produced one, is recorded by the connection
    // monitor task after that. Give it a scheduling window so the assertions
    // below can see it.
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    assert_eq!(
        metrics.get_client_disconnect_count(),
        1,
        "one disconnect must be recorded once"
    );
    let cancellation_labels = dynamo_metrics::request::CancellationLabels {
        model: MODEL.to_string(),
        endpoint: Endpoint::ChatCompletions.to_string(),
        request_type: RequestType::Stream.as_str().to_string(),
    };
    assert_eq!(
        metrics.get_cancellation_count(&cancellation_labels),
        1,
        "one disconnect must be one cancellation"
    );
    assert_eq!(
        metrics.get_inflight_count(MODEL),
        0,
        "the handler must release its inflight slot"
    );

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_disconnect_during_pre_commit_wait_is_recorded_once() {
    for on_kill in [OnKill::StayPending, OnKill::EndStream, OnKill::FailStream] {
        assert_pre_commit_disconnect_is_recorded_once(on_kill).await;
    }
}

const BATCH_FAILING_PROMPT: &str = "fail-before-first-event";

/// Completions engine for batch preflight coverage: the prompt that reads
/// [`BATCH_FAILING_PROMPT`] fails its own check immediately, and every other
/// prompt runs until its context is killed, recording that it was.
struct BatchSiblingEngine {
    started: Arc<AtomicBool>,
    started_notify: Arc<tokio::sync::Notify>,
    cancelled: Arc<AtomicBool>,
    cancelled_notify: Arc<tokio::sync::Notify>,
}

impl BatchSiblingEngine {
    fn new() -> Self {
        Self {
            started: Arc::new(AtomicBool::new(false)),
            started_notify: Arc::new(tokio::sync::Notify::new()),
            cancelled: Arc::new(AtomicBool::new(false)),
            cancelled_notify: Arc::new(tokio::sync::Notify::new()),
        }
    }

    async fn wait_for_sibling_started(&self) {
        wait_for_signal(&self.started, &self.started_notify, "sibling start").await;
    }

    async fn wait_for_sibling_cancellation(&self) {
        wait_for_signal(
            &self.cancelled,
            &self.cancelled_notify,
            "sibling cancellation",
        )
        .await;
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateCompletionRequest>,
        ManyOut<Annotated<NvCreateCompletionResponse>>,
        Error,
    > for BatchSiblingEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateCompletionResponse>>, Error> {
        let fails = matches!(
            &request.inner.prompt,
            dynamo_protocols::types::Prompt::String(prompt) if prompt == BATCH_FAILING_PROMPT
        );
        let (_request, context) = request.transfer(());
        let ctx = context.context();

        if fails {
            let stream = stream! { yield invalid_argument_error_frame(); };
            return Ok(ResponseStream::new(Box::pin(stream), ctx));
        }

        // Watch the context, not the generator: the failing prompt's error
        // makes the handler drop every sibling stream, so a cancellation
        // recorded inside this generator would never run.
        let ctx_clone = ctx.clone();
        let cancelled = self.cancelled.clone();
        let cancelled_notify = self.cancelled_notify.clone();
        tokio::spawn(async move {
            ctx_clone.killed().await;
            cancelled.store(true, Ordering::Release);
            cancelled_notify.notify_one();
        });

        let started = self.started.clone();
        let started_notify = self.started_notify.clone();
        let stream = stream! {
            started.store(true, Ordering::Release);
            started_notify.notify_one();
            std::future::pending::<()>().await;
            yield invalid_argument_error_frame();
        };

        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

/// One prompt's preflight error stops the prompts still running behind it.
///
/// Each prompt gets its own context so it can carry its own request id. Before
/// those contexts were linked to the request, the failing prompt returned an
/// HTTP error and dropped its siblings' streams without killing them, leaving
/// backends generating for a response that would never be sent.
#[tokio::test]
async fn test_batch_preflight_error_kills_sibling_prompts() {
    const MODEL: &str = "batch-sibling-model";

    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_cmpl_endpoints(true)
        .streaming_backend_error_check(BackendErrorCheck::UntilFirstEvent)
        .build()
        .unwrap();
    let state = service.state_clone();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let card = ModelDeploymentCard::with_name_only(MODEL);
    let engine = Arc::new(BatchSiblingEngine::new());
    state
        .manager()
        .add_completions_model(MODEL, card.mdcsum(), engine.clone())
        .unwrap();

    let request_task = tokio::spawn(async move {
        reqwest::Client::new()
            .post(format!("http://localhost:{port}/v1/completions"))
            .json(&serde_json::json!({
                "model": MODEL,
                "stream": true,
                // The sibling is first so it is running by the time the second
                // prompt's check fails.
                "prompt": ["keep-generating", BATCH_FAILING_PROMPT],
            }))
            .send()
            .await
    });

    engine.wait_for_sibling_started().await;
    let response = timeout(std::time::Duration::from_secs(5), request_task)
        .await
        .expect("response headers did not arrive")
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    engine.wait_for_sibling_cancellation().await;

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_audio_speech_streams_worker_chunks() {
    let engine = Arc::new(ChunkedAudioEngine::default());
    let (port, cancel_token, task) = start_audio_service(engine.clone()).await;

    let response = timeout(
        std::time::Duration::from_secs(1),
        reqwest::Client::new()
            .post(format!("http://localhost:{port}/v1/audio/speech"))
            .json(&serde_json::json!({
                "model": "audio-model",
                "input": "hello",
                "response_format": "pcm"
            }))
            .send(),
    )
    .await
    .expect("response headers should arrive with the first audio chunk")
    .unwrap();
    assert!(response.status().is_success());
    assert_eq!(response.headers().get("content-type").unwrap(), "audio/pcm");
    assert_eq!(response.content_length(), None);

    let mut chunks = response.bytes_stream();
    let first = timeout(std::time::Duration::from_secs(1), chunks.next())
        .await
        .expect("first chunk should be available immediately")
        .unwrap()
        .unwrap();
    assert_eq!(first, "first-");

    engine.release.notify_one();
    let second = timeout(std::time::Duration::from_secs(1), chunks.next())
        .await
        .expect("second chunk should arrive after release")
        .unwrap()
        .unwrap();
    assert_eq!(second, "second");
    assert!(chunks.next().await.is_none());

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_audio_speech_buffers_complete_response_with_content_length() {
    for (response_format, speed, content_type) in
        [("mp3", None, "audio/mpeg"), ("wav", Some(2.0), "audio/wav")]
    {
        let engine = Arc::new(CompleteAudioEngine::default());
        let (port, cancel_token, task) = start_audio_service(engine.clone()).await;

        let mut body = serde_json::json!({
            "model": "audio-model",
            "input": "hello",
            "response_format": response_format
        });
        if let Some(speed) = speed {
            body["speed"] = speed.into();
        }
        let client = reqwest::Client::new();
        let mut request = Box::pin(
            client
                .post(format!("http://localhost:{port}/v1/audio/speech"))
                .json(&body)
                .send(),
        );
        timeout(std::time::Duration::from_secs(1), async {
            tokio::select! {
                result = &mut request => {
                    panic!("response headers arrived before complete-file encoding: {result:?}");
                }
                _ = engine.waiting.notified() => {}
            }
        })
        .await
        .expect("worker should reach the complete-file gate");

        engine.release.notify_one();
        let response = timeout(std::time::Duration::from_secs(1), request)
            .await
            .expect("complete audio should arrive after release")
            .unwrap();
        assert!(response.status().is_success());
        assert_eq!(
            response.headers().get("content-type").unwrap(),
            content_type
        );
        assert_eq!(
            response.content_length(),
            Some(b"complete-audio".len() as u64)
        );
        assert_eq!(response.bytes().await.unwrap(), "complete-audio");

        cancel_token.cancel();
        task.await.unwrap().unwrap();
    }
}

#[tokio::test]
async fn test_audio_speech_alias_meters_under_primary_model() {
    const PRIMARY: &str = "audio-model";
    const ALIAS: &str = "audio-model-alias";

    let engine = Arc::new(CompleteAudioEngine::default());
    // `Notify` keeps one permit from a `notify_one` that arrives before the
    // wait, so arming it here lets the engine run straight through without a
    // second task to release it.
    engine.release.notify_one();

    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder().port(port).build().unwrap();
    service
        .enable_model_endpoint(EndpointType::Audios, true)
        .unwrap();
    let state = service.state_clone();
    let card = ModelDeploymentCard::with_name_only(PRIMARY);
    state
        .manager()
        .add_audios_model(PRIMARY, card.mdcsum(), engine.clone())
        .unwrap();
    // Audio requests resolve an alias through its primary model registration.
    assert!(state.manager().register_alias(ALIAS, PRIMARY));

    let token = CancellationToken::new();
    let task = service.spawn_with_listener(token.clone(), listener).await;
    wait_for_service_ready(port).await;

    let response = timeout(
        std::time::Duration::from_secs(5),
        reqwest::Client::new()
            .post(format!("http://localhost:{port}/v1/audio/speech"))
            .json(&serde_json::json!({
                "model": ALIAS,
                "input": "hello",
                "response_format": "mp3"
            }))
            .send(),
    )
    .await
    .expect("audio speech request should complete")
    .unwrap();
    assert!(response.status().is_success());
    assert_eq!(response.bytes().await.unwrap(), "complete-audio");

    let metrics = state.metrics_clone();
    let counter = |model: &str| {
        metrics.get_request_counter(
            model,
            &Endpoint::Audios,
            &RequestType::Unary,
            &Status::Success,
            &ErrorType::None,
        )
    };
    assert_eq!(counter(PRIMARY), 1);
    assert_eq!(counter(ALIAS), 0);

    token.cancel();
    task.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_audio_speech_disconnect_before_first_chunk_cancels_engine() {
    let engine = Arc::new(FirstAudioGateEngine::default());
    let (port, cancel_token, task) = start_audio_service(engine.clone()).await;

    let client = reqwest::Client::new();
    let mut request = Box::pin(
        client
            .post(format!("http://localhost:{port}/v1/audio/speech"))
            .json(&serde_json::json!({
                "model": "audio-model",
                "input": "hello",
                "response_format": "pcm"
            }))
            .send(),
    );

    timeout(std::time::Duration::from_secs(5), async {
        tokio::select! {
            result = &mut request => {
                panic!("request completed before first audio: {result:?}");
            }
            _ = engine.started.notified() => {}
        }
    })
    .await
    .expect("audio engine should have started");
    drop(request);

    timeout(
        std::time::Duration::from_secs(2),
        engine.cancelled.notified(),
    )
    .await
    .expect("disconnect before first audio must cancel the engine context");

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

/// Audio engine that must not receive a request. The frontend rejects the
/// request before dispatch. A call to `generate` is a test failure.
struct UncalledAudiosEngine {}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateAudioSpeechRequest>,
        ManyOut<Annotated<NvAudioSpeechResponse>>,
        Error,
    > for UncalledAudiosEngine
{
    async fn generate(
        &self,
        _request: SingleIn<NvCreateAudioSpeechRequest>,
    ) -> Result<ManyOut<Annotated<NvAudioSpeechResponse>>, Error> {
        anyhow::bail!("engine must not be reached by a rejected request")
    }
}

/// The frontend owns the `speed` range rule (0.25 to 4.0). A value outside
/// the range returns a 400 that names the field. The engine does not see the
/// request.
#[tokio::test]
async fn test_audio_speech_speed_out_of_range_returns_400() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder().port(port).build().unwrap();
    service
        .enable_model_endpoint(dynamo_model_card::endpoint_type::EndpointType::Audios, true)
        .unwrap();

    let state = service.state_clone();
    let manager = state.manager();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task =
        tokio::spawn(async move { service.run_with_listener(token.clone(), listener).await });
    wait_for_service_ready(port).await;

    let card = ModelDeploymentCard::with_name_only("tts-model");
    manager
        .add_audios_model(
            "tts-model",
            card.mdcsum(),
            Arc::new(UncalledAudiosEngine {}),
        )
        .unwrap();

    let response = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/audio/speech"))
        .json(&serde_json::json!({
            "model": "tts-model",
            "input": "The quick brown fox jumps over the lazy dog.",
            "speed": 99.0,
        }))
        .send()
        .await
        .expect("POST /v1/audio/speech");

    let status = response.status();
    let text = response.text().await.unwrap_or_default();

    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "a speed outside 0.25-4.0 must return HTTP 400; got {status}, body: {text}"
    );
    assert!(
        text.contains("speed"),
        "expected the validation message to name the offending field; got: {text}"
    );

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

/// Audio engine whose only response frame is a `Backend(InvalidArgument)`
/// error — models a worker rejecting the request during deserialization
/// (e.g. a `task_type` value outside the backend's accepted set).
struct InvalidArgumentAudiosEngine {}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<dynamo_frontend_protocols::openai::audios::NvCreateAudioSpeechRequest>,
        ManyOut<Annotated<dynamo_frontend_protocols::openai::audios::NvAudioSpeechResponse>>,
        Error,
    > for InvalidArgumentAudiosEngine
{
    async fn generate(
        &self,
        request: SingleIn<dynamo_frontend_protocols::openai::audios::NvCreateAudioSpeechRequest>,
    ) -> Result<
        ManyOut<Annotated<dynamo_frontend_protocols::openai::audios::NvAudioSpeechResponse>>,
        Error,
    > {
        use dynamo_runtime::error::{BackendError, ErrorType as DynErrorType};
        let (_request, context) = request.transfer(());
        let ctx = context.context();
        let stream = stream! {
            yield Annotated::<dynamo_frontend_protocols::openai::audios::NvAudioSpeechResponse> {
                data: None,
                id: None,
                event: Some("error".to_string()),
                comment: None,
                error: Some(
                    DynamoError::builder()
                        .error_type(DynErrorType::Backend(BackendError::InvalidArgument))
                        .message(
                            "ValidationError: 1 validation error for NvCreateAudioSpeechRequest \
                             task_type Input should be 'CustomVoice', 'VoiceDesign', 'Base'",
                        )
                        .public_message("Invalid task_type")
                        .build(),
                ),
            };
        };
        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

/// The `/v1/audio/speech` request schema is looser in the frontend than in the
/// worker (the worker constrains e.g. `task_type` to a model-specific set), so
/// out-of-range values can only be rejected worker-side. That rejection must
/// reach the caller as a 4xx carrying the backend's message, not as a 500
/// about folding the audio stream.
#[tokio::test]
async fn test_audio_speech_backend_invalid_argument_returns_4xx() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder().port(port).build().unwrap();
    service
        .enable_model_endpoint(dynamo_model_card::endpoint_type::EndpointType::Audios, true)
        .unwrap();

    let state = service.state_clone();
    let manager = state.manager();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task =
        tokio::spawn(async move { service.run_with_listener(token.clone(), listener).await });
    wait_for_service_ready(port).await;

    let registry = Registry::new();
    let card = ModelDeploymentCard::with_name_only("tts-model");
    manager
        .add_audios_model(
            "tts-model",
            card.mdcsum(),
            Arc::new(InvalidArgumentAudiosEngine {}),
        )
        .unwrap();

    let metrics = state.metrics_clone();
    metrics.register(&registry).unwrap();

    let response = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/audio/speech"))
        .json(&serde_json::json!({
            "model": "tts-model",
            "input": "The quick brown fox jumps over the lazy dog.",
            "voice": "vivian",
            "language": "English",
            "task_type": "NotARealTaskType",
        }))
        .send()
        .await
        .expect("POST /v1/audio/speech");

    let status = response.status();
    let text = response.text().await.unwrap_or_default();

    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "Backend(InvalidArgument) on /v1/audio/speech must land as HTTP 400; got {status}, body: {text}"
    );
    assert!(
        text.contains("task_type"),
        "expected the backend validation message to name the offending field; got: {text}"
    );

    // The 400 is a client error, so it must be metered as a validation
    // failure rather than an internal one.
    compare_counter(
        &metrics,
        "tts-model",
        &Endpoint::Audios,
        &RequestType::Stream,
        &Status::Error,
        &ErrorType::Validation,
        1,
    );

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

/// Audio engine that completes normally but reports `status: "failed"`, the
/// shape a worker uses to signal it could not produce audio.
struct FailedStatusAudiosEngine {}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<dynamo_frontend_protocols::openai::audios::NvCreateAudioSpeechRequest>,
        ManyOut<Annotated<dynamo_frontend_protocols::openai::audios::NvAudioSpeechResponse>>,
        Error,
    > for FailedStatusAudiosEngine
{
    async fn generate(
        &self,
        request: SingleIn<dynamo_frontend_protocols::openai::audios::NvCreateAudioSpeechRequest>,
    ) -> Result<
        ManyOut<Annotated<dynamo_frontend_protocols::openai::audios::NvAudioSpeechResponse>>,
        Error,
    > {
        use dynamo_frontend_protocols::openai::audios::NvAudioSpeechResponse;
        let (_request, context) = request.transfer(());
        let ctx = context.context();
        let stream = stream! {
            yield Annotated::from_data(NvAudioSpeechResponse {
                status: "failed".to_string(),
                error: Some("voice cloning failed".to_string()),
                ..NvAudioSpeechResponse::empty()
            });
        };
        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

/// A worker-reported `status: "failed"` returns 400, so it must meter as a
/// client error too. The inflight guard defaults to `internal` when unmarked,
/// which would book this 400 as a server fault.
#[tokio::test]
async fn test_audio_speech_failed_status_meters_as_client_error() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder().port(port).build().unwrap();
    service
        .enable_model_endpoint(dynamo_model_card::endpoint_type::EndpointType::Audios, true)
        .unwrap();

    let state = service.state_clone();
    let manager = state.manager();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task =
        tokio::spawn(async move { service.run_with_listener(token.clone(), listener).await });
    wait_for_service_ready(port).await;

    let registry = Registry::new();
    let card = ModelDeploymentCard::with_name_only("tts-model");
    manager
        .add_audios_model(
            "tts-model",
            card.mdcsum(),
            Arc::new(FailedStatusAudiosEngine {}),
        )
        .unwrap();

    let metrics = state.metrics_clone();
    metrics.register(&registry).unwrap();

    let response = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/audio/speech"))
        .json(&serde_json::json!({"model": "tts-model", "input": "hello"}))
        .send()
        .await
        .expect("POST /v1/audio/speech");

    let status = response.status();
    let text = response.text().await.unwrap_or_default();

    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {text}");
    assert!(
        text.contains("voice cloning failed"),
        "the worker's failure reason must reach the caller; got: {text}"
    );

    compare_counter(
        &metrics,
        "tts-model",
        &Endpoint::Audios,
        &RequestType::Stream,
        &Status::Error,
        &ErrorType::Validation,
        1,
    );

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

/// Engine registered only so the classify/pooling routes resolve a model; the
/// validation errors under test are rejected before the engine is reached.
struct UncalledPoolingFamilyEngine {}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<dynamo_frontend_protocols::openai::classify::NvCreateClassifyRequest>,
        ManyOut<Annotated<dynamo_frontend_protocols::openai::classify::NvCreateClassifyResponse>>,
        Error,
    > for UncalledPoolingFamilyEngine
{
    async fn generate(
        &self,
        _request: SingleIn<dynamo_frontend_protocols::openai::classify::NvCreateClassifyRequest>,
    ) -> Result<
        ManyOut<Annotated<dynamo_frontend_protocols::openai::classify::NvCreateClassifyResponse>>,
        Error,
    > {
        anyhow::bail!("engine must not be reached by a rejected request")
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<dynamo_frontend_protocols::openai::pooling::NvCreatePoolingRequest>,
        ManyOut<Annotated<dynamo_frontend_protocols::openai::pooling::NvCreatePoolingResponse>>,
        Error,
    > for UncalledPoolingFamilyEngine
{
    async fn generate(
        &self,
        _request: SingleIn<dynamo_frontend_protocols::openai::pooling::NvCreatePoolingRequest>,
    ) -> Result<
        ManyOut<Annotated<dynamo_frontend_protocols::openai::pooling::NvCreatePoolingResponse>>,
        Error,
    > {
        anyhow::bail!("engine must not be reached by a rejected request")
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<dynamo_frontend_protocols::openai::rerank::NvCreateRerankRequest>,
        ManyOut<Annotated<dynamo_frontend_protocols::openai::rerank::NvCreateRerankResponse>>,
        Error,
    > for UncalledPoolingFamilyEngine
{
    async fn generate(
        &self,
        request: SingleIn<dynamo_frontend_protocols::openai::rerank::NvCreateRerankRequest>,
    ) -> Result<
        ManyOut<Annotated<dynamo_frontend_protocols::openai::rerank::NvCreateRerankResponse>>,
        Error,
    > {
        use dynamo_frontend_protocols::openai::rerank::{NvCreateRerankResponse, RerankResult};

        let (_request, context) = request.transfer(());
        let response_ctx = context.context();
        let stream = stream! {
            yield Annotated::from_data(NvCreateRerankResponse(vec![
                RerankResult {
                    score: 0.9,
                    index: 1,
                    document: Some("second".to_string()),
                    meta_info: None,
                },
                RerankResult {
                    score: 0.2,
                    index: 0,
                    document: Some("first".to_string()),
                    meta_info: None,
                },
            ]));
        };
        Ok(ResponseStream::new(Box::pin(stream), response_ctx))
    }
}

#[tokio::test]
async fn test_completion_stop_token_overflow_is_metered() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .enable_cmpl_endpoints(true)
        .build()
        .unwrap();
    let state = service.state_clone();
    let card = ModelDeploymentCard::with_name_only("foo");
    state
        .manager()
        .add_completions_model("foo", card.mdcsum(), Arc::new(AlwaysFailEngine {}))
        .unwrap();
    let metrics = state.metrics_clone();
    let registry = Registry::new();
    metrics.register(&registry).unwrap();

    let cancel = CancellationToken::new();
    let task = service.spawn_with_listener(cancel.clone(), listener).await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(5))
        .build()
        .unwrap();

    for streaming in [false, true] {
        for (index, prompt) in [serde_json::json!("hi"), serde_json::json!(["hi", "bye"])]
            .into_iter()
            .enumerate()
        {
            let response = client
                .post(format!("http://localhost:{port}/v1/completions"))
                .json(&serde_json::json!({
                    "model": "foo",
                    "prompt": prompt,
                    "stream": streaming,
                    "stop": (0..20).collect::<Vec<u32>>(),
                    "stop_token_ids": (100..120).collect::<Vec<u32>>()
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(
                response
                    .text()
                    .await
                    .unwrap()
                    .contains("Maximum of 32 stop token IDs allowed, got 40")
            );
            compare_counter(
                &metrics,
                "foo",
                &Endpoint::Completions,
                &if streaming {
                    RequestType::Stream
                } else {
                    RequestType::Unary
                },
                &Status::Error,
                &ErrorType::Validation,
                (index + 1) as u64,
            );
        }
    }

    cancel.cancel();
    timeout(std::time::Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

/// A request rejected by handler-local validation must still be counted in
/// `requests_total` with `error_type=validation`, like `chat_completions`.
/// Validating before the inflight guard would drop these 400s from metrics
/// (and from the "request completed" log the guard emits on drop).
#[tokio::test]
async fn test_pooling_family_validation_errors_are_metered() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder().port(port).build().unwrap();
    service
        .enable_model_endpoint(
            dynamo_model_card::endpoint_type::EndpointType::Classify,
            true,
        )
        .unwrap();
    service
        .enable_model_endpoint(
            dynamo_model_card::endpoint_type::EndpointType::Pooling,
            true,
        )
        .unwrap();
    service
        .enable_model_endpoint(dynamo_model_card::endpoint_type::EndpointType::Rerank, true)
        .unwrap();

    let state = service.state_clone();
    let manager = state.manager();

    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task =
        tokio::spawn(async move { service.run_with_listener(token.clone(), listener).await });
    wait_for_service_ready(port).await;

    let registry = Registry::new();
    let card = ModelDeploymentCard::with_name_only("foo");
    let engine = Arc::new(UncalledPoolingFamilyEngine {});
    manager
        .add_classify_model("foo", card.mdcsum(), engine.clone())
        .unwrap();
    manager
        .add_pooling_model("foo", card.mdcsum(), engine.clone())
        .unwrap();
    manager
        .add_rerank_model("foo", card.mdcsum(), engine)
        .unwrap();

    let metrics = state.metrics_clone();
    metrics.register(&registry).unwrap();

    let client = reqwest::Client::new();

    // ==== /v1/classify: empty cache_salt ====
    let response = client
        .post(format!("http://localhost:{port}/v1/classify"))
        .json(&serde_json::json!({"model": "foo", "input": "hi", "cache_salt": ""}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    compare_counter(
        &metrics,
        "foo",
        &Endpoint::Classify,
        &RequestType::Unary,
        &Status::Error,
        &ErrorType::Validation,
        1,
    );

    // ==== /v1/rerank: successful responses preserve SGLang's bare-array shape ====
    let response = client
        .post(format!("http://localhost:{port}/v1/rerank"))
        .json(&serde_json::json!({
            "model": "foo",
            "query": "query",
            "documents": ["first", "second"]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.json::<serde_json::Value>().await.unwrap(),
        serde_json::json!([
            {"score": 0.9, "index": 1, "document": "second"},
            {"score": 0.2, "index": 0, "document": "first"}
        ])
    );

    // ==== /v1/pooling: empty cache_salt ====
    let response = client
        .post(format!("http://localhost:{port}/v1/pooling"))
        .json(&serde_json::json!({"model": "foo", "input": "hi", "cache_salt": ""}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    compare_counter(
        &metrics,
        "foo",
        &Endpoint::Pooling,
        &RequestType::Unary,
        &Status::Error,
        &ErrorType::Validation,
        1,
    );

    // ==== /v1/pooling: unsupported dimensions ====
    let response = client
        .post(format!("http://localhost:{port}/v1/pooling"))
        .json(&serde_json::json!({"model": "foo", "input": "hi", "dimensions": 8}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    compare_counter(
        &metrics,
        "foo",
        &Endpoint::Pooling,
        &RequestType::Unary,
        &Status::Error,
        &ErrorType::Validation,
        2,
    );

    // ==== /v1/rerank: top_n must be positive ====
    let response = client
        .post(format!("http://localhost:{port}/v1/rerank"))
        .json(&serde_json::json!({
            "model": "foo",
            "query": "query",
            "documents": ["document"],
            "top_n": 0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    compare_counter(
        &metrics,
        "foo",
        &Endpoint::Rerank,
        &RequestType::Unary,
        &Status::Error,
        &ErrorType::Validation,
        1,
    );

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

// =============================================================================
// Images route error surfacing: worker exception -> annotated error event ->
// stream fold -> from_anyhow classification -> HTTP status/body.
// Regression coverage for the images fold: reverting the from_anyhow routing
// (back to a hardcoded generic 500) fails the 400 test below.
// =============================================================================

use dynamo_discovery::types::openai::images::OpenAIImagesStreamingEngine;
use dynamo_frontend_protocols::openai::images::{NvCreateImageRequest, NvImagesResponse};
use dynamo_frontend_protocols::openai::videos::{NvCreateVideoRequest, NvVideosResponse};

/// Images engine whose stream carries a single error annotation, emulating a
/// worker that raised during generation (Annotated::from_err on the wire).
struct ErrorImagesEngine {
    error: DynamoError,
}

#[async_trait]
impl AsyncEngine<SingleIn<NvCreateImageRequest>, ManyOut<Annotated<NvImagesResponse>>, Error>
    for ErrorImagesEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateImageRequest>,
    ) -> Result<ManyOut<Annotated<NvImagesResponse>>, Error> {
        let (_request, context) = request.transfer(());
        let ctx = context.context();
        let error = self.error.clone();
        let stream = stream! {
            yield Annotated::<NvImagesResponse> {
                data: None,
                id: None,
                event: Some("error".to_string()),
                comment: None,
                error: Some(error),
            };
        };
        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

async fn start_images_service(
    engine: OpenAIImagesStreamingEngine,
) -> (
    u16,
    CancellationToken,
    tokio::task::JoinHandle<anyhow::Result<()>>,
) {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder().port(port).build().unwrap();
    service
        .enable_model_endpoint(EndpointType::Images, true)
        .unwrap();
    let card = ModelDeploymentCard::with_name_only("image-model");
    service
        .state_clone()
        .manager()
        .add_images_model("image-model", card.mdcsum(), engine)
        .unwrap();

    let token = CancellationToken::new();
    let task = service.spawn_with_listener(token.clone(), listener).await;
    wait_for_service_ready(port).await;
    (port, token, task)
}

async fn post_images_generation(port: u16) -> reqwest::Response {
    reqwest::Client::new()
        .post(format!("http://localhost:{}/v1/images/generations", port))
        .json(&serde_json::json!({
            "model": "image-model",
            "prompt": "a red apple",
        }))
        .send()
        .await
        .unwrap()
}

struct LargeImageEngine;

#[async_trait]
impl AsyncEngine<SingleIn<NvCreateImageRequest>, ManyOut<Annotated<NvImagesResponse>>, Error>
    for LargeImageEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateImageRequest>,
    ) -> Result<ManyOut<Annotated<NvImagesResponse>>, Error> {
        let (_, context) = request.transfer(());
        let response = large_image_response();
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter([Annotated::from_data(response)])),
            context.context(),
        ))
    }
}

fn large_image_response() -> NvImagesResponse {
    use dynamo_frontend_protocols::openai::images::ImageData;

    let mut response = NvImagesResponse::empty();
    response.created = 1;
    response.data.push(ImageData {
        b64_json: Some("aZ09".repeat(32 * 1024)),
        revised_prompt: None,
        url: None,
    });
    response
}

#[tokio::test]
async fn test_images_large_response_preserves_content_length_and_json() {
    let (port, cancel, task) = start_images_service(Arc::new(LargeImageEngine)).await;
    timeout(std::time::Duration::from_secs(5), async {
        let response = post_images_generation(port).await;
        let expected = serde_json::to_vec(&large_image_response()).unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["content-type"], "application/json");
        assert_eq!(
            response.headers()["content-length"],
            expected.len().to_string()
        );
        assert_eq!(response.bytes().await.unwrap().as_ref(), expected);
    })
    .await
    .unwrap();
    cancel.cancel();
    timeout(std::time::Duration::from_secs(5), task)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

/// Images engine that must not receive a request. The frontend rejects the
/// request before dispatch. A call to `generate` is a test failure.
struct UncalledImagesEngine {}

#[async_trait]
impl AsyncEngine<SingleIn<NvCreateImageRequest>, ManyOut<Annotated<NvImagesResponse>>, Error>
    for UncalledImagesEngine
{
    async fn generate(
        &self,
        _request: SingleIn<NvCreateImageRequest>,
    ) -> Result<ManyOut<Annotated<NvImagesResponse>>, Error> {
        anyhow::bail!("engine must not be reached by a rejected request")
    }
}

/// The frontend owns the `n` range rule (1 to 10) and the
/// `nvext.num_inference_steps` lower bound. A value outside the range
/// returns a 400 that states the rule. The engine does not see the request.
#[tokio::test]
async fn test_images_out_of_range_values_return_400() {
    let (port, token, task) = start_images_service(Arc::new(UncalledImagesEngine {})).await;

    for (body, rule) in [
        (
            serde_json::json!({"model": "image-model", "prompt": "a red apple", "n": 0}),
            "n must be between 1 and 10",
        ),
        (
            serde_json::json!({
                "model": "image-model",
                "prompt": "a red apple",
                "nvext": {"num_inference_steps": 0},
            }),
            "num_inference_steps must be at least 1",
        ),
    ] {
        let response = reqwest::Client::new()
            .post(format!("http://localhost:{}/v1/images/generations", port))
            .json(&body)
            .send()
            .await
            .unwrap();

        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "{body} must return HTTP 400; got {status}, body: {text}"
        );
        assert!(
            text.contains(rule),
            "expected the validation message for {body} to state the rule; got: {text}"
        );
    }

    token.cancel();
    task.await.unwrap().unwrap();
}

/// Videos engine that must not receive a request. The frontend rejects the
/// request before dispatch. A call to `generate` is a test failure.
struct UncalledVideosEngine {}

#[async_trait]
impl AsyncEngine<SingleIn<NvCreateVideoRequest>, ManyOut<Annotated<NvVideosResponse>>, Error>
    for UncalledVideosEngine
{
    async fn generate(
        &self,
        _request: SingleIn<NvCreateVideoRequest>,
    ) -> Result<ManyOut<Annotated<NvVideosResponse>>, Error> {
        anyhow::bail!("engine must not be reached by a rejected request")
    }
}

/// The frontend owns the `seconds`, `nvext.fps`, and
/// `nvext.num_inference_steps` lower bounds. A value below 1 returns a 400
/// that states the rule. The engine does not see the request.
#[tokio::test]
async fn test_videos_non_positive_counts_return_400() {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder().port(port).build().unwrap();
    service
        .enable_model_endpoint(EndpointType::Videos, true)
        .unwrap();
    let card = ModelDeploymentCard::with_name_only("video-model");
    service
        .state_clone()
        .manager()
        .add_videos_model(
            "video-model",
            card.mdcsum(),
            Arc::new(UncalledVideosEngine {}),
        )
        .unwrap();
    let token = CancellationToken::new();
    let task = service.spawn_with_listener(token.clone(), listener).await;
    wait_for_service_ready(port).await;

    for (body, rule) in [
        (
            serde_json::json!({"model": "video-model", "prompt": "cat", "seconds": 0}),
            "seconds must be at least 1",
        ),
        (
            serde_json::json!({"model": "video-model", "prompt": "cat", "nvext": {"fps": 0}}),
            "fps must be at least 1",
        ),
        (
            serde_json::json!({
                "model": "video-model",
                "prompt": "cat",
                "nvext": {"num_inference_steps": 0},
            }),
            "num_inference_steps must be at least 1",
        ),
    ] {
        for path in ["/v1/videos", "/v1/videos/sync"] {
            let response = reqwest::Client::new()
                .post(format!("http://localhost:{port}{path}"))
                .json(&body)
                .send()
                .await
                .unwrap();
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{path} with {body} must return HTTP 400; got {status}, body: {text}"
            );
            assert!(
                text.contains(rule),
                "expected the validation message for {path} to state the rule; got: {text}"
            );
        }
    }

    token.cancel();
    task.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_images_worker_invalid_argument_maps_to_400_with_message() {
    let error = DynamoError::builder()
        .error_type(DynamoErrorType::InvalidArgument)
        .message("n must be in [1, 10], got 11")
        .public_message("n must be in [1, 10], got 11")
        .build();
    let engine: OpenAIImagesStreamingEngine = Arc::new(ErrorImagesEngine { error });
    let (port, token, task) = start_images_service(engine).await;

    let response = post_images_generation(port).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = response.text().await.unwrap();
    assert!(
        body.contains("n must be in [1, 10], got 11"),
        "validation message must reach the client, got: {body}"
    );

    token.cancel();
    let _ = task.await;
}

#[tokio::test]
async fn test_images_worker_internal_error_maps_to_sanitized_500() {
    let error = DynamoError::msg("secret internal detail: db password");
    let engine: OpenAIImagesStreamingEngine = Arc::new(ErrorImagesEngine { error });
    let (port, token, task) = start_images_service(engine).await;

    let response = post_images_generation(port).await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = response.text().await.unwrap();
    assert!(
        !body.contains("secret internal detail"),
        "internal details must not leak to the client, got: {body}"
    );

    token.cancel();
    let _ = task.await;
}

mod zero_top_logprobs {
    //! CPU HTTP regressions for chosen-token logprobs without top alternatives.
    //!
    //! Backend output is injected deterministically; these tests exercise the real
    //! Rust delta converter, HTTP aggregation, and SSE serialization, not inference.

    use std::time::Duration;

    use dynamo_frontend_protocols::{
        Annotated,
        openai::{DeltaGeneratorExt, chat_completions::NvCreateChatCompletionRequest},
        worker::{FinishReason, llm_backend::BackendOutput},
    };
    use serde_json::{Value, json};

    use super::http_harness::{HarnessService, MODEL, parse_json_sse};
    use super::scripted_chat_engine::Script;

    const TOKENS: [(&str, u32, f64); 2] = [("Hello", 42, -0.125), ("!", 99, -0.75)];

    fn request_body(stream: bool) -> Value {
        json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_completion_tokens": TOKENS.len(),
            "stream": stream,
            "logprobs": true,
            "top_logprobs": 0,
        })
    }

    fn converted_backend_script(body: &Value) -> Script {
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(body.clone()).expect("invalid regression request");
        // Backend preprocessing enables final usage for nonstreaming requests;
        // the backend always returns chunks for the HTTP handler to aggregate.
        request.enable_usage_for_nonstreaming(request.inner.stream.unwrap_or(false));
        let mut generator = request.response_generator("zero-top-regression".to_string());
        generator.update_isl(3);

        let mut chunks: Script = TOKENS
            .iter()
            .enumerate()
            .map(|(index, &(token, token_id, logprob))| {
                generator
                    .choice_from_postprocessor(BackendOutput {
                        token_ids: vec![token_id],
                        tokens: vec![Some(token.to_string())],
                        text: Some(token.to_string()),
                        cum_log_probs: None,
                        log_probs: Some(vec![logprob]),
                        top_logprobs: None,
                        finish_reason: (index + 1 == TOKENS.len()).then_some(FinishReason::Stop),
                        stop_reason: None,
                        index: Some(0),
                        completion_usage: None,
                        disaggregated_params: None,
                        encoder_result: None,
                        worker_trace_link: None,
                        engine_data: None,
                        routing_data: None,
                        jailed_text: None,
                    })
                    .expect("backend output conversion failed")
            })
            .map(Annotated::from_data)
            .collect();
        if generator.is_usage_enabled() {
            chunks.push(Annotated::from_data(generator.create_usage_chunk()));
        }
        chunks
    }

    fn assert_chosen_logprobs(content: &Value, expected: &[(&str, u32, f64)]) {
        let entries = content
            .as_array()
            .expect("HTTP logprobs.content must contain chosen-token entries, not null");
        assert_eq!(entries.len(), expected.len());
        for (entry, &(token, token_id, logprob)) in entries.iter().zip(expected) {
            assert_eq!(entry["token"], token);
            assert_eq!(entry["token_id"], token_id);
            assert_eq!(entry["bytes"], json!(token.as_bytes()));
            let actual = entry["logprob"]
                .as_f64()
                .expect("chosen-token logprob must be numeric");
            assert!(actual.is_finite());
            assert_eq!(actual, logprob);
            assert_eq!(entry["top_logprobs"], json!([]));
        }
    }

    async fn assert_http_response(stream: bool) {
        let body = request_body(stream);
        // Do not assert on the generated chunks before sending the HTTP request:
        // the regression must be observable in the actual HTTP response body.
        let svc = HarnessService::start([converted_backend_script(&body)]).await;
        let response = svc
            .client
            .post(format!("{}/v1/chat/completions", svc.base_url))
            .timeout(Duration::from_secs(5))
            .json(&body)
            .send()
            .await
            .expect("POST /v1/chat/completions failed");
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let content_type = response.headers()[reqwest::header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .to_string();
        let raw = response.text().await.expect("failed to read HTTP response");
        println!("stream={stream}, top_logprobs=0, HTTP response:\n{raw}");

        if stream {
            assert!(content_type.starts_with("text/event-stream"));
            let events = parse_json_sse(&raw).await.expect("invalid SSE response");
            // The shared message codec consumes the terminal [DONE] sentinel.
            assert_eq!(raw.matches("data: [DONE]").count(), 1);
            let chunks: Vec<&Value> = events.iter().map(|event| &event.data).collect();
            assert_eq!(chunks.len(), TOKENS.len());
            for (index, chunk) in chunks.iter().enumerate() {
                assert_eq!(chunk["choices"].as_array().unwrap().len(), 1);
                let choice = &chunk["choices"][0];
                assert_eq!(choice["delta"]["content"], TOKENS[index].0);
                assert_chosen_logprobs(&choice["logprobs"]["content"], &TOKENS[index..=index]);
            }
            assert_eq!(
                chunks.last().unwrap()["choices"][0]["finish_reason"],
                "stop"
            );
        } else {
            assert!(content_type.starts_with("application/json"));
            let response: Value = serde_json::from_str(&raw).expect("invalid JSON response");
            assert_eq!(response["choices"].as_array().unwrap().len(), 1);
            let choice = &response["choices"][0];
            assert_eq!(choice["message"]["content"], "Hello!");
            assert_eq!(choice["finish_reason"], "stop");
            assert_chosen_logprobs(&choice["logprobs"]["content"], &TOKENS);
        }

        // The shared harness uses precomputed chunks. Check that the real incoming
        // request retained the same converter options used to prepare that script.
        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].inner.logprobs, Some(true));
        assert_eq!(requests[0].inner.top_logprobs, Some(0));
        assert_eq!(requests[0].inner.stream, Some(stream));
        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    }

    async fn run_case(stream: bool) {
        tokio::time::timeout(Duration::from_secs(15), assert_http_response(stream))
            .await
            .expect("logprobs HTTP regression timed out");
    }

    #[tokio::test]
    async fn top_zero_preserves_chosen_logprobs() {
        for stream in [false, true] {
            run_case(stream).await;
        }
    }
}

async fn check_reject_media_openai(status: StatusCode) {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .enable_chat_endpoints(true)
        .enable_responses_endpoints(true)
        .media_rejection(
            dynamo_model_card::frontend_config::MediaRejectionConfig::new(true, status.as_u16())
                .unwrap(),
        )
        .port(port)
        .build()
        .unwrap();
    let state = service.state_clone();
    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap();
    let mut card = ModelDeploymentCard::with_name_only("text-only");
    card.runtime_config
        .set_engine_specific(
            dynamo_model_card::local_model::runtime_config::SUPPORTED_INPUT_MODALITIES,
            vec!["text"],
        )
        .unwrap();
    let checksum = card.mdcsum().to_string();
    let engine = Arc::new(NvExtCaptureEngine::default());
    state
        .manager()
        .add_chat_completions_model_with_card("text-only", &checksum, card, engine.clone())
        .unwrap();

    let url = format!("http://localhost:{port}/v1/chat/completions");
    let cases = [
        (
            "/v1/chat/completions",
            "image_url",
            serde_json::json!({
                "model": "text-only",
                "stream": true,
                "messages": [
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                    ]},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "continue"}
                ]
            }),
        ),
        (
            "/v1/responses",
            "image_url",
            serde_json::json!({
                "model": "text-only",
                "stream": true,
                "input": [{"role": "user", "content": [
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
                ]}]
            }),
        ),
        (
            "/v1/chat/completions",
            "input_audio",
            serde_json::json!({
                "model": "text-only",
                "stream": true,
                "messages": [
                    {"role": "user", "content": [{
                        "type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}
                    }]},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "continue"}
                ]
            }),
        ),
        (
            "/v1/chat/completions",
            "image_url",
            serde_json::json!({
                "model": "unregistered-model",
                "stream": true,
                "messages": [{"role": "user", "content": [{
                    "type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}
                }]}]
            }),
        ),
    ];
    let url_media_cases = ["image_url", "video_url", "audio_url"]
        .into_iter()
        .flat_map(|content_type| {
            ["user", "tool"].into_iter().map(move |role| {
                (
                    "/v1/chat/completions",
                    content_type,
                    serde_json::json!({
                        "model": "text-only",
                        "stream": true,
                        "messages": [
                            {"role": "user", "content": "inspect the media"},
                            {"role": "assistant", "content": null, "tool_calls": [{
                                "id": "call_1", "type": "function",
                                "function": {"name": "inspect", "arguments": "{}"}
                            }]},
                            {"role": role, "tool_call_id": "call_1", "content": [{
                                "type": content_type,
                                (content_type): {"url": "https://example.com/media"}
                            }]}
                        ]
                    }),
                )
            })
        });
    let responses_image_cases = [false, true].into_iter().flat_map(|strict| {
        ["user", "system", "developer", "assistant"]
            .into_iter()
            .filter_map(move |role| {
                if strict && role == "assistant" {
                    return None;
                }
                let mut message = serde_json::json!({"role": role, "content": [
                    {"type": "input_image", "file_id": "file-image"}
                ]});
                if strict {
                    message["type"] = serde_json::json!("message");
                }
                Some((
                    "/v1/responses",
                    "image_url",
                    serde_json::json!({
                        "model": "text-only", "stream": true,
                        "input": [message, {"role": "user", "content": "continue"}]
                    }),
                ))
            })
    });
    let tool_image_case = (
        "/v1/responses",
        "image_url",
        serde_json::json!({
            "model": "text-only", "stream": true,
            "input": [{"type": "function_call_output", "call_id": "call_1", "output": [
                {"type": "input_image", "file_id": "file-image"}
            ]}]
        }),
    );
    for (path, content_type, request) in cases
        .into_iter()
        .chain(url_media_cases)
        .chain(responses_image_cases)
        .chain([tool_image_case])
    {
        let metric_model = state
            .manager()
            .metric_model_for(request["model"].as_str().unwrap())
            .to_string();
        let endpoint = if path == "/v1/responses" {
            Endpoint::Responses
        } else {
            Endpoint::ChatCompletions
        };
        let metrics = state.metrics_clone();
        let refusals_before = metrics.get_request_counter(
            &metric_model,
            &endpoint,
            &RequestType::Stream,
            &Status::Error,
            &ErrorType::UnsupportedModality,
        );
        let overloads_before = metrics.get_request_counter(
            &metric_model,
            &endpoint,
            &RequestType::Stream,
            &Status::Error,
            &ErrorType::Overload,
        );
        let response = client
            .post(format!("http://localhost:{port}{path}"))
            .json(&request)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), status, "{path}");
        let body: serde_json::Value = response.json().await.unwrap();
        assert_eq!(body["code"], status.as_u16(), "{path}");
        assert_eq!(
            body["message"],
            format!(
                "Model does not accept {} input; received unsupported content type '{content_type}'.",
                if content_type == "input_audio" {
                    "audio"
                } else {
                    content_type.trim_end_matches("_url")
                }
            ),
            "{path}: {content_type}"
        );
        compare_counter(
            &metrics,
            &metric_model,
            &endpoint,
            &RequestType::Stream,
            &Status::Error,
            &ErrorType::UnsupportedModality,
            refusals_before + 1,
        );
        compare_counter(
            &metrics,
            &metric_model,
            &endpoint,
            &RequestType::Stream,
            &Status::Error,
            &ErrorType::Overload,
            overloads_before,
        );
        assert!(
            engine.nvext.lock().unwrap().is_none(),
            "refused request must not reach the engine: {path}"
        );

        let response = client
            .post(format!("http://localhost:{port}{path}"))
            .json(&serde_json::json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{path}");
        let body: serde_json::Value = response.json().await.unwrap();
        assert_eq!(body["code"], 400, "{path}");
        assert!(
            body["message"]
                .as_str()
                .is_some_and(|value| !value.is_empty())
        );
    }

    let response = client
        .post(&url)
        .json(&serde_json::json!({
            "model": "text-only",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success(), "{}", response.status());
    assert!(engine.nvext.lock().unwrap().is_some());

    state.start_draining();
    let response = client
        .post(format!("http://localhost:{port}/v1/responses"))
        .json(&serde_json::json!({
            "model": "text-only",
            "input": [{"role": "user", "content": [
                {"type": "input_image", "file_id": "file-image"}
            ]}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "readiness must precede native media classification"
    );

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

async fn check_reject_media_anthropic(status: StatusCode) {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .media_rejection(
            dynamo_model_card::frontend_config::MediaRejectionConfig::new(true, status.as_u16())
                .unwrap(),
        )
        .port(port)
        .build()
        .unwrap();
    let state = service.state_clone();
    let token = CancellationToken::new();
    let cancel_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(token, listener).await });
    wait_for_service_ready(port).await;

    let mut card = ModelDeploymentCard::with_name_only("text-only");
    card.runtime_config
        .set_engine_specific(
            dynamo_model_card::local_model::runtime_config::SUPPORTED_INPUT_MODALITIES,
            vec!["text"],
        )
        .unwrap();
    let checksum = card.mdcsum().to_string();
    let engine = Arc::new(NvExtCaptureEngine::default());
    state
        .manager()
        .add_chat_completions_model_with_card("text-only", &checksum, card, engine.clone())
        .unwrap();
    let metric_model = state.manager().metric_model_for("text-only").to_string();
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap();
    let image_sources = [
        serde_json::json!({"type": "base64", "media_type": "image/png", "data": "AAAA"}),
        serde_json::json!({"type": "url", "url": "https://example.com/a.png"}),
    ];
    for source in image_sources {
        for in_tool_result in [false, true] {
            let image = serde_json::json!({"type": "image", "source": source});
            let content = if in_tool_result {
                serde_json::json!([{"type": "tool_result", "tool_use_id": "call_1", "content": [{"type": "text", "text": "caption"}, image]}])
            } else {
                serde_json::json!([image])
            };
            let before = state.metrics_clone().get_request_counter(
                &metric_model,
                &Endpoint::AnthropicMessages,
                &RequestType::Unary,
                &Status::Error,
                &ErrorType::UnsupportedModality,
            );
            let response = client
                .post(format!("http://localhost:{port}/v1/messages"))
                .json(&serde_json::json!({
                    "model": "text-only", "max_tokens": 16,
                    "messages": [{"role": "user", "content": content}]
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                status,
                "tool_result={in_tool_result}, source={source}"
            );
            let request_id = response.headers()["request-id"]
                .to_str()
                .unwrap()
                .to_owned();
            let body: serde_json::Value = response.json().await.unwrap();
            assert_eq!(body["type"], "error");
            assert_eq!(body["request_id"], request_id);
            assert_eq!(body["error"]["type"], "invalid_request_error");
            assert_eq!(
                body["error"]["message"],
                "Model does not accept image input; received unsupported content type 'image_url'."
            );
            assert!(engine.messages.lock().unwrap().is_none());
            compare_counter(
                &state.metrics_clone(),
                &metric_model,
                &Endpoint::AnthropicMessages,
                &RequestType::Unary,
                &Status::Error,
                &ErrorType::UnsupportedModality,
                before + 1,
            );
        }
    }

    for invalid_field in ["model", "max_tokens", "role"] {
        let mut request = serde_json::json!({
            "model": "unregistered", "max_tokens": 16,
            "messages": [{"role": "user", "content": [{
                "type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}
            }]}]
        });
        match invalid_field {
            "model" => {
                request.as_object_mut().unwrap().remove("model");
            }
            "max_tokens" => request["max_tokens"] = serde_json::json!(0),
            _ => request["messages"][0]["role"] = serde_json::json!("invalid"),
        }
        let response = client
            .post(format!("http://localhost:{port}/v1/messages"))
            .json(&request)
            .send()
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            StatusCode::BAD_REQUEST,
            "{invalid_field}"
        );
    }

    let response = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/messages"))
        .json(&serde_json::json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|value| !value.is_empty())
    );

    cancel_token.cancel();
    task.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_reject_media_refuses_before_routing() {
    for s in [
        StatusCode::TOO_MANY_REQUESTS,
        StatusCode::UNPROCESSABLE_ENTITY,
    ] {
        check_reject_media_openai(s).await;
        check_reject_media_anthropic(s).await;
    }
    check_reject_media_anthropic(StatusCode::UNSUPPORTED_MEDIA_TYPE).await;
}

#[tokio::test]
async fn test_reject_media_disabled_preserves_anthropic_model_lookup_precedence() {
    let svc = http_harness::HarnessService::start([]).await;
    let response = svc
        .client
        .post(format!("{}/v1/messages", svc.base_url))
        .json(&serde_json::json!({
            "model": "unregistered", "max_tokens": 16,
            "messages": [{"role": "user", "content": [{
                "type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}
            }]}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["error"]["type"], "not_found_error");
    assert!(svc.engine.take_requests().await.is_empty());
    svc.shutdown().await;
}

#[tokio::test]
async fn test_reject_media_disabled_preserves_backend_422_through_http_middleware() {
    let engine = Arc::new(scripted_chat_engine::ScriptedChatEngine::new([Err(
        HttpError {
            code: 422,
            message: "private backend diagnostic".into(),
        }
        .into(),
    )]));
    let svc = http_harness::HarnessService::start_with_engine(engine).await;
    let response = svc
        .client
        .post(format!("{}/v1/chat/completions", svc.base_url))
        .json(&serde_json::json!({
            "model": http_harness::MODEL,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let body: serde_json::Value = response.json().await.unwrap();
    assert_eq!(body["message"], "Unprocessable Entity");
    assert_eq!(body["code"], 422);
    assert_eq!(svc.engine.take_requests().await.len(), 1);
    svc.shutdown().await;
}

/// HTTP service with text-only, image-capable, and unknown-modality deployments
/// sharing one capture engine.
struct ImageOmissionService {
    port: u16,
    engine: Arc<NvExtCaptureEngine>,
    client: reqwest::Client,
    cancel: CancellationToken,
    join: tokio::task::JoinHandle<anyhow::Result<()>>,
}

impl ImageOmissionService {
    async fn start() -> Self {
        use dynamo_model_card::local_model::runtime_config::SUPPORTED_INPUT_MODALITIES;
        let (listener, port) = bind_random_port().await;
        let service = HttpService::builder()
            .port(port)
            .host("127.0.0.1")
            .enable_chat_endpoints(true)
            .enable_responses_endpoints(true)
            .build()
            .unwrap();
        let state = service.state_clone();
        let engine = Arc::new(NvExtCaptureEngine::default());
        for (name, modalities) in [
            ("text-only", Some(vec!["text"])),
            ("vision", Some(vec!["text", "image"])),
            ("unknown", None),
        ] {
            let mut card = ModelDeploymentCard::with_name_only(name);
            if let Some(modalities) = modalities {
                card.runtime_config
                    .set_engine_specific(SUPPORTED_INPUT_MODALITIES, modalities)
                    .unwrap();
            }
            let checksum = card.mdcsum().to_string();
            state
                .manager()
                .add_chat_completions_model_with_card(name, &checksum, card, engine.clone())
                .unwrap();
        }
        let cancel = CancellationToken::new();
        let join = service.spawn_with_listener(cancel.clone(), listener).await;
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(std::time::Duration::from_secs(10))
            .build()
            .unwrap();
        Self {
            port,
            engine,
            client,
            cancel,
            join,
        }
    }
}

#[test]
fn test_chat_engine_tuple_apis_stay_public() {
    let manager = dynamo_discovery::ModelManager::new();
    let card = ModelDeploymentCard::with_name_only("model");
    let checksum = card.mdcsum().to_string();
    manager
        .add_chat_completions_model_with_card(
            "model",
            &checksum,
            card,
            Arc::new(NvExtCaptureEngine::default()),
        )
        .unwrap();
    let (_, _): (
        OpenAIChatCompletionsStreamingEngine,
        dynamo_frontend_protocols::openai::ParsingOptions,
    ) = manager
        .get_chat_completions_engine_with_parsing("model")
        .unwrap();
    let unsupported: Option<(
        OpenAIChatCompletionsStreamingEngine,
        dynamo_frontend_protocols::openai::ParsingOptions,
    )> = manager
        .get_chat_completions_engine_with_parsing_for_capability("model", "unsupported")
        .unwrap();
    assert!(unsupported.is_none());
}

#[tokio::test]
async fn test_image_omission_replaces_images_only_for_text_only_models() {
    let ImageOmissionService {
        port,
        engine,
        client,
        cancel,
        join,
    } = ImageOmissionService::start().await;
    for name in ["text-only", "vision", "unknown"] {
        for (path, mut body) in [
            (
                "/v1/chat/completions",
                serde_json::json!({"messages":[{"role":"user","content":[
                {"type":"text","text":"before"}, {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},
                {"type":"text","text":"after"}]}]}),
            ),
            (
                "/v1/responses",
                serde_json::json!({"input":[{"role":"user","content":[
                {"type":"input_text","text":"before"}, {"type":"input_image","image_url":"data:image/png;base64,AAAA"},
                {"type":"input_text","text":"after"}]}]}),
            ),
            (
                "/v1/messages",
                serde_json::json!({"max_tokens":1,"messages":[{"role":"user","content":[
                {"type":"text","text":"before"}, {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},
                {"type":"text","text":"after"}]}]}),
            ),
            (
                "/v1/responses",
                serde_json::json!({"input":[
                    {"type":"function_call", "call_id":"call_1", "name":"inspect", "arguments":"{}"},
                    {"type":"function_call_output", "call_id":"call_1", "output":[
                        {"type":"input_text", "text":"before"},
                        {"type":"input_image", "image_url":"data:image/png;base64,AAAA"},
                        {"type":"input_text", "text":"after"}
                    ]}
                ]}),
            ),
        ] {
            body["model"] = serde_json::json!(name);
            let input_kind = body
                .pointer("/input/0/type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("message")
                .to_owned();
            let response = client
                .post(format!("http://127.0.0.1:{port}{path}"))
                .json(&body)
                .send()
                .await
                .unwrap();
            let status = response.status();
            let body = response.text().await.unwrap();
            assert_eq!(status, StatusCode::OK, "{name} {path} {input_kind}: {body}");
            let captured = engine.messages.lock().unwrap().take().unwrap();
            let captured = captured.to_string();
            assert_eq!(
                captured.contains("[image omitted]"),
                name == "text-only",
                "{name} {path}: {captured}"
            );
            assert_eq!(
                captured.contains("image_url"),
                name != "text-only",
                "{name} {path}: {captured}"
            );
            assert!(captured.contains("before") && captured.contains("after"));
            if name == "text-only" {
                assert!(
                    captured.find("before").unwrap() < captured.find("[image omitted]").unwrap()
                );
                assert!(
                    captured.find("[image omitted]").unwrap() < captured.find("after").unwrap()
                );
            }
        }
    }
    cancel.cancel();
    join.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_image_omission_replaces_file_id_and_url_sources() {
    let ImageOmissionService {
        port,
        engine,
        client,
        cancel,
        join,
    } = ImageOmissionService::start().await;
    let response = client
        .post(format!("http://127.0.0.1:{port}/v1/responses"))
        .json(&serde_json::json!({"model":"text-only", "input":[
            {"type":"function_call_output", "call_id":"call_1", "output":[
                {"type":"input_image", "file_id":"file-image"}
            ]}
        ]}))
        .send()
        .await
        .unwrap();
    let status = response.status();
    let body = response.text().await.unwrap();
    assert_eq!(status, StatusCode::OK, "function call output: {body}");
    let captured = engine.messages.lock().unwrap().take().unwrap().to_string();
    assert!(captured.contains("[image omitted]"));
    assert!(!captured.contains("image_url") && !captured.contains("file-image"));
    let url_image = serde_json::json!({
        "type":"image", "source":{"type":"url","url":"https://invalid.invalid/image"}
    });
    let response = client
        .post(format!("http://127.0.0.1:{port}/v1/messages"))
        .json(&serde_json::json!({
            "model":"text-only", "max_tokens":1, "messages":[{"role":"user","content":[url_image]}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let captured = engine.messages.lock().unwrap().take().unwrap().to_string();
    assert!(captured.contains("[image omitted]"));
    assert!(!captured.contains("invalid.invalid"));
    cancel.cancel();
    join.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_image_omission_keeps_anthropic_request_validation() {
    let ImageOmissionService {
        port,
        engine,
        client,
        cancel,
        join,
    } = ImageOmissionService::start().await;
    let duplicate_model = r#"{"model":"text-only","model":"text-only","max_tokens":16,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://invalid.invalid/image"}}]}]}"#;
    let response = client
        .post(format!("http://127.0.0.1:{port}/v1/messages"))
        .header("content-type", "application/json")
        .body(duplicate_model)
        .send()
        .await
        .unwrap();
    assert_eq!(
        response.status(),
        StatusCode::BAD_REQUEST,
        "duplicate fields must survive image omission"
    );
    assert!(engine.messages.lock().unwrap().is_none());

    let invalid_source = r#"{"model":"text-only","max_tokens":1,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"\uD800"}}]}]}"#;
    let response = client
        .post(format!("http://127.0.0.1:{port}/v1/messages"))
        .header("content-type", "application/json")
        .body(invalid_source)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(engine.messages.lock().unwrap().is_none());

    for image in [
        serde_json::json!({"type":"image"}),
        serde_json::json!({"type":"image", "source":{"type":"base64","media_type":"image/png"}}),
        serde_json::json!({"type":"image", "source":{"type":"url","url":null}}),
        serde_json::json!({"type":"image", "source":{"type":"url","url":"https://invalid.invalid/image","data":null}}),
    ] {
        for part in [
            image.clone(),
            serde_json::json!({"type":"tool_result","tool_use_id":"call_1","content":[image]}),
        ] {
            let response = client
                .post(format!("http://127.0.0.1:{port}/v1/messages"))
                .json(&serde_json::json!({
                    "model":"text-only", "max_tokens":1, "messages":[{"role":"user","content":[part]}]
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert!(engine.messages.lock().unwrap().is_none());
        }
    }
    let invalid_extra = r#"{"type":"image","source":{"type":"url","url":"https://invalid.invalid/image"},"extra":"\uD800"}"#;
    for model in ["text-only", "vision", "unknown"] {
        for content in [
            invalid_extra.to_string(),
            format!(
                r#"{{"type":"tool_result","tool_use_id":"call_1","content":[{invalid_extra}]}}"#
            ),
        ] {
            let body = format!(
                r#"{{"model":"{model}","max_tokens":1,"messages":[{{"role":"user","content":[{content}]}}]}}"#
            );
            let response = client
                .post(format!("http://127.0.0.1:{port}/v1/messages"))
                .header("content-type", "application/json")
                .body(body)
                .send()
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::BAD_REQUEST,
                "{model}: invalid image field must be validated before omission"
            );
            assert!(engine.messages.lock().unwrap().is_none());
        }
    }
    cancel.cancel();
    join.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_image_omission_keeps_responses_source_validation() {
    let ImageOmissionService {
        port,
        engine,
        client,
        cancel,
        join,
    } = ImageOmissionService::start().await;
    for model in ["text-only", "vision", "unknown"] {
        for image in [
            serde_json::json!({"type":"input_image"}),
            serde_json::json!({"type":"input_image","file_id":""}),
            serde_json::json!({"type":"input_image","file_id":"  "}),
            serde_json::json!({"type":"input_image","image_url":""}),
            serde_json::json!({"type":"input_image","image_url":"relative.png"}),
            serde_json::json!({"type":"input_image","image_url":"relative.png","file_id":"file-image"}),
        ] {
            for input in [
                serde_json::json!([{"role":"user","content":[image]}]),
                serde_json::json!([{"type":"message","role":"user","content":[image]}]),
                serde_json::json!([{"type":"function_call_output","call_id":"call_1","output":[image]}]),
            ] {
                let response = client
                    .post(format!("http://127.0.0.1:{port}/v1/responses"))
                    .json(&serde_json::json!({"model":model,"input":input}))
                    .send()
                    .await
                    .unwrap();
                assert_eq!(
                    response.status(),
                    StatusCode::BAD_REQUEST,
                    "{model}: image must name a source"
                );
                assert!(engine.messages.lock().unwrap().is_none());
            }
        }
    }
    cancel.cancel();
    join.await.unwrap().unwrap();
}

#[tokio::test]
async fn test_image_omission_leaves_count_tokens_unchanged() {
    let ImageOmissionService {
        port,
        engine: _,
        client,
        cancel,
        join,
    } = ImageOmissionService::start().await;
    let url_image = serde_json::json!({
        "type":"image", "source":{"type":"url","url":"https://invalid.invalid/image"}
    });
    for model in ["text-only", "vision", "unknown"] {
        let response = client.post(format!("http://127.0.0.1:{port}/v1/messages/count_tokens"))
            .json(&serde_json::json!({"model":model,"messages":[{"role":"user","content":[url_image]}]}))
            .send().await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.json::<serde_json::Value>().await.unwrap()["input_tokens"],
            86
        );
    }
    cancel.cancel();
    join.await.unwrap().unwrap();
}
