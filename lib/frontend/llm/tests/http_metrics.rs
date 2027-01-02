// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Error;
use async_stream::stream;
use dynamo_discovery::UNKNOWN_METRIC_MODEL;
use dynamo_frontend_protocols::annotations::LLMMetricAnnotation;
use dynamo_frontend_protocols::{
    Annotated,
    openai::chat_completions::{
        NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
    },
    openai::completions::{NvCreateCompletionRequest, NvCreateCompletionResponse},
};
use dynamo_llm::http::service::service_v2::HttpService;
use dynamo_metrics::request::Endpoint;
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_runtime::metrics::prometheus_names::frontend_service::METRICS_PREFIX_ENV;
use dynamo_runtime::{
    CancellationToken,
    pipeline::{
        AsyncEngine, AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn, async_trait,
    },
};
use std::{sync::Arc, time::Duration};

#[path = "common/ports.rs"]
mod ports;
use ports::bind_random_port;

// Mock engine for testing metrics
struct MockModelEngine {}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for MockModelEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        let (request, context) = request.transfer(());
        let ctx = context.context();

        let mut generator = request.response_generator(ctx.id().to_string());

        let stream = stream! {
            // Simulate some processing time
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;

            // Generate 5 response chunks with LLMMetricAnnotation so that
            // output_sequence_tokens is properly recorded (the histogram only
            // records when osl > 0, which requires the annotation to be present).
            for i in 0..5 {
                let output = generator.create_choice(i, Some(format!("Mock response {i}")), None, None);
                let mut annotated = Annotated::from_data(output);
                let metrics = LLMMetricAnnotation {
                    input_tokens: 5,
                    output_tokens: (i + 1) as usize,
                    chunk_tokens: 1,
                    cached_tokens: None,
                    prefill_worker_id: None,
                    prefill_dp_rank: None,
                    prefill_worker_type: None,
                    decode_worker_id: None,
                    decode_dp_rank: None,
                    decode_worker_type: None,
                    tokenize_latency: None,
                    detokenize_total_latency: None,
                    detokenize_count: None,
                    ..Default::default()
                };
                if let Ok(ann) = metrics.to_annotation::<NvCreateChatCompletionStreamResponse>() {
                    annotated.event = ann.event;
                    annotated.comment = ann.comment;
                }
                yield annotated;
            }
        };

        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

/// Counts the media parts in the incoming request (same enum the preprocessor
/// uses) so the test's asserted counts flow from the actual request inputs.
fn count_request_media(request: &NvCreateChatCompletionRequest) -> (usize, usize, usize) {
    use dynamo_protocols::types::{
        ChatCompletionRequestMessage, ChatCompletionRequestUserMessageContent as Content,
        ChatCompletionRequestUserMessageContentPart as Part,
    };
    let (mut images, mut videos, mut audio) = (0, 0, 0);
    for message in &request.inner.messages {
        if let ChatCompletionRequestMessage::User(user) = message
            && let Content::Array(parts) = &user.content
        {
            for part in parts {
                match part {
                    Part::ImageUrl(_) => images += 1,
                    Part::VideoUrl(_) => videos += 1,
                    Part::AudioUrl(_) => audio += 1,
                    _ => {}
                }
            }
        }
    }
    (images, videos, audio)
}

/// Emits chunks whose `LLMMetricAnnotation` carries the media counts derived from
/// the request, verifying the annotation -> observe -> exposition path end to end.
struct MockMultimodalEngine {}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for MockMultimodalEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        let (request, context) = request.transfer(());
        let ctx = context.context();
        let (image_count, video_count, audio_count) = count_request_media(&request);
        let mut generator = request.response_generator(ctx.id().to_string());

        let stream = stream! {
            for i in 0..3 {
                let output = generator.create_choice(i, Some(format!("chunk {i}")), None, None);
                let mut annotated = Annotated::from_data(output);
                let metrics = LLMMetricAnnotation {
                    input_tokens: 5,
                    output_tokens: (i + 1) as usize,
                    chunk_tokens: 1,
                    image_count,
                    video_count,
                    audio_count,
                    image_tokens: Some(1290),
                    ..Default::default()
                };
                if let Ok(ann) = metrics.to_annotation::<NvCreateChatCompletionStreamResponse>() {
                    annotated.event = ann.event;
                    annotated.comment = ann.comment;
                }
                yield annotated;
            }
        };

        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

/// Engine for pinning the non-streaming handler's observation order. It emits
/// a data-less `llm_metrics` frame first, then holds the content chunk back
/// until the test opens `gate`, so the test can read what the collector has
/// observed while that frame sits in the backend-error preflight buffer.
struct MockGatedMetricsEngine {
    gate: Arc<tokio::sync::Notify>,
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        Error,
    > for MockGatedMetricsEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>, Error> {
        let (request, context) = request.transfer(());
        let ctx = context.context();
        let mut generator = request.response_generator(ctx.id().to_string());
        let gate = Arc::clone(&self.gate);

        let stream = stream! {
            // Leading data-less metrics frame, as legacy engines emit and as the
            // preflight buffers until the first data-bearing event.
            let leading = LLMMetricAnnotation {
                input_tokens: 5,
                output_tokens: 1,
                chunk_tokens: 1,
                ..Default::default()
            };
            yield leading
                .to_annotation::<NvCreateChatCompletionStreamResponse>()
                .expect("metrics serialize");

            // Hold the first data-bearing chunk until the test opens the gate.
            gate.notified().await;

            let output = generator.create_choice(
                0,
                Some("gated".to_string()),
                Some(dynamo_protocols::types::FinishReason::Stop),
                None,
            );
            let mut annotated = Annotated::from_data(output);
            let metrics = LLMMetricAnnotation {
                input_tokens: 5,
                output_tokens: 2,
                chunk_tokens: 1,
                ..Default::default()
            };
            let ann = metrics
                .to_annotation::<NvCreateChatCompletionStreamResponse>()
                .expect("metrics serialize");
            annotated.event = ann.event;
            annotated.comment = ann.comment;
            yield annotated;
        };

        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

/// The completions-shaped twin of [`MockGatedMetricsEngine`]: same leading
/// frame, same gate, so `/v1/completions` pins the same observation order.
struct MockGatedCompletionsEngine {
    gate: Arc<tokio::sync::Notify>,
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateCompletionRequest>,
        ManyOut<Annotated<NvCreateCompletionResponse>>,
        Error,
    > for MockGatedCompletionsEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateCompletionResponse>>, Error> {
        let (request, context) = request.transfer(());
        let ctx = context.context();
        let generator = request.response_generator(ctx.id().to_string());
        let gate = Arc::clone(&self.gate);

        let stream = stream! {
            let leading = LLMMetricAnnotation {
                input_tokens: 5,
                output_tokens: 1,
                chunk_tokens: 1,
                ..Default::default()
            };
            yield leading
                .to_annotation::<NvCreateCompletionResponse>()
                .expect("metrics serialize");

            gate.notified().await;

            let output = generator.create_choice(
                0,
                Some("gated".to_string()),
                Some(dynamo_protocols::types::CompletionFinishReason::Stop),
                None,
            );
            let mut annotated = Annotated::from_data(output);
            let metrics = LLMMetricAnnotation {
                input_tokens: 5,
                output_tokens: 2,
                chunk_tokens: 1,
                ..Default::default()
            };
            let ann = metrics
                .to_annotation::<NvCreateCompletionResponse>()
                .expect("metrics serialize");
            annotated.event = ann.event;
            annotated.comment = ann.comment;
            yield annotated;
        };

        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

#[tokio::test]
async fn test_metrics_prefix_default() {
    // Test default prefix when no env var is set
    temp_env::async_with_vars([(METRICS_PREFIX_ENV, None::<&str>)], async {
        let (listener, port) = bind_random_port().await;
        let service = HttpService::builder().port(port).build().unwrap();
        let token = CancellationToken::new();
        let handle = service.spawn_with_listener(token.clone(), listener).await;
        wait_for_metrics_ready(port).await;

        // Populate labeled metrics
        let state = service.state_clone();
        {
            let _guard = state.metrics_clone().create_inflight_guard(
                "test-model",
                Endpoint::ChatCompletions,
                false,
                "",
            );
        }

        let body = reqwest::get(format!("http://localhost:{}/metrics", port))
            .await
            .unwrap()
            .text()
            .await
            .unwrap();

        // Assert metrics that are actually present in the default configuration
        assert!(body.contains("dynamo_frontend_requests_started_total"));
        assert!(body.contains("dynamo_frontend_requests_total"));
        assert!(body.contains("dynamo_frontend_active_requests"));
        assert!(body.contains("dynamo_frontend_request_duration_seconds"));
        assert!(body.contains("dynamo_frontend_disconnected_clients"));

        token.cancel();
        let _ = handle.await;
    })
    .await;
}

#[tokio::test]
async fn test_metrics_prefix_custom() {
    // Test custom prefix override via environment variable
    temp_env::async_with_vars([(METRICS_PREFIX_ENV, Some("custom_prefix"))], async {
        let (listener, port) = bind_random_port().await;
        let service = HttpService::builder().port(port).build().unwrap();
        let token = CancellationToken::new();
        let handle = service.spawn_with_listener(token.clone(), listener).await;
        wait_for_metrics_ready(port).await;

        // Populate labeled metrics
        let state = service.state_clone();
        {
            let _guard = state.metrics_clone().create_inflight_guard(
                "test-model",
                Endpoint::ChatCompletions,
                true,
                "",
            );
        }

        let body = reqwest::get(format!("http://localhost:{}/metrics", port))
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(body.contains("custom_prefix_requests_started_total"));
        assert!(body.contains("custom_prefix_requests_total"));
        assert!(!body.contains("dynamo_frontend_requests_total"));

        token.cancel();
        let _ = handle.await;
    })
    .await;
}

#[tokio::test]
async fn test_metrics_prefix_sanitized() {
    // Test that invalid prefix characters are sanitized
    temp_env::async_with_vars([(METRICS_PREFIX_ENV, Some("nv-llm/http service"))], async {
        let (listener, port) = bind_random_port().await;
        let service = HttpService::builder().port(port).build().unwrap();
        let token = CancellationToken::new();
        let handle = service.spawn_with_listener(token.clone(), listener).await;
        wait_for_metrics_ready(port).await;

        let state = service.state_clone();
        {
            let _guard = state.metrics_clone().create_inflight_guard(
                "test-model",
                Endpoint::ChatCompletions,
                true,
                "",
            );
        }

        let body = reqwest::get(format!("http://localhost:{}/metrics", port))
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(body.contains("nv_llm_http_service_requests_total"));
        assert!(!body.contains("dynamo_frontend_requests_total"));

        token.cancel();
        let _ = handle.await;
    })
    .await;
}

// Poll /metrics until ready or timeout
async fn wait_for_metrics_ready(port: u16) {
    let url = format!("http://localhost:{}/metrics", port);
    let start = tokio::time::Instant::now();
    let timeout = Duration::from_secs(5);
    loop {
        if start.elapsed() > timeout {
            panic!("Timed out waiting for metrics endpoint at {}", url);
        }
        match reqwest::get(&url).await {
            Ok(resp) if resp.status().is_success() => break,
            _ => tokio::time::sleep(Duration::from_millis(50)).await,
        }
    }
}

#[tokio::test]
async fn test_metrics_with_mock_model() {
    // Test metrics collection with a mock model serving requests
    // Ensure we use the default prefix
    temp_env::async_with_vars([(METRICS_PREFIX_ENV, None::<&str>)], async {
        let (listener, port) = bind_random_port().await;
        let service = HttpService::builder()
            .port(port)
            .enable_chat_endpoints(true)
            .build()
            .unwrap();

        let state = service.state_clone();
        let manager = state.manager();

        // Start the HTTP service
        let token = CancellationToken::new();
        let cancel_token = token.clone();
        let task =
            tokio::spawn(async move { service.run_with_listener(token.clone(), listener).await });

        // Add mock model engine
        let card = ModelDeploymentCard::with_name_only("mockmodel");
        let mock_engine = Arc::new(MockModelEngine {});
        manager
            .add_chat_completions_model("mockmodel", card.mdcsum(), mock_engine)
            .unwrap();

        // Wait for service to be ready
        wait_for_metrics_ready(port).await;

        let client = reqwest::Client::new();

        // Create a chat completion request
        let message = dynamo_protocols::types::ChatCompletionRequestMessage::User(
            dynamo_protocols::types::ChatCompletionRequestUserMessage {
                content: dynamo_protocols::types::ChatCompletionRequestUserMessageContent::Text(
                    "Hello, mock model!".to_string(),
                ),
                name: None,
            },
        );

        let request = dynamo_protocols::types::CreateChatCompletionRequestArgs::default()
            .model("mockmodel")
            .messages(vec![message])
            .max_tokens(50u32)
            .stream(true)
            .build()
            .expect("Failed to build request");

        // Make the request to the HTTP service
        let response = client
            .post(format!("http://localhost:{}/v1/chat/completions", port))
            .json(&request)
            .send()
            .await
            .unwrap();

        assert!(
            response.status().is_success(),
            "Request failed: {:?}",
            response
        );

        // Consume the response stream to complete the request
        let _response_body = response.bytes().await.unwrap();

        // Give some time for metrics to be updated
        tokio::time::sleep(Duration::from_millis(100)).await;

        // Fetch and verify metrics
        let metrics_response = client
            .get(format!("http://localhost:{}/metrics", port))
            .send()
            .await
            .unwrap();

        assert!(metrics_response.status().is_success());
        let metrics_body = metrics_response.text().await.unwrap();

        println!("=== METRICS WITH MOCK MODEL ===");
        println!("{}", metrics_body);
        println!("=== END METRICS ===");

        // Assert that key metrics are present with the mockmodel
        assert!(metrics_body.contains("dynamo_frontend_requests_total"));
        assert!(metrics_body.contains("model=\"mockmodel\""));
        assert!(metrics_body.contains("dynamo_frontend_active_requests"));
        assert!(metrics_body.contains("dynamo_frontend_request_duration_seconds"));
        assert!(metrics_body.contains("dynamo_frontend_output_sequence_tokens"));
        assert!(metrics_body.contains("dynamo_frontend_queued_requests"));

        // Verify specific request counter incremented
        assert!(metrics_body.contains("endpoint=\"chat_completions\""));
        assert!(metrics_body.contains("request_type=\"stream\""));
        assert!(metrics_body.contains("status=\"success\""));

        // Clean up
        cancel_token.cancel();
        task.await.unwrap().unwrap();
    })
    .await;
}

#[tokio::test]
async fn test_multimodal_count_metrics_exposed() {
    // End-to-end: POST a request whose engine emits multimodal counts, consume
    // the stream, then GET /metrics and assert the per-request histograms are
    // registered and exposed with the right sums/count. Covers annotation
    // parsing -> observe -> registration -> Prometheus exposition as one path.
    temp_env::async_with_vars([(METRICS_PREFIX_ENV, None::<&str>)], async {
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
        let task =
            tokio::spawn(async move { service.run_with_listener(token.clone(), listener).await });

        let card = ModelDeploymentCard::with_name_only("mmmodel");
        let mock_engine = Arc::new(MockMultimodalEngine {});
        manager
            .add_chat_completions_model("mmmodel", card.mdcsum(), mock_engine)
            .unwrap();

        wait_for_metrics_ready(port).await;

        let client = reqwest::Client::new();
        // Real mixed-media request (2 images, 1 video); the mock derives the counts
        // from these inputs, so the assertions below reflect the actual request.
        let request = serde_json::json!({
            "model": "mmmodel",
            "stream": true,
            "max_tokens": 50,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "compare"},
                    {"type": "image_url", "image_url": {"url": "http://example.com/a.png"}},
                    {"type": "image_url", "image_url": {"url": "http://example.com/b.png"}},
                    {"type": "video_url", "video_url": {"url": "http://example.com/c.mp4"}}
                ]
            }]
        });

        let response = client
            .post(format!("http://localhost:{}/v1/chat/completions", port))
            .json(&request)
            .send()
            .await
            .unwrap();
        assert!(response.status().is_success());
        let _ = response.bytes().await.unwrap();

        tokio::time::sleep(Duration::from_millis(100)).await;

        let metrics_body = client
            .get(format!("http://localhost:{}/metrics", port))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();

        // Observed once per request; sums == the request's media counts (2/1/0).
        // Trailing newline so a value like `1` can't prefix-match `10`.
        assert!(
            metrics_body
                .contains("dynamo_frontend_images_per_request_count{model=\"mmmodel\"} 1\n"),
            "images_per_request_count should be 1; got:\n{metrics_body}"
        );
        assert!(
            metrics_body.contains("dynamo_frontend_images_per_request_sum{model=\"mmmodel\"} 2\n"),
            "images_per_request_sum should be 2; got:\n{metrics_body}"
        );
        assert!(
            metrics_body.contains("dynamo_frontend_videos_per_request_sum{model=\"mmmodel\"} 1\n"),
            "videos_per_request_sum should be 1; got:\n{metrics_body}"
        );
        assert!(
            metrics_body.contains("dynamo_frontend_audio_per_request_sum{model=\"mmmodel\"} 0\n"),
            "audio_per_request_sum should be 0; got:\n{metrics_body}"
        );
        assert!(
            metrics_body
                .contains("dynamo_frontend_image_tokens_per_request_count{model=\"mmmodel\"} 1\n"),
            "image_tokens_per_request_count should be 1; got:\n{metrics_body}"
        );
        assert!(
            metrics_body
                .contains("dynamo_frontend_image_tokens_per_request_sum{model=\"mmmodel\"} 1290\n"),
            "image_tokens_per_request_sum should be 1290; got:\n{metrics_body}"
        );

        cancel_token.cancel();
        task.await.unwrap().unwrap();
    })
    .await;
}

#[tokio::test]
async fn test_unknown_model_uses_sentinel_label() {
    // Regression test: unknown-model requests must collapse to the bounded
    // sentinel `UNKNOWN_METRIC_MODEL` instead of letting arbitrary
    // client-supplied strings create unbounded Prometheus series. Both the
    // pre-lookup InflightGuard and HttpQueueGuard must use the sentinel from
    // the start, since their Drop impls cannot retroactively relabel children.
    temp_env::async_with_vars([(METRICS_PREFIX_ENV, None::<&str>)], async {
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
        let task =
            tokio::spawn(async move { service.run_with_listener(token.clone(), listener).await });

        // Register exactly one valid model so the manager can distinguish
        // known vs unknown lookups.
        let card = ModelDeploymentCard::with_name_only("mockmodel");
        let mock_engine = Arc::new(MockModelEngine {});
        manager
            .add_chat_completions_model("mockmodel", card.mdcsum(), mock_engine)
            .unwrap();

        wait_for_metrics_ready(port).await;

        let client = reqwest::Client::new();
        let message = dynamo_protocols::types::ChatCompletionRequestMessage::User(
            dynamo_protocols::types::ChatCompletionRequestUserMessage {
                content: dynamo_protocols::types::ChatCompletionRequestUserMessageContent::Text(
                    "hi".to_string(),
                ),
                name: None,
            },
        );

        // Two distinct unknown-model strings exercise the cardinality concern:
        // without the sentinel each would create its own Prometheus child.
        let bogus_models = ["nonexistent-model-1", "Foo"];
        for bogus in bogus_models {
            let request = dynamo_protocols::types::CreateChatCompletionRequestArgs::default()
                .model(bogus)
                .messages(vec![message.clone()])
                .max_tokens(8u32)
                .stream(false)
                .build()
                .expect("Failed to build request");

            let resp = client
                .post(format!("http://localhost:{}/v1/chat/completions", port))
                .json(&request)
                .send()
                .await
                .unwrap();
            // Unknown model must fail. The exact status is not what we're
            // testing; only that the guard's drop path ran.
            assert!(
                !resp.status().is_success(),
                "expected unknown-model request for {bogus} to fail"
            );
        }

        // Give Drop impls time to emit the request counter / duration samples.
        tokio::time::sleep(Duration::from_millis(100)).await;

        let metrics_body = client
            .get(format!("http://localhost:{}/metrics", port))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();

        // Scan only `dynamo_frontend_*` series lines so we don't false-positive
        // on HELP/TYPE descriptors or unrelated metric namespaces:
        //   * at least one such series must carry the sentinel label
        //   * none of them may carry a raw user-supplied bogus name
        let sentinel_needle = format!("model=\"{UNKNOWN_METRIC_MODEL}\"");
        let mut sentinel_seen = false;
        for line in metrics_body.lines() {
            if !line.starts_with("dynamo_frontend_") {
                continue;
            }
            if line.contains(&sentinel_needle) {
                sentinel_seen = true;
            }
            for bogus in bogus_models {
                let needle = format!("model=\"{bogus}\"");
                assert!(
                    !line.contains(&needle),
                    "unknown-model label leaked into Prometheus series: {line}"
                );
            }
        }
        assert!(
            sentinel_seen,
            "expected at least one dynamo_frontend_* series under {sentinel_needle}, got:\n{metrics_body}"
        );

        cancel_token.cancel();
        task.await.unwrap().unwrap();
    })
    .await;
}

/// #11349: a non-streaming handler must observe metrics before the
/// backend-error preflight. The preflight buffers leading data-less
/// annotation frames until the first data-bearing event, so an observer
/// placed after it would stamp TTFT with release time rather than arrival
/// time. The engine holds its first data chunk behind a gate; TTFT must
/// already be exposed on `/metrics` while the gate is closed. With the
/// observer after the preflight the frame sits unobserved in the buffer and
/// the case times out.
///
/// `path` selects the handler under test; `request` is the non-streaming
/// request body for that endpoint. Chat and Responses route to the same
/// chat engine; completions has its own twin with the same gate.
async fn assert_non_streaming_observes_metrics_before_preflight(
    path: &str,
    request: serde_json::Value,
) {
    temp_env::async_with_vars([(METRICS_PREFIX_ENV, None::<&str>)], async {
        let (listener, port) = bind_random_port().await;
        let service = HttpService::builder()
            .port(port)
            .enable_chat_endpoints(true)
            .enable_cmpl_endpoints(true)
            .enable_responses_endpoints(true)
            .build()
            .unwrap();

        let state = service.state_clone();
        let manager = state.manager();

        let token = CancellationToken::new();
        let cancel_token = token.clone();
        let task =
            tokio::spawn(async move { service.run_with_listener(token.clone(), listener).await });

        let gate = Arc::new(tokio::sync::Notify::new());
        let card = ModelDeploymentCard::with_name_only("gatedmodel");
        let engine = Arc::new(MockGatedMetricsEngine {
            gate: Arc::clone(&gate),
        });
        manager
            .add_chat_completions_model("gatedmodel", card.mdcsum(), engine)
            .unwrap();
        manager
            .add_completions_model(
                "gatedmodel",
                card.mdcsum(),
                Arc::new(MockGatedCompletionsEngine {
                    gate: Arc::clone(&gate),
                }),
            )
            .unwrap();

        wait_for_metrics_ready(port).await;

        let client = reqwest::Client::new();
        let metrics_url = format!("http://localhost:{port}/metrics");
        let request_task = {
            let client = client.clone();
            let url = format!("http://localhost:{port}{path}");
            tokio::spawn(async move { client.post(url).json(&request).send().await })
        };

        // While the gate is closed, the only frame the handler has received is
        // the leading metrics frame. Its TTFT must already be exposed.
        let ttft_line =
            "dynamo_frontend_time_to_first_token_seconds_count{model=\"gatedmodel\"} 1\n";
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let mut metrics_body = String::new();
        while !metrics_body.contains(ttft_line) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "{path}: TTFT was not observed while the leading metrics frame sat in the \
                 backend-error preflight buffer; got:\n{metrics_body}"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
            metrics_body = client
                .get(metrics_url.as_str())
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap();
        }

        gate.notify_one();

        let response = request_task.await.unwrap().unwrap();
        assert!(
            response.status().is_success(),
            "{path}: request failed: {response:?}"
        );
        let body: serde_json::Value = response.json().await.unwrap();
        // Exact content per endpoint shape: chat puts it on the message,
        // completions on the choice text, the Responses API on an
        // `output_text` item.
        let content = if path == "/v1/chat/completions" {
            body["choices"][0]["message"]["content"].as_str()
        } else if path == "/v1/completions" {
            body["choices"][0]["text"].as_str()
        } else {
            body["output"].as_array().and_then(|items| {
                items.iter().find_map(|item| {
                    item["content"]
                        .as_array()
                        .and_then(|parts| parts.iter().find_map(|part| part["text"].as_str()))
                })
            })
        };
        assert_eq!(
            content,
            Some("gated"),
            "{path}: response must carry exactly the gated chunk's content; got:\n{body}"
        );

        // Give the handler time to drop the collector, which flushes OSL.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let metrics_body = client
            .get(metrics_url.as_str())
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();

        // Both frames were observed exactly once: 1 + 1 output tokens, OSL 2,
        // ISL 5, and still a single TTFT sample.
        for needle in [
            ttft_line,
            "dynamo_frontend_output_tokens_total{model=\"gatedmodel\"} 2\n",
            "dynamo_frontend_output_sequence_tokens_sum{model=\"gatedmodel\"} 2\n",
            "dynamo_frontend_input_sequence_tokens_sum{model=\"gatedmodel\"} 5\n",
        ] {
            assert!(
                metrics_body.contains(needle),
                "{path}: expected `{}` in metrics; got:\n{metrics_body}",
                needle.trim_end()
            );
        }

        cancel_token.cancel();
        task.await.unwrap().unwrap();
    })
    .await;
}

/// Non-streaming `/v1/chat/completions`: observe → preflight → aggregate.
#[tokio::test]
async fn test_non_streaming_observes_metrics_before_backend_error_preflight() {
    assert_non_streaming_observes_metrics_before_preflight(
        "/v1/chat/completions",
        serde_json::json!({
            "model": "gatedmodel",
            "stream": false,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
}

/// Non-streaming `/v1/completions`: same order through its own engine type.
#[tokio::test]
async fn test_completions_non_streaming_observes_metrics_before_backend_error_preflight() {
    assert_non_streaming_observes_metrics_before_preflight(
        "/v1/completions",
        serde_json::json!({
            "model": "gatedmodel",
            "stream": false,
            "max_tokens": 8,
            "prompt": "hi"
        }),
    )
    .await;
}

/// Non-streaming `/v1/responses` reaches the same chat engine and must keep
/// the same order; reverting only that handler fails
/// this case while the chat case stays green.
#[tokio::test]
async fn test_responses_non_streaming_observes_metrics_before_backend_error_preflight() {
    assert_non_streaming_observes_metrics_before_preflight(
        "/v1/responses",
        serde_json::json!({
            "model": "gatedmodel",
            "stream": false,
            "max_output_tokens": 8,
            "input": "hi"
        }),
    )
    .await;
}

/// Each prompt generates one token with no text yet, then one visible token.
struct MockWithheldTextEngine;

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateCompletionRequest>,
        ManyOut<Annotated<NvCreateCompletionResponse>>,
        Error,
    > for MockWithheldTextEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateCompletionResponse>>, Error> {
        let (request, context) = request.transfer(());
        let ctx = context.context();
        let generator = request.response_generator(ctx.id().to_string());

        let stream = stream! {
            let stop = dynamo_protocols::types::CompletionFinishReason::Stop;
            for (output_tokens, text, finish_reason) in [(1, "", None), (2, "hi", Some(stop))] {
                let mut chunk = Annotated::from_data(generator.create_choice(
                    0,
                    Some(text.to_string()),
                    finish_reason,
                    None,
                ));
                let metrics = LLMMetricAnnotation {
                    input_tokens: 5,
                    output_tokens,
                    chunk_tokens: 1,
                    ..Default::default()
                }
                .to_annotation::<NvCreateCompletionResponse>()
                .expect("metrics serialize");
                chunk.event = metrics.event;
                chunk.comment = metrics.comment;
                yield chunk;
            }
        };

        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}

/// A streaming batch drops chunks with no text before they reach the client. Their
/// tokens still belong to the request's output length.
#[tokio::test]
async fn test_streaming_completion_batch_counts_tokens_of_withheld_text() {
    temp_env::async_with_vars([(METRICS_PREFIX_ENV, None::<&str>)], async {
        let (listener, port) = bind_random_port().await;
        let service = HttpService::builder()
            .port(port)
            .enable_cmpl_endpoints(true)
            .build()
            .unwrap();
        let card = ModelDeploymentCard::with_name_only("withheldmodel");
        service
            .state_clone()
            .manager()
            .add_completions_model(
                "withheldmodel",
                card.mdcsum(),
                Arc::new(MockWithheldTextEngine),
            )
            .unwrap();
        let (token, task) = spawn_service(service, listener);
        wait_for_metrics_ready(port).await;

        let response = reqwest::Client::new()
            .post(format!("http://localhost:{port}/v1/completions"))
            .json(&serde_json::json!({
                "model": "withheldmodel",
                "stream": true,
                "max_tokens": 8,
                "prompt": ["first", "second"]
            }))
            .send()
            .await
            .unwrap();
        assert!(response.status().is_success(), "{response:?}");
        let body = response.text().await.unwrap();
        assert_eq!(body.matches("\"text\":\"hi\"").count(), 2, "{body}");
        assert!(!body.contains("\"text\":\"\""), "{body}");

        // The collector publishes the output length when the handler drops it.
        let expected = "dynamo_frontend_output_sequence_tokens_sum{model=\"withheldmodel\"} 4\n";
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let mut metrics = scrape(port).await;
        while !metrics.contains(expected) && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
            metrics = scrape(port).await;
        }
        assert!(metrics.contains(expected), "{metrics}");

        token.cancel();
        task.await.unwrap().unwrap();
    })
    .await;
}

/// Family names declared by `# TYPE` lines, in order, duplicates kept.
fn declared_families(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| line.strip_prefix("# TYPE "))
        .filter_map(|rest| rest.split_whitespace().next())
        .map(str::to_string)
        .collect()
}

type Names = std::collections::BTreeSet<String>;

fn family_names(families: &[prometheus::proto::MetricFamily]) -> Names {
    families
        .iter()
        .map(|family| family.name().to_string())
        .collect()
}

/// What the DRT's OTLP exporter sends: `otlp_export::run` exports exactly
/// `metric_families_combined()` of the DRT registry.
fn otlp_export_families(drt_metrics: &dynamo_runtime::metrics::MetricsRegistry) -> Names {
    family_names(&drt_metrics.metric_families_combined().families)
}

/// A DistributedRuntime with no external services, for the OTLP export tests.
async fn process_local_drt() -> dynamo_runtime::DistributedRuntime {
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
    DistributedRuntime::new(
        Runtime::from_current().unwrap(),
        DistributedConfig::process_local(),
    )
    .await
    .unwrap()
}

/// Assert that every family in a service's own `registry` is in the DRT's OTLP
/// export -- checked against that registry directly, not only against
/// `/metrics`, which reads the same merged tree as the export. Returns the
/// registry's family names.
fn assert_registry_is_exported(
    registry: &prometheus::Registry,
    drt_metrics: &dynamo_runtime::metrics::MetricsRegistry,
) -> Names {
    let own = family_names(&registry.gather());
    let exported = otlp_export_families(drt_metrics);
    let not_exported: Vec<_> = own.difference(&exported).collect();
    assert!(
        not_exported.is_empty(),
        "in the service's registry but not exported: {not_exported:?}"
    );
    own
}

fn spawn_service(
    service: HttpService,
    listener: tokio::net::TcpListener,
) -> (
    CancellationToken,
    tokio::task::JoinHandle<Result<(), anyhow::Error>>,
) {
    let token = CancellationToken::new();
    let task_token = token.clone();
    let task = tokio::spawn(async move { service.run_with_listener(task_token, listener).await });
    (token, task)
}

async fn chat_once(port: u16, model: &str) {
    let response = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": model,
            "stream": true,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success(), "{response:?}");
    let _ = response.bytes().await.unwrap();
}

async fn scrape(port: u16) -> String {
    reqwest::get(format!("http://localhost:{port}/metrics"))
        .await
        .unwrap()
        .text()
        .await
        .unwrap()
}

/// A frontend wired to a DistributedRuntime exports over OTLP whatever the
/// DRT's `metric_families_combined()` returns. That must include every family
/// in the HTTP service's own registry, and `/metrics` must declare each family
/// once.
///
/// Then the service is shut down and a second one is built on the same DRT:
/// the first one's registry must leave the tree with it, so the second
/// serves and exports only its own values.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_frontend_metrics_reach_the_otlp_export_path() {
    use dynamo_runtime::metrics::MetricsHierarchy;

    temp_env::async_with_vars([(METRICS_PREFIX_ENV, None::<&str>)], async {
        let drt = process_local_drt().await;
        let drt_metrics = drt.get_metrics_registry().clone();
        // A metric the DRT tree owns, so the scrape has both halves to merge.
        drt_metrics
            .add_metric(Box::new(
                prometheus::IntCounter::new(
                    "dynamo_component_otlp_parity_probe_total",
                    "Probe registered on the DRT tree",
                )
                .unwrap(),
            ))
            .unwrap();

        // --- First service: serves one request.
        let (listener, port) = bind_random_port().await;
        let service = HttpService::builder()
            .port(port)
            .enable_chat_endpoints(true)
            .drt_metrics(Some(drt_metrics.clone()))
            .build()
            .unwrap();
        let own_registry = service.prometheus_registry().clone();
        let state = service.state_clone();
        let card = ModelDeploymentCard::with_name_only("otlpmodel");
        state
            .manager()
            .add_chat_completions_model("otlpmodel", card.mdcsum(), Arc::new(MockModelEngine {}))
            .unwrap();
        let (token, task) = spawn_service(service, listener);
        wait_for_metrics_ready(port).await;
        // A labelled family with no children is not gathered at all, so serve
        // one request to give the per-model families a sample.
        chat_once(port, "otlpmodel").await;

        let text = scrape(port).await;
        let declared = declared_families(&text);
        let scraped: Names = declared.iter().cloned().collect();
        let duplicated: Names = scraped
            .iter()
            .filter(|name| declared.iter().filter(|d| d == name).count() > 1)
            .cloned()
            .collect();
        assert!(
            duplicated.is_empty(),
            "/metrics declares these families more than once: {duplicated:?}"
        );
        let own = assert_registry_is_exported(&own_registry, &drt_metrics);
        for name in [
            "dynamo_frontend_requests_total",
            "dynamo_frontend_request_duration_seconds",
            "dynamo_frontend_time_to_first_token_seconds",
        ] {
            assert!(own.contains(name), "{name} not in the service's registry");
        }
        let exported = otlp_export_families(&drt_metrics);
        assert!(exported.contains("dynamo_component_otlp_parity_probe_total"));

        let missing: Vec<_> = scraped.difference(&exported).collect();
        let extra: Vec<_> = exported.difference(&scraped).collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "/metrics and the OTLP export path disagree.\n\
             on /metrics but not exported: {missing:?}\n\
             exported but not on /metrics: {extra:?}"
        );

        // --- Shut the first service down; the task held the last clone.
        token.cancel();
        task.await.unwrap().unwrap();
        drop(state);
        let exported = otlp_export_families(&drt_metrics);
        assert!(
            !exported.contains("dynamo_frontend_requests_total"),
            "a stopped service's metrics are still exported"
        );

        // --- Second service on the same DRT, no requests yet: none of the
        // first service's request series may be served or exported. (Nor are
        // the process-wide request-plane/tokio/transport/frontend-perf statics:
        // they are registered once per process, into the first service's
        // registry only.)
        let (listener, port) = bind_random_port().await;
        let service = HttpService::builder()
            .port(port)
            .enable_chat_endpoints(true)
            .drt_metrics(Some(drt_metrics.clone()))
            .build()
            .unwrap();
        let (token, task) = spawn_service(service, listener);
        wait_for_metrics_ready(port).await;
        let text = scrape(port).await;
        let served: Names = declared_families(&text).into_iter().collect();
        assert!(
            !text.contains("dynamo_frontend_requests_total"),
            "the first service's series are still served; families on /metrics: {served:?}"
        );
        for name in [
            "dynamo_frontend_metrics_start_time_seconds",
            "dynamo_component_otlp_parity_probe_total",
        ] {
            assert!(
                text.contains(name),
                "{name} not on /metrics; families on /metrics: {served:?}"
            );
        }
        let exported = otlp_export_families(&drt_metrics);
        assert!(exported.contains("dynamo_frontend_metrics_start_time_seconds"));
        assert!(!exported.contains("dynamo_frontend_requests_total"));

        token.cancel();
        task.await.unwrap().unwrap();
        drt.shutdown();
    })
    .await;
}

/// The KServe gRPC frontend builds its own HTTP service for /metrics. Given a
/// runtime, that service's registry must be attached to the DRT tree too, so
/// OTLP exports the same frontend families; dropping the service detaches it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_kserve_frontend_metrics_reach_the_otlp_export_path() {
    use dynamo_llm::grpc::service::kserve::KserveService;
    use dynamo_runtime::metrics::MetricsHierarchy;

    temp_env::async_with_vars([(METRICS_PREFIX_ENV, None::<&str>)], async {
        let drt = process_local_drt().await;
        let drt_metrics = drt.get_metrics_registry().clone();

        let service = KserveService::builder()
            .runtime(Some(drt.clone()))
            .build()
            .unwrap();
        let own =
            assert_registry_is_exported(service.http_service().prometheus_registry(), &drt_metrics);
        assert!(
            own.contains("dynamo_frontend_metrics_start_time_seconds"),
            "{own:?}"
        );

        drop(service);
        let exported = otlp_export_families(&drt_metrics);
        assert!(
            !exported.contains("dynamo_frontend_metrics_start_time_seconds"),
            "a dropped KServe service's metrics are still exported"
        );

        drt.shutdown();
    })
    .await;
}

// Integration tests that require distributed runtime with etcd
#[cfg(feature = "integration")]
mod integration_tests {
    use super::*;
    use dynamo_discovery::{ModelWatcher, engines::make_echo_engine};
    use dynamo_llm::entrypoint::EngineConfig;
    use dynamo_model_card::local_model::LocalModelBuilder;
    use dynamo_runtime::DistributedRuntime;
    use dynamo_runtime::discovery::DiscoveryQuery;
    use dynamo_runtime::namespace::NamespaceFilter;
    use std::sync::Arc;

    #[tokio::test]
    #[ignore = "Requires etcd and distributed runtime"]
    async fn test_metrics_with_mdc_registration() {
        // Integration test for metrics collection with full MDC registration (like real model servers)
        let (listener, port) = bind_random_port().await;

        // Create distributed runtime (required for MDC registration)
        let runtime = dynamo_runtime::Runtime::from_settings().unwrap();
        let distributed_runtime = DistributedRuntime::from_settings(runtime.clone())
            .await
            .unwrap();

        // Create LocalModel with realistic configuration for testing
        let mut local_model = LocalModelBuilder::default()
            .model_name(Some("test-mdc-model".to_string()))
            .build()
            .await
            .unwrap();

        // Create EngineConfig with EchoEngine
        let engine_config = EngineConfig::InProcessText {
            engine: make_echo_engine(),
            model: Box::new(local_model.clone()),
        };

        let service = HttpService::builder()
            .port(port)
            .enable_chat_endpoints(true)
            .build()
            .unwrap();

        // Set up model watcher to discover models via discovery interface (like production)
        // This is crucial for the polling task to find model entries

        let model_watcher = ModelWatcher::new(
            distributed_runtime.clone(),
            service.state().manager_clone(),
            dynamo_model_card::router_config::RouterConfig::default(),
            0,    // migration_limit
            None, // migration_max_seq_len
            None,
            None,
            service.state().metrics_clone(),
        );
        // Start watching for model registrations via discovery interface
        let discovery = distributed_runtime.discovery();
        let discovery_stream = discovery
            .list_and_watch(
                DiscoveryQuery::AllModels,
                Some(distributed_runtime.primary_token()),
            )
            .await
            .unwrap();

        // Spawn watcher task to discover models
        let _watcher_task = tokio::spawn(async move {
            Arc::new(model_watcher)
                .watch(discovery_stream, NamespaceFilter::Global)
                .await;
        });

        let EngineConfig::InProcessText { engine, model, .. } = engine_config else {
            panic!("Expected InProcessText config");
        };

        let card = local_model.card().clone();
        let engine = Arc::new(dynamo_discovery::engines::StreamingEngineAdapter::new(
            engine,
        ));
        let manager = service.model_manager();
        manager
            .add_chat_completions_model(model.service_name(), card.mdcsum(), engine.clone())
            .unwrap();

        // Now do the proper MDC registration via LocalModel::attach()
        // Create a component and endpoint for proper registration
        let namespace = distributed_runtime.namespace("test-namespace").unwrap();
        let test_component = namespace.component("test-mdc-component").unwrap();
        let test_endpoint = test_component.endpoint("test-mdc-endpoint");

        // This will store the MDC in key-value store for discovery
        local_model
            .attach(
                &test_endpoint,
                dynamo_model_card::model_type::ModelType::Chat,
                dynamo_model_card::model_type::ModelInput::Text,
                None,
                Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated),
                Vec::new(),
            )
            .await
            .unwrap();

        // Manually save the model card and update metrics
        // This simulates what the ModelWatcher polling task would do in production
        let _ = manager.save_model_card("test-mdc-key", card.clone());

        dynamo_llm::http::service::metrics::update_metrics_from_mdc(
            &service.state().metrics_clone(),
            &card,
            0,
        );

        // Start the HTTP service
        let token = CancellationToken::new();
        let cancel_token = token.clone();
        let service_for_task = service.clone();
        let task = tokio::spawn(async move {
            service_for_task
                .run_with_listener(token.clone(), listener)
                .await
        });

        // Wait for service to be ready
        wait_for_metrics_ready(port).await;

        // Give a bit more time for background metrics collection
        tokio::time::sleep(Duration::from_secs(5)).await;

        let client = reqwest::Client::new();

        // Create a chat completion request
        let message = dynamo_protocols::types::ChatCompletionRequestMessage::User(
            dynamo_protocols::types::ChatCompletionRequestUserMessage {
                content: dynamo_protocols::types::ChatCompletionRequestUserMessageContent::Text(
                    "Hello, MDC model!".to_string(),
                ),
                name: None,
            },
        );

        let request = dynamo_protocols::types::CreateChatCompletionRequestArgs::default()
            .model(model.service_name())
            .messages(vec![message])
            .max_tokens(50u32)
            .stream(true)
            .build()
            .expect("Failed to build request");

        // Make the request to the HTTP service
        let response = client
            .post(format!("http://localhost:{}/v1/chat/completions", port))
            .json(&request)
            .send()
            .await
            .unwrap();

        assert!(
            response.status().is_success(),
            "Request failed: {:?}",
            response
        );

        // Consume the response stream to complete the request
        let _response_body = response.bytes().await.unwrap();

        // Wait for the fast polling interval (50ms) for MDC metrics
        tokio::time::sleep(Duration::from_millis(50)).await;

        // Fetch and verify metrics
        let metrics_response = client
            .get(format!("http://localhost:{}/metrics", port))
            .send()
            .await
            .unwrap();

        assert!(metrics_response.status().is_success());
        let metrics_body = metrics_response.text().await.unwrap();

        println!("=== METRICS WITH FULL MDC REGISTRATION ===");
        println!("{}", metrics_body);
        println!("=== END METRICS ===");

        // Assert basic metrics are present (using service_name from the model)
        let model_name = model.service_name();
        assert!(metrics_body.contains("dynamo_frontend_requests_started_total"));
        assert!(metrics_body.contains("dynamo_frontend_requests_total"));
        assert!(metrics_body.contains(&format!("model=\"{}\"", model_name)));
        assert!(metrics_body.contains("dynamo_frontend_active_requests"));
        assert!(metrics_body.contains("dynamo_frontend_request_duration_seconds"));
        assert!(metrics_body.contains("dynamo_frontend_output_sequence_tokens"));
        assert!(metrics_body.contains("dynamo_frontend_queued_requests"));

        // Assert MDC-based model configuration metrics are present
        // These MUST be present for the test to pass
        assert!(
            metrics_body.contains("dynamo_frontend_model_context_length"),
            "MDC metrics not found! Metrics body: {}",
            metrics_body
        );

        assert!(metrics_body.contains("dynamo_frontend_model_kv_cache_block_size"));
        assert!(metrics_body.contains("dynamo_frontend_model_migration_limit"));

        // Note: The following metrics are not present in this test because they require
        // actual inference engines (vllm/sglang/trtllm *.py) with real runtime configurations:
        // - dynamo_frontend_model_total_kv_blocks (requires actual KV cache from real engines)
        // - dynamo_frontend_model_max_num_seqs (requires actual batching config from real engines)
        // - dynamo_frontend_model_max_num_batched_tokens (requires actual batching config from real engines)

        // Verify specific request counter incremented
        assert!(metrics_body.contains("endpoint=\"chat_completions\""));
        assert!(metrics_body.contains("request_type=\"stream\""));
        assert!(metrics_body.contains("status=\"success\""));

        // etcd lease will ensure we everything is deleted from etcd

        // Now test the complete lifecycle: remove the model from etcd
        // We don't need to cleanup model manager because it's local to this test

        /*
        // Clean up
        // Remove the model using the cleaner ModelWatcher approach
        if let Some(etcd_client) = distributed_runtime.etcd_client() {
            // Use ModelWatcher to find and remove the model (following ModelWatcher::handle_delete pattern)
            let watcher = ModelWatcher::new(
                distributed_runtime.clone(),
                service.state().manager_clone(),
                dynamo_model_card::router_config::RouterConfig::default(),
                0, // migration_limit
                None,
                service.state().metrics_clone(),
            );

            // Get all model entries for our test model
            let model_entries = watcher.entries_for_model("test-mdc-model").await.unwrap();

            if !model_entries.is_empty() {
                // For each model entry, we need to find its etcd key and remove it
                // This follows the same pattern as ModelWatcher::handle_delete
                for model_entry in model_entries {
                    // Find the etcd key for this specific model entry
                    // etcd keys follow pattern: "models/{UUID}"
                    // Example: "models/11dff335-316d-4c9f-8229-88ad8e8dac5e"
                    let kvs = etcd_client.kv_get_prefix("models").await.unwrap();

                    // Find the key by matching ModelEntry JSON structure:
                    // {
                    //   "name": "test-mdc-model",
                    //   "endpoint": { "namespace": "...", "component": "...", "name": "..." },
                    //   "model_type": "Chat",
                    //   "runtime_config": { ... },
                    //   "model_input": "Text"
                    // }
                    let key = kvs
                        .iter()
                        .find(|kv| {
                            serde_json::from_slice::<ModelEntry>(kv.value())
                                .map(|entry| {
                                    entry.name == model_entry.name
                                        && entry.endpoint_id == model_entry.endpoint_id
                                })
                                .unwrap_or(false)
                        })
                        .map(|kv| kv.key_str().unwrap().to_string());

                    if let Some(key) = key {
                        // Remove from ModelManager first (this returns the ModelEntry)
                        if let Some(_removed_card) = manager.remove_model_card(&key) {
                            // Remove entire model (following ModelWatcher::handle_delete pattern)
                            manager.remove_model(&model_entry.name);

                            // Then delete from etcd
                            etcd_client.kv_delete(key.as_str(), None).await.unwrap();
                        }
                    }
                }
            }
        }
        */

        cancel_token.cancel();
        task.await.unwrap().unwrap();
    }
}
