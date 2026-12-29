// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Duration;

use anyhow::Error;
use base64::Engine as _;
use dynamo_frontend_protocols::Annotated;
use dynamo_frontend_protocols::openai::transcriptions::{
    NvAudioTranscriptionResponse, NvCreateAudioTranscriptionRequest,
};
use dynamo_llm::http::service::service_v2::HttpService;
use dynamo_metrics::request::{
    Endpoint, ErrorType as MetricErrorType, Metrics, RequestType, Status,
};
use dynamo_model_card::endpoint_type::EndpointType;
use dynamo_runtime::CancellationToken;
use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};
use dynamo_runtime::pipeline::{
    AsyncEngine, AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn, async_trait,
};
use reqwest::StatusCode;

#[path = "common/request_metrics.rs"]
mod request_metrics;

const MODEL: &str = "test-whisper";
const ALIAS: &str = "test-whisper-alias";

#[derive(Default)]
struct TestTranscriptionEngine {
    fail: bool,
    stop: bool,
}

#[derive(Default)]
struct LongRunningTranscriptionEngine {
    send_item: bool,
    waiting: Arc<tokio::sync::Notify>,
    cancelled: Arc<tokio::sync::Notify>,
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateAudioTranscriptionRequest>,
        ManyOut<Annotated<NvAudioTranscriptionResponse>>,
        Error,
    > for TestTranscriptionEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateAudioTranscriptionRequest>,
    ) -> Result<ManyOut<Annotated<NvAudioTranscriptionResponse>>, Error> {
        let (request, context) = request.transfer(());
        if self.stop {
            context.context().stop();
        }
        let response = if self.fail {
            let error = DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                .message("unsupported transcription language")
                .build();
            Annotated {
                data: None,
                id: None,
                event: Some("error".to_string()),
                comment: None,
                error: Some(error),
            }
        } else {
            let audio = base64::engine::general_purpose::STANDARD
                .decode(&request.audio_b64)
                .expect("frontend should produce valid base64");
            Annotated::from_data(NvAudioTranscriptionResponse {
                text: format!("{}:{}", request.filename, audio.len()),
                usage: None,
                language: request.language,
                duration: None,
                segments: None,
                words: None,
            })
        };
        let stream = futures::stream::iter([response]);

        Ok(ResponseStream::new(Box::pin(stream), context.context()))
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateAudioTranscriptionRequest>,
        ManyOut<Annotated<NvAudioTranscriptionResponse>>,
        Error,
    > for LongRunningTranscriptionEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateAudioTranscriptionRequest>,
    ) -> Result<ManyOut<Annotated<NvAudioTranscriptionResponse>>, Error> {
        let (_request, context) = request.transfer(());
        let context = context.context();
        let send_item = self.send_item;
        let waiting = self.waiting.clone();
        let cancelled = self.cancelled.clone();
        let stream_context = context.clone();
        let stream = async_stream::stream! {
            if send_item {
                yield Annotated::from_data(NvAudioTranscriptionResponse {
                    text: "completed".to_string(),
                    ..NvAudioTranscriptionResponse::empty()
                });
            }
            waiting.notify_one();
            stream_context.stopped().await;
            cancelled.notify_one();
        };

        Ok(ResponseStream::new(Box::pin(stream), context))
    }
}

struct TestService {
    base_url: String,
    client: reqwest::Client,
    metrics: Arc<Metrics>,
    cancel: CancellationToken,
    join: tokio::task::JoinHandle<anyhow::Result<()>>,
}

impl TestService {
    async fn start() -> Self {
        Self::start_with_engine(Arc::new(TestTranscriptionEngine::default())).await
    }

    async fn start_with_engine<E>(engine: Arc<E>) -> Self
    where
        E: AsyncEngine<
                SingleIn<NvCreateAudioTranscriptionRequest>,
                ManyOut<Annotated<NvAudioTranscriptionResponse>>,
                Error,
            > + 'static,
    {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("failed to bind test listener");
        let port = listener
            .local_addr()
            .expect("test listener has no local address")
            .port();
        let service = HttpService::builder()
            .host("127.0.0.1")
            .port(port)
            .build()
            .expect("failed to build HTTP service");
        service
            .enable_model_endpoint(EndpointType::Transcriptions, true)
            .expect("failed to enable transcription endpoint");
        service
            .model_manager()
            .add_transcriptions_model(MODEL, "0", engine)
            .expect("failed to register transcription model");
        assert!(
            service.model_manager().register_alias(ALIAS, MODEL),
            "failed to register transcription model alias"
        );
        let metrics = service.state_clone().metrics_clone();

        let cancel = CancellationToken::new();
        let join = service.spawn_with_listener(cancel.clone(), listener).await;
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(10))
            .build()
            .expect("failed to build HTTP client");
        let base_url = format!("http://127.0.0.1:{port}");

        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if client
                    .get(format!("{base_url}/health"))
                    .send()
                    .await
                    .is_ok_and(|response| response.status().is_success())
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("HTTP service did not become healthy");

        Self {
            base_url,
            client,
            metrics,
            cancel,
            join,
        }
    }

    async fn shutdown(self) {
        self.cancel.cancel();
        tokio::time::timeout(Duration::from_secs(2), self.join)
            .await
            .expect("HTTP service did not stop")
            .expect("HTTP service task panicked")
            .expect("HTTP service returned an error");
    }

    async fn transcribe(&self) -> reqwest::Response {
        self.transcribe_with_form(reqwest::multipart::Form::new())
            .await
    }

    async fn transcribe_with_form(&self, form: reqwest::multipart::Form) -> reqwest::Response {
        let form = form
            .part(
                "file",
                reqwest::multipart::Part::bytes(b"audio".to_vec())
                    .file_name("sample.wav")
                    .mime_str("audio/wav")
                    .unwrap(),
            )
            .text("language", "en")
            .text("response_format", "json");

        self.client
            .post(format!("{}/v1/audio/transcriptions", self.base_url))
            .multipart(form)
            .send()
            .await
            .expect("transcription request failed")
    }
}

#[tokio::test]
async fn multipart_request_uses_default_model_and_returns_json() {
    let service = TestService::start().await;

    let response = service.transcribe().await;

    assert_eq!(response.status(), StatusCode::OK);
    let response: NvAudioTranscriptionResponse = response.json().await.unwrap();
    assert_eq!(response.text, "sample.wav:5");
    assert_eq!(response.language.as_deref(), Some("en"));
    service.shutdown().await;
}

#[rstest::rstest]
#[case::live(false)]
#[case::graceful_stop(true)]
#[tokio::test]
async fn alias_request_routes_and_meters_under_primary_model(#[case] stop: bool) {
    let service =
        TestService::start_with_engine(Arc::new(TestTranscriptionEngine { fail: false, stop }))
            .await;

    let response = service
        .transcribe_with_form(reqwest::multipart::Form::new().text("model", ALIAS))
        .await;

    assert_eq!(response.status(), StatusCode::OK);
    let response: NvAudioTranscriptionResponse = response.json().await.unwrap();
    assert_eq!(response.text, "sample.wav:5");
    let counter = |model: &str| {
        service.metrics.get_request_counter(
            model,
            &Endpoint::Transcriptions,
            &RequestType::Unary,
            &Status::Success,
            &MetricErrorType::None,
        )
    };
    assert_eq!(counter(MODEL), 1);
    assert_eq!(counter(ALIAS), 0);
    service.shutdown().await;
}

#[rstest::rstest]
#[tokio::test]
async fn annotated_invalid_argument_returns_bad_request(#[values(false, true)] stop: bool) {
    let service =
        TestService::start_with_engine(Arc::new(TestTranscriptionEngine { fail: true, stop }))
            .await;

    let response = service.transcribe().await;

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        service.metrics.get_request_counter(
            MODEL,
            &Endpoint::Transcriptions,
            &RequestType::Unary,
            &Status::Error,
            &MetricErrorType::Validation,
        ),
        1,
    );
    service.shutdown().await;
}

#[tokio::test]
async fn stream_field_is_parsed_strictly() {
    let service = TestService::start().await;

    for value in ["true", "invalid"] {
        let response = service
            .transcribe_with_form(reqwest::multipart::Form::new().text("stream", value))
            .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "stream={value}");
    }

    let response = service
        .transcribe_with_form(reqwest::multipart::Form::new().text("stream", "false"))
        .await;
    assert_eq!(response.status(), StatusCode::OK);

    service.shutdown().await;
}

#[tokio::test]
async fn upload_too_large_for_the_request_plane_returns_payload_too_large() {
    let service = TestService::start().await;

    // Exceed the transcription cap by only 4 KiB so the upload finishes before
    // the server's early 413 closes the connection and resets the response body.
    let form = reqwest::multipart::Form::new().part(
        "file",
        reqwest::multipart::Part::bytes(vec![1u8; 23 * 1024 * 1024 + 4096])
            .file_name("large.wav")
            .mime_str("audio/wav")
            .unwrap(),
    );
    let response = service
        .client
        .post(format!("{}/v1/audio/transcriptions", service.base_url))
        .multipart(form)
        .send()
        .await
        .expect("transcription request failed");
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    response
        .content_length()
        .expect("the fixed-size 413 JSON body must retain its length");
    let bytes = response
        .bytes()
        .await
        .expect("incomplete 413 response body");
    let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!(
        body["message"]
            .as_str()
            .is_some_and(|message| message.contains("transcription limit")),
        "unexpected 413 body: {body}"
    );

    service.shutdown().await;
}

#[rstest::rstest]
#[case::empty(false)]
#[case::after_item(true)]
#[tokio::test]
#[serial_test::serial(failure_metrics)]
async fn client_disconnect_cancels_transcription(#[case] send_item: bool) {
    let before = request_metrics::internal_failures();
    let engine = Arc::new(LongRunningTranscriptionEngine {
        send_item,
        ..Default::default()
    });
    let service = TestService::start_with_engine(engine.clone()).await;

    // Dropping the request here closes the connection while the worker is still streaming.
    tokio::time::timeout(Duration::from_secs(2), async {
        tokio::select! {
            response = service.transcribe() => panic!("request finished before disconnect: {response:?}"),
            _ = engine.waiting.notified() => {}
        }
        engine.cancelled.notified().await;
    })
    .await
    .expect("client disconnect did not cancel transcription inference");

    request_metrics::assert_cancelled(
        &service.metrics,
        MODEL,
        Endpoint::Transcriptions,
        RequestType::Unary,
    )
    .await;
    assert_eq!(request_metrics::internal_failures(), before);
    service.shutdown().await;
}
