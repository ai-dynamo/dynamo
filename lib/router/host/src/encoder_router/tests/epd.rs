// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use dynamo_frontend_protocols::worker::preprocessor::{
    ENCODER_RESULT_RELEASE_SUPPORTED, MultimodalData, RELEASE_ENCODER_RESULT,
};
use dynamo_runtime::{
    DistributedRuntime, Runtime,
    discovery::EventTransportKind,
    distributed::{DiscoveryBackend, DistributedConfig, RequestPlaneMode},
    engine::{AsyncEngine, AsyncEngineContextProvider},
    pipeline::{Error, ResponseStream, network::Ingress},
    storage::kv,
};
use futures::{FutureExt, stream};
use std::sync::atomic::AtomicUsize;
use std::{
    collections::{HashMap, HashSet},
    sync::Mutex,
    time::Duration,
};

#[derive(Default)]
struct CaptureEngine {
    request: Mutex<Option<PreprocessedRequest>>,
    behavior: DownstreamBehavior,
    inline_encoder_fallback: AtomicBool,
}

#[async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
    for CaptureEngine
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> std::result::Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        self.inline_encoder_fallback.store(
            request
                .get_optional::<InlineEncoderFallback>(INLINE_ENCODER_FALLBACK)
                .map_err(anyhow::Error::msg)?
                .is_some(),
            Ordering::SeqCst,
        );
        self.request
            .lock()
            .unwrap()
            .replace(request.content().clone());
        let response: futures::stream::BoxStream<'static, Annotated<LLMEngineOutput>> =
            match self.behavior {
                DownstreamBehavior::Empty => Box::pin(stream::empty()),
                DownstreamBehavior::SetupError => {
                    anyhow::bail!("downstream dispatch rejected")
                }
                DownstreamBehavior::TypedError => Box::pin(stream::iter([Annotated::from_error(
                    "downstream stream rejected",
                )])),
                DownstreamBehavior::Terminal => {
                    Box::pin(stream::iter([
                        Annotated::from_data(LLMEngineOutput::stop()),
                    ]))
                }
                DownstreamBehavior::ErrorTerminal | DownstreamBehavior::CancelledTerminal => {
                    Box::pin(stream::iter([Annotated::from_data(LLMEngineOutput {
                        finish_reason: Some(
                            if matches!(self.behavior, DownstreamBehavior::ErrorTerminal) {
                                FinishReason::Error("rejected before consuming handoff".into())
                            } else {
                                FinishReason::Cancelled
                            },
                        ),
                        ..Default::default()
                    })]))
                }
                DownstreamBehavior::Token => Box::pin(stream::iter([
                    Annotated::from_data(LLMEngineOutput {
                        token_ids: vec![42],
                        ..Default::default()
                    }),
                    Annotated::from_data(LLMEngineOutput::stop()),
                ])),
                DownstreamBehavior::Pending => Box::pin(stream::pending()),
            };
        Ok(ResponseStream::new(response, request.context()))
    }
}

fn multimodal_request() -> PreprocessedRequest {
    media_request("image_url")
}

struct EncodeWorker(
    u64,
    tokio::sync::mpsc::UnboundedSender<(u64, PreprocessedRequest)>,
    Arc<tokio::sync::Semaphore>,
    Arc<AtomicUsize>,
);

#[async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
    for EncodeWorker
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        if request
            .extra_args
            .as_ref()
            .and_then(|args| args.get(RELEASE_ENCODER_RESULT))
            == Some(&json!(true))
        {
            self.1.send((self.0, request.content().clone())).unwrap();
            let attempt = self.3.fetch_add(1, Ordering::SeqCst);
            if request
                .encoder_result
                .as_ref()
                .and_then(|value| value.get("fail_release_attempt"))
                == Some(&json!(attempt))
            {
                return Err(DynamoError::builder()
                    .class(ErrorClass::Unavailable)
                    .message("producer temporarily unavailable")
                    .build()
                    .into());
            }
            if request
                .encoder_result
                .as_ref()
                .and_then(|value| value.get("block_release"))
                == Some(&json!(true))
            {
                self.2.acquire().await.unwrap().forget();
            }
            let reason = match request
                .encoder_result
                .as_ref()
                .and_then(|value| value.get("release_terminal"))
                .and_then(serde_json::Value::as_str)
            {
                Some("error") => FinishReason::Error("release rejected".into()),
                Some("cancelled") => FinishReason::Cancelled,
                _ => FinishReason::Stop,
            };
            return Ok(ResponseStream::new(
                Box::pin(stream::iter([Annotated::from_data(LLMEngineOutput {
                    finish_reason: Some(reason),
                    ..Default::default()
                })])),
                request.context(),
            ));
        }
        if request
            .extra_args
            .as_ref()
            .and_then(|v| v.get("hold_encode"))
            == Some(&json!(true))
        {
            self.1.send((self.0, request.content().clone())).unwrap();
            self.2.acquire().await.unwrap().forget();
        }
        if request.sampling_options.n == Some(2) {
            return Ok(ResponseStream::new(
                Box::pin(stream::iter([Annotated {
                    error: Some(
                        DynamoError::builder()
                            .class(ErrorClass::InvalidRequest)
                            .message("encoder rejected request")
                            .build(),
                    ),
                    data: None,
                    id: None,
                    event: Some("error".into()),
                    comment: None,
                }])),
                request.context(),
            ));
        }
        let mut output = LLMEngineOutput::encode_terminal(
            json!({"worker_id": self.0, "request_id": request.id(), "routing": request.routing,
                "block_release": request.extra_args.as_ref().and_then(|extra| extra.get("block_release"))})
                .as_object()
                .unwrap()
                .clone(),
        );
        output.extra_args = Some(Box::new(json!({ENCODER_RESULT_RELEASE_SUPPORTED: true})));
        let mut frames = vec![Annotated::from_data(output)];
        if request
            .extra_args
            .as_ref()
            .and_then(|extra| extra.get("truncate_after_terminal"))
            == Some(&json!(true))
        {
            frames.push(Annotated::from_err(
                DynamoError::builder()
                    .error_type(dynamo_runtime::error::ErrorType::Disconnected)
                    .message("stream ended before complete_final")
                    .build(),
            ));
        }
        Ok(ResponseStream::new(
            Box::pin(stream::iter(frames)),
            request.context(),
        ))
    }
}

#[tokio::test]
async fn query_annotation_only_bypasses_encoder_for_kv_lookup() {
    for (mode, state) in [
        (RouterMode::KV, EncoderLifecycleState::Unavailable),
        (RouterMode::RoundRobin, EncoderLifecycleState::Pending),
        (RouterMode::Random, EncoderLifecycleState::Unavailable),
        (RouterMode::RoundRobin, EncoderLifecycleState::Active),
    ] {
        let mut router = EncoderRouter::disabled();
        Arc::get_mut(&mut router).unwrap().router_mode = mode;
        router.set_needs_encoder(true);
        router.lifecycle.store(state as u8, Ordering::Release);
        let mut request = media_request("image_url");
        request.annotations.push("query_instance_id:".into());
        let downstream = Arc::new(CaptureEngine::default());
        let result = router
            .generate(SingleIn::new(request), downstream.clone())
            .await;
        if !mode.is_kv_routing() {
            assert!(result.is_err(), "executing routes must require an encoder");
            assert!(downstream.request.lock().unwrap().is_none());
            continue;
        }
        drop(result.unwrap());
        let seen = downstream.request.lock().unwrap();
        assert!(seen.as_ref().unwrap().encoder_result.is_none());
        assert!(
            seen.as_ref()
                .unwrap()
                .multi_modal_data
                .as_ref()
                .unwrap()
                .contains_key("image_url")
        );
    }
}

#[tokio::test]
async fn unavailable_required_encoder_rejects_media_but_passes_text() {
    for state in [
        EncoderLifecycleState::Pending,
        EncoderLifecycleState::Active,
        EncoderLifecycleState::Unavailable,
    ] {
        let router = EncoderRouter::disabled();
        router.set_needs_encoder(true);
        router.lifecycle.store(state as u8, Ordering::Release);
        let downstream = Arc::new(CaptureEngine::default());
        let error = router
            .generate(SingleIn::new(multimodal_request()), downstream.clone())
            .await
            .unwrap_err();
        assert!(dynamo_runtime::error::match_error_chain(
            error.as_ref(),
            &[dynamo_runtime::error::ErrorType::WorkerUnavailable],
            &[]
        ));
        assert!(crate::migration::is_migratable(error.as_ref()));
        assert!(downstream.request.lock().unwrap().is_none());
        let mut text = multimodal_request();
        text.multi_modal_data = None;
        drop(
            router
                .generate(SingleIn::new(text), downstream.clone())
                .await
                .unwrap(),
        );
        assert!(downstream.request.lock().unwrap().is_some());
    }
}

#[tokio::test]
async fn downstream_completion_or_abandonment_releases_only_unconsumed_handoffs() {
    if isolated(concat!(
        module_path!(),
        "::downstream_completion_or_abandonment_releases_only_unconsumed_handoffs"
    ))
    .await
    {
        return;
    }
    let mut fixture = Fixture::new().await;
    fixture.admit_all().await;
    let router = fixture.router.clone();
    let release_gate = fixture.release_gate.clone();
    let released = &mut fixture.released;
    for behavior in [
        DownstreamBehavior::SetupError,
        DownstreamBehavior::TypedError,
        DownstreamBehavior::Terminal,
        DownstreamBehavior::ErrorTerminal,
        DownstreamBehavior::CancelledTerminal,
        DownstreamBehavior::Token,
        DownstreamBehavior::Empty,
        DownstreamBehavior::Pending,
    ] {
        let downstream = Arc::new(CaptureEngine {
            behavior,
            ..Default::default()
        });
        let mut original = multimodal_request();
        original.sampling_options.n = Some(3);
        original.extra_args = Some(
            json!({"sampling_constraints": "generation-only", "block_release":
                !matches!(behavior, DownstreamBehavior::SetupError | DownstreamBehavior::TypedError | DownstreamBehavior::ErrorTerminal | DownstreamBehavior::CancelledTerminal)
            }),
        );
        let request = SingleIn::new(original);
        let request_id = request.id().to_string();
        let request_context = request.context();
        let result = router.generate(request, downstream.clone()).await;
        if matches!(behavior, DownstreamBehavior::SetupError) {
            assert!(result.is_err());
        } else {
            let mut response = result.unwrap();
            if matches!(
                behavior,
                DownstreamBehavior::TypedError
                    | DownstreamBehavior::ErrorTerminal
                    | DownstreamBehavior::CancelledTerminal
            ) {
                while tokio::time::timeout(Duration::from_secs(5), response.next())
                    .await
                    .unwrap()
                    .is_some()
                {}
            } else if !matches!(behavior, DownstreamBehavior::Pending) {
                while response
                    .next()
                    .now_or_never()
                    .expect("producer cleanup must not block downstream output")
                    .is_some()
                {}
            } else {
                let producer = downstream
                    .request
                    .lock()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .encoder_result
                    .as_ref()
                    .unwrap()["worker_id"]
                    .as_u64()
                    .unwrap();
                let binding = router.binding.load_full().unwrap();
                binding.router.client.set_overloaded_instances(&[producer]);
                let refusal = binding
                    .router
                    .direct(SingleIn::new(multimodal_request()), producer)
                    .await
                    .expect_err("ordinary inference must obey overload admission");
                assert_eq!(
                    refusal.downcast_ref::<DynamoError>().unwrap().error_type(),
                    dynamo_runtime::error::ErrorType::WorkerOverloaded
                );
            }
            if matches!(behavior, DownstreamBehavior::Pending) {
                request_context.stop_generating();
            }
            drop(response);
        }
        if matches!(
            behavior,
            DownstreamBehavior::Token | DownstreamBehavior::Terminal
        ) {
            assert!(
                tokio::time::timeout(Duration::from_millis(500), async {
                    loop {
                        let (_, release) = released.recv().await.unwrap();
                        if release
                            .encoder_result
                            .as_ref()
                            .is_some_and(|payload| payload["request_id"] == request_id)
                        {
                            break;
                        }
                    }
                })
                .await
                .is_err(),
                "a consumed handoff must not send producer release"
            );
            continue;
        }
        let expected = downstream
            .request
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .encoder_result
            .clone()
            .unwrap();
        let (producer, cleanup) = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let cleanup = released.recv().await.unwrap();
                if cleanup
                    .1
                    .encoder_result
                    .as_ref()
                    .is_some_and(|payload| payload["request_id"] == request_id)
                {
                    break cleanup;
                }
            }
        })
        .await
        .expect("every completed or abandoned handoff must release its producer");
        if expected["block_release"] == true {
            release_gate.add_permits(1);
        }
        assert_eq!(producer, expected["worker_id"].as_u64().unwrap());
        assert_eq!(cleanup.encoder_result, Some(expected));
        assert!(cleanup.token_ids.is_empty());
        assert!(cleanup.multi_modal_data.is_none());
        assert!(cleanup.prefill_result.is_none());
        assert!(cleanup.routing.is_none());
        assert!(cleanup.sampling_options.n.is_none());
        assert_eq!(
            cleanup.extra_args,
            Some(json!({RELEASE_ENCODER_RESULT: true}))
        );
    }

    drop(router);
    fixture.shutdown().await;
}

#[tokio::test]
async fn downstream_error_does_not_wait_for_producer_disposal() {
    if isolated(concat!(
        module_path!(),
        "::downstream_error_does_not_wait_for_producer_disposal"
    ))
    .await
    {
        return;
    }
    let mut fixture = Fixture::new().await;
    let downstream = Arc::new(CaptureEngine {
        behavior: DownstreamBehavior::TypedError,
        ..Default::default()
    });
    let mut request = multimodal_request();
    request.extra_args = Some(json!({"block_release": true}));
    let request = SingleIn::new(request);
    let request_id = request.id().to_string();
    let mut response = fixture.router.generate(request, downstream).await.unwrap();
    let error = tokio::time::timeout(Duration::from_secs(1), response.next())
        .await
        .expect("producer cleanup must not delay the original error")
        .unwrap();
    assert!(error.err().is_some());
    let (producer, _) = fixture.release_for(&request_id).await;
    assert_eq!(producer, fixture.ids[0]);
    fixture.release_gate.add_permits(1);
    fixture.shutdown().await;
}

#[tokio::test]
async fn release_support_is_negotiated_per_handoff() {
    if isolated(concat!(
        module_path!(),
        "::release_support_is_negotiated_per_handoff"
    ))
    .await
    {
        return;
    }
    let mut fixture = Fixture::new().await;
    let binding = fixture.router.binding.load_full().unwrap();
    let (route, response) = binding
        .router
        .select_and_dispatch_with_pinned_route(SingleIn::new(multimodal_request()))
        .await
        .unwrap();
    let _: Vec<_> = response.collect().await;
    fixture.retire_producer(1).await;
    let mut cleanup = EncoderResultCleanup {
        route,
        request: None,
    };
    let opaque = json!({"arbitrary": [1, {"engine-owned": "value"}]});
    let mut terminal = LLMEngineOutput::encode_terminal(opaque.as_object().unwrap().clone());
    cleanup.observe("model", &terminal).unwrap();
    assert!(
        cleanup.request.is_none(),
        "ordinary backends must not receive release requests"
    );
    terminal.extra_args = Some(Box::new(json!({ENCODER_RESULT_RELEASE_SUPPORTED: false})));
    cleanup.observe("model", &terminal).unwrap();
    assert!(cleanup.request.is_none());
    terminal.extra_args = Some(Box::new(json!({ENCODER_RESULT_RELEASE_SUPPORTED: true})));
    cleanup.observe("model", &terminal).unwrap();
    assert_eq!(cleanup.request.take().unwrap().encoder_result, Some(opaque));
    for reason in ["stop", "error", "cancelled"] {
        let mut terminal = LLMEngineOutput::encode_terminal(
            json!({"release_terminal": reason})
                .as_object()
                .unwrap()
                .clone(),
        );
        terminal.extra_args = Some(Box::new(json!({ENCODER_RESULT_RELEASE_SUPPORTED: true})));
        cleanup.observe("model", &terminal).unwrap();
        let request = cleanup.request.take().unwrap();
        let ack = EncoderResultCleanup::release_once(&cleanup.route, &request).await;
        assert_eq!(ack.is_ok(), reason == "stop", "{reason}: {ack:?}");
    }

    let producer = cleanup.route.worker_id();
    let attempt = fixture.release_attempts.load(Ordering::SeqCst);
    let mut terminal = LLMEngineOutput::encode_terminal(
        json!({"fail_release_attempt": attempt})
            .as_object()
            .unwrap()
            .clone(),
    );
    terminal.extra_args = Some(Box::new(json!({ENCODER_RESULT_RELEASE_SUPPORTED: true})));
    cleanup.observe("model", &terminal).unwrap();
    cleanup.release();
    assert!(cleanup.request.is_none());
    for _ in 0..attempt + 2 {
        let released = tokio::time::timeout(Duration::from_secs(5), fixture.released.recv())
            .await
            .expect("every release attempt must reach its producer")
            .unwrap();
        assert_eq!(released.0, producer);
    }
    assert_eq!(fixture.release_attempts.load(Ordering::SeqCst), attempt + 2);
    fixture.shutdown().await;
}

#[tokio::test]
async fn encode_failure_releases_output_without_delaying_fallback() {
    if isolated(concat!(
        module_path!(),
        "::encode_failure_releases_output_without_delaying_fallback"
    ))
    .await
    {
        return;
    }
    for needs_encoder in [true, false] {
        let mut fixture = Fixture::new().await;
        fixture.router.set_needs_encoder(needs_encoder);
        let downstream = Arc::new(CaptureEngine::default());
        let mut request = multimodal_request();
        request.extra_args = Some(json!({"block_release": true, "truncate_after_terminal": true}));
        let request = SingleIn::new(request);
        let request_id = request.id().to_string();
        let result = tokio::time::timeout(
            Duration::from_secs(1),
            fixture.router.generate(request, downstream.clone()),
        )
        .await
        .expect("failed Encode cleanup must not delay error or inline fallback");
        if needs_encoder {
            let error = result.unwrap_err();
            assert!(dynamo_runtime::error::match_error_chain(
                error.as_ref(),
                &[dynamo_runtime::error::ErrorType::Disconnected],
                &[]
            ));
            assert!(downstream.request.lock().unwrap().is_none());
        } else {
            drop(result.unwrap());
            let captured = downstream.request.lock().unwrap().take().unwrap();
            assert!(captured.encoder_result.is_none());
            assert!(captured.multi_modal_data.is_some());
            assert!(downstream.inline_encoder_fallback.load(Ordering::SeqCst));
        }
        let (producer, _) = fixture.release_for(&request_id).await;
        assert_eq!(producer, fixture.ids[0]);
        fixture.release_gate.add_permits(1);
        fixture.shutdown().await;
    }
}

#[tokio::test]
async fn encoder_failure_preserves_errors_and_optional_inline_fallback() {
    if isolated(concat!(
        module_path!(),
        "::encoder_failure_preserves_errors_and_optional_inline_fallback"
    ))
    .await
    {
        return;
    }
    let fixture = Fixture::new().await;
    let downstream = Arc::new(CaptureEngine::default());
    for needs_encoder in [true, false] {
        fixture.router.set_needs_encoder(needs_encoder);
        let mut request = multimodal_request();
        request.sampling_options.n = Some(2);
        let result = fixture
            .router
            .generate(SingleIn::new(request), downstream.clone())
            .await;
        if needs_encoder {
            let error = result.unwrap_err();
            assert_eq!(
                error.downcast_ref::<DynamoError>().unwrap().class(),
                ErrorClass::InvalidRequest
            );
            assert!(downstream.request.lock().unwrap().is_none());
        } else {
            drop(result.unwrap());
            assert!(
                downstream
                    .request
                    .lock()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .encoder_result
                    .is_none()
            );
            assert!(downstream.inline_encoder_fallback.load(Ordering::SeqCst));
        }
    }
    fixture.shutdown().await;
}

#[tokio::test]
async fn runtime_lora_media_is_rejected_before_encode_but_text_remains_passthrough() {
    let router = EncoderRouter::disabled();
    router
        .lifecycle
        .store(EncoderLifecycleState::Active as u8, Ordering::Release);
    let downstream = Arc::new(CaptureEngine::default());
    let mut request = multimodal_request();
    request.routing_mut().runtime_lora.lora_resolution_version =
        Some(dynamo_lora::runtime::RUNTIME_LORA_PROTOCOL_VERSION);
    let error = router
        .generate(SingleIn::new(request.clone()), downstream.clone())
        .await
        .unwrap_err();
    assert!(dynamo_runtime::error::match_error_chain(
        error.as_ref(),
        &[dynamo_runtime::error::ErrorType::InvalidArgument],
        &[]
    ));
    assert!(
        error
            .to_string()
            .contains("runtime_lora_encoder_unsupported")
    );
    assert!(downstream.request.lock().unwrap().is_none());

    request.multi_modal_data = None;
    drop(
        router
            .generate(SingleIn::new(request.clone()), downstream.clone())
            .await
            .unwrap(),
    );
    let text = downstream.request.lock().unwrap().take().unwrap();
    assert_eq!(
        serde_json::to_value(text).unwrap(),
        serde_json::to_value(request).unwrap()
    );
}

#[derive(Default, Clone, Copy)]
enum DownstreamBehavior {
    #[default]
    Empty,
    SetupError,
    TypedError,
    Terminal,
    ErrorTerminal,
    CancelledTerminal,
    Token,
    Pending,
}

fn media_request(kind: &str) -> PreprocessedRequest {
    PreprocessedRequest::builder()
        .model("model".to_string())
        .token_ids(vec![1, 2, 3])
        .multi_modal_data(Some(HashMap::from([(
            kind.to_string(),
            vec![MultimodalData::RawUrl(
                "data:image/png;base64,cGF5bG9hZA==".to_string(),
            )],
        )])))
        .stop_conditions(StopConditions::default())
        .sampling_options(SamplingOptions::default())
        .output_options(OutputOptions::default())
        .build()
        .unwrap()
}

async fn isolated(test: &str) -> bool {
    let test_name = test.split_once("::").unwrap().1;
    if std::env::var("DYNAMO_ROUTING_HOP_TEST").as_deref() == Ok(test_name) {
        return false;
    }
    let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
    child
        .args(["--exact", test_name, "--nocapture"])
        .env("DYNAMO_ROUTING_HOP_TEST", test_name)
        .env_remove("DYN_ROUTER_WORKER_SELECTION_POLICY")
        .env("DYN_TCP_RPC_HOST", "127.0.0.1")
        .env("DYN_TCP_RPC_PORT", "0")
        .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
        .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
        .kill_on_drop(true);
    let output = tokio::time::timeout(Duration::from_secs(30), child.output())
        .await
        .expect("encoder subprocess must finish within its deadline")
        .unwrap();
    assert!(
        output.status.success()
            && String::from_utf8_lossy(&output.stdout).contains("test result: ok. 1 passed;"),
        "encoder subprocess must execute exactly one test\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    true
}

struct Fixture {
    router: Arc<EncoderRouter>,
    endpoint: dynamo_runtime::component::Endpoint,
    ids: Vec<u64>,
    admissions: watch::Sender<Vec<u64>>,
    released: tokio::sync::mpsc::UnboundedReceiver<(u64, PreprocessedRequest)>,
    release_gate: Arc<tokio::sync::Semaphore>,
    release_attempts: Arc<AtomicUsize>,
    card: Arc<ModelDeploymentCard>,
    runtime: Runtime,
    workers: Vec<dynamo_runtime::component::StartedEndpoint>,
    _runtimes: Vec<DistributedRuntime>,
    _store: tempfile::TempDir,
}

impl Fixture {
    async fn new() -> Self {
        let card = ModelDeploymentCard::with_name_only("model");
        let runtime = Runtime::from_current().unwrap();
        let store = tempfile::tempdir().unwrap();
        let config = || DistributedConfig {
            discovery_backend: DiscoveryBackend::KvStore(kv::Selector::File(store.path().into())),
            nats_config: None,
            request_plane: RequestPlaneMode::Tcp,
            response_plane: None,
            event_transport_kind: EventTransportKind::Zmq,
        };
        let namespace = format!("encoder-admission-{}", uuid::Uuid::new_v4());
        let mut workers = Vec::new();
        let mut runtimes = Vec::new();
        let (releases, released) = tokio::sync::mpsc::unbounded_channel();
        let release_gate = Arc::new(tokio::sync::Semaphore::new(0));
        let release_attempts = Arc::new(AtomicUsize::new(0));
        for _ in 0..2 {
            let drt = DistributedRuntime::new(runtime.clone(), config())
                .await
                .unwrap();
            let endpoint = drt
                .namespace(namespace.clone())
                .unwrap()
                .component("workers")
                .unwrap()
                .endpoint("encode");
            let worker = endpoint
                .endpoint_builder()
                .handler(
                    Ingress::for_engine(Arc::new(EncodeWorker(
                        drt.connection_id(),
                        releases.clone(),
                        release_gate.clone(),
                        release_attempts.clone(),
                    )))
                    .unwrap(),
                )
                .start_with_registration()
                .await
                .unwrap();
            workers.push(worker);
            runtimes.push(drt);
        }
        let drt = DistributedRuntime::new(runtime.clone(), config())
            .await
            .unwrap();
        let endpoint = drt
            .namespace(namespace.clone())
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("encode");
        let raw_client = endpoint.client().await.unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            let mut instances = raw_client.instance_source.as_ref().clone();
            while instances.borrow_and_update().len() != 2 {
                instances.changed().await.unwrap();
            }
        })
        .await
        .expect("all workers must be visible in raw discovery");
        runtimes.push(drt);
        let ids: Vec<_> = workers
            .iter()
            .map(|worker| worker.instance().id())
            .collect();
        let (admissions, admitted_ids) = watch::channel(vec![ids[0]]);
        let router = EncoderRouter::new("model".into(), namespace);
        let fixture = Self {
            router,
            endpoint,
            ids,
            admissions,
            released,
            release_gate,
            release_attempts,
            card: Arc::new(card),
            runtime,
            workers,
            _runtimes: runtimes,
            _store: store,
        };
        fixture
            .router
            .set_target(Some(fixture.target(1, admitted_ids)));
        fixture.wait_ready(1).await;
        fixture
    }

    fn target(&self, generation: u64, admitted_ids: watch::Receiver<Vec<u64>>) -> WorkerSetTarget {
        WorkerSetTarget::Committed(CommittedWorkerSetTarget {
            endpoint: self.endpoint.clone(),
            group: self.endpoint.id().to_string(),
            generation,
            card: self.card.clone(),
            admitted_ids,
            excludes_images: false,
        })
    }

    async fn wait_ready(&self, generation: u64) {
        let expected: HashSet<_> = self.admissions.borrow().iter().copied().collect();
        let target = self.target(generation, self.admissions.subscribe()).id();
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let ready = self
                    .router
                    .binding
                    .load()
                    .as_ref()
                    .is_some_and(|binding| binding.target_id == target)
                    && self.router.available_worker_ids_for(
                        &self.endpoint.id().to_string(),
                        &self.endpoint.id(),
                    ) == Some(expected.clone());
                if ready {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("committed encoder admission must activate");
    }

    async fn admit_all(&self) {
        self.admissions.send_replace(self.ids.clone());
        self.wait_ready(1).await;
    }

    async fn release_for(&mut self, request_id: &str) -> (u64, PreprocessedRequest) {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let release = self.released.recv().await.unwrap();
                if release.1.encoder_result.as_ref().unwrap()["request_id"] == request_id {
                    break release;
                }
            }
        })
        .await
        .expect("producer must receive the handoff release")
    }

    async fn retire_producer(&self, generation: u64) {
        self.admissions.send_replace(vec![self.ids[1]]);
        self.wait_ready(generation).await;
        let binding = self.router.binding.load_full().unwrap();
        self._runtimes[0]
            .discovery()
            .unregister(dynamo_runtime::discovery::DiscoveryInstance::Endpoint(
                self.workers[0].instance().clone(),
            ))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            let mut instances = binding.router.client.instance_source.as_ref().clone();
            while instances
                .borrow_and_update()
                .iter()
                .any(|instance| instance.id() == self.ids[0])
            {
                instances.changed().await.unwrap();
            }
        })
        .await
        .expect("retired producer must leave raw discovery");
    }

    async fn shutdown(self) {
        drop(self.router);
        for worker in self.workers {
            worker.shutdown().await.unwrap();
        }
        self.runtime.shutdown();
    }
}

struct RetiringPrefill {
    admissions: watch::Sender<Vec<u64>>,
    replacement: u64,
    clear: bool,
}

#[async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
    for RetiringPrefill
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        self.admissions.send_replace(vec![self.replacement]);
        Err(crate::prefill_router::reject_stale_media_plan(request, self.clear).await)
    }
}

#[tokio::test]
async fn stale_media_plan_releases_original_encoder_after_booking_abort() {
    if isolated(concat!(
        module_path!(),
        "::stale_media_plan_releases_original_encoder_after_booking_abort"
    ))
    .await
    {
        return;
    }
    for clear in [false, true] {
        let mut fixture = Fixture::new().await;
        fixture.router.set_needs_encoder(true);
        let request = SingleIn::new(multimodal_request());
        let request_id = request.id().to_string();
        let downstream = Arc::new(RetiringPrefill {
            admissions: fixture.admissions.clone(),
            replacement: fixture.ids[1],
            clear,
        });
        let error = fixture
            .router
            .generate(request, downstream)
            .await
            .unwrap_err();
        assert!(dynamo_runtime::error::match_error_chain(
            error.as_ref(),
            &[dynamo_runtime::error::ErrorType::WorkerUnavailable],
            &[]
        ));
        fixture.wait_ready(1).await;
        let (producer, release) = fixture.release_for(&request_id).await;
        assert_eq!(producer, fixture.ids[0]);
        assert_eq!(
            release.encoder_result.as_ref().unwrap()["worker_id"],
            producer
        );
        fixture.shutdown().await;
    }
}

fn encoder_selection(
    registry: &dynamo_kv_router::plugins::RouterPluginRegistry,
    yaml: &str,
) -> anyhow::Result<Option<EncoderSelection>> {
    use crate::plugins::RouterPluginBuilder;
    use dynamo_kv_router::{config::KvRouterConfig, plugins::host::RouterPluginRegistryHostExt};

    let file = tempfile::NamedTempFile::new()?;
    std::fs::write(file.path(), format!("worker_selection:\n  {yaml}\n"))?;
    let config = KvRouterConfig {
        router_policy_config: Some(file.path().display().to_string()),
        ..Default::default()
    };
    let plugins = RouterPluginBuilder::new(registry.resolve_plugins(&config)?);
    EncoderSelection::resolve("model", &config, &plugins)
}

#[tokio::test]
async fn dedicated_encoder_keeps_defaults_and_rejects_kv_requirements() {
    if isolated(concat!(
        module_path!(),
        "::dedicated_encoder_keeps_defaults_and_rejects_kv_requirements"
    ))
    .await
    {
        return;
    }
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    use crate::plugins::RouterPluginBuilder;
    use dynamo_kv_router::plugins::host::{RouterPluginRegistryHostExt, RouterPlugins};
    let config = dynamo_kv_router::config::KvRouterConfig::default();
    let resolve = |plugins| {
        EncoderSelection::resolve("model", &config, &RouterPluginBuilder::new(plugins)).unwrap()
    };
    let kv =
        RouterPlugins::default().with_worker_selection(dynamo_router_policies::default_factory());
    assert!(resolve(kv.clone()).is_none());
    let factory = registry.resolve_type("least-loaded").unwrap();
    assert!(resolve(kv.with_dedicated_encoder("least-loaded".into(), factory)).is_some());
    for yaml in ["encode: default", "prefill: least-loaded\n  decode: random"] {
        assert!(encoder_selection(&registry, yaml).unwrap().is_none());
    }
    for yaml in [
        "encode: round-robin",
        "encode: random",
        "encode: least-loaded",
        "encode: device-aware-weighted",
    ] {
        assert!(
            encoder_selection(&registry, yaml).unwrap().is_some(),
            "{yaml}"
        );
    }
    for yaml in [
        "encode: dynamo-default-cost-fn",
        "encode: {type: random, hints: [{type: kv_fetch}]}",
    ] {
        let error = encoder_selection(&registry, yaml)
            .err()
            .expect("KV-only policy");
        assert!(
            error.to_string().contains("worker_selection.encode"),
            "{error}"
        );
    }
}

#[tokio::test]
async fn encoder_picker_routes_admitted_requests_and_releases_occupancy() {
    use dynamo_kv_router::plugins::worker_selection::*;
    if isolated(concat!(
        module_path!(),
        "::encoder_picker_routes_admitted_requests_and_releases_occupancy"
    ))
    .await
    {
        return;
    }

    #[derive(serde::Deserialize)]
    struct PickRow {
        row: usize,
    }

    impl WorkerPicker for PickRow {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::ACTIVE_REQUESTS
        }

        fn pick(
            &self,
            _: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            assert!(input.active_requests(0).is_some());
            Ok(self.row)
        }
    }

    let mut registry = dynamo_router_policies::default_registry();
    registry
        .register_worker_selection(
            "pick-row",
            Arc::new(|parameters| {
                let PickRow { row } = parameters.deserialize()?;
                Ok(Arc::new(move |context| {
                    assert_eq!(context.worker_type(), WorkerType::Encode);
                    assert_eq!(context.partition().model_name, "model");
                    WorkerSelectionPolicy::new("encode", vec![], Box::new(PickRow { row }))
                }))
            }),
        )
        .unwrap();

    use tracing_subscriber::{Layer, layer::SubscriberExt};
    #[derive(Clone, Default)]
    struct RouteModes(Arc<Mutex<Vec<String>>>);
    impl<S: tracing::Subscriber> Layer<S> for RouteModes {
        fn on_new_span(
            &self,
            attrs: &tracing::span::Attributes<'_>,
            _: &tracing::Id,
            _: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if attrs.metadata().name() == "router.route_request" {
                attrs.record(
                    &mut |field: &tracing::field::Field, value: &dyn std::fmt::Debug| {
                        if field.name() == "router_mode" {
                            self.0.lock().unwrap().push(format!("{value:?}"));
                        }
                    },
                );
            }
        }
    }

    let fixture = Fixture::new().await;
    fixture.admit_all().await;
    let modes = RouteModes::default();
    let _guard =
        tracing::subscriber::set_default(tracing_subscriber::registry().with(modes.clone()));
    let router = &fixture.router;
    let next = || super::encoded_worker(router);
    assert_ne!(next().await.unwrap(), next().await.unwrap());
    assert_eq!(
        modes.0.lock().unwrap().as_slice(),
        ["RoundRobin", "RoundRobin"]
    );

    // A replacement on the same endpoint must install the new generation's policy.
    let custom = encoder_selection(
        &registry,
        "encode: {type: pick-row, parameters: {row: 1}}\n  decode: least-loaded",
    )
    .unwrap();
    router.set_target_with_selection(
        Some(fixture.target(2, fixture.admissions.subscribe())),
        custom,
    );
    fixture.wait_ready(2).await;
    let binding = router.binding.load_full().unwrap();
    let load = binding.router.routing_occupancy_state().unwrap();
    let (route, stream) = binding
        .router
        .select_and_dispatch_with_pinned_route(SingleIn::new(multimodal_request()))
        .await
        .unwrap();
    assert_eq!(route.worker_id(), *fixture.ids.iter().max().unwrap());
    assert_eq!(modes.0.lock().unwrap().last().unwrap(), "pick-row");
    assert_eq!(load.load(route.worker_id()), 1);
    drop(stream);
    assert_eq!(load.load(route.worker_id()), 0);
    for _ in 0..2 {
        assert_eq!(next().await.unwrap(), *fixture.ids.iter().max().unwrap());
    }
    let only = *fixture.ids.iter().min().unwrap();
    fixture.admissions.send_replace(vec![only]);
    fixture.wait_ready(2).await;
    // Only one candidate remains. A bad picker row is a policy error,
    // distinct from the overload error for an empty pool.
    router.set_needs_encoder(true);
    let error = router
        .generate(
            SingleIn::new(multimodal_request()),
            Arc::new(CaptureEngine::default()),
        )
        .await
        .expect_err("invalid picker row");
    assert!(
        matches!(
            error.downcast_ref::<dynamo_worker_selection::SelectionFailure>(),
            Some(dynamo_worker_selection::SelectionFailure::Policy(
                WorkerSelectionPolicyError::InvalidPickerRow {
                    row: 1,
                    candidate_count: 1
                }
            ))
        ),
        "{error:#}"
    );
    assert_eq!(load.load(only), 0);
    router.set_needs_encoder(false);
    let downstream = Arc::new(CaptureEngine::default());
    drop(
        router
            .generate(SingleIn::new(multimodal_request()), downstream.clone())
            .await
            .unwrap(),
    );
    assert!(downstream.inline_encoder_fallback.load(Ordering::SeqCst));
    assert!(
        downstream
            .request
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .encoder_result
            .is_none()
    );
    assert_eq!(load.load(only), 0);
    drop(binding);

    let least = encoder_selection(&registry, "encode: least-loaded").unwrap();
    fixture.admissions.send_replace(fixture.ids.clone());
    router.set_target_with_selection(
        Some(fixture.target(3, fixture.admissions.subscribe())),
        least,
    );
    fixture.wait_ready(3).await;
    let binding = router.binding.load_full().unwrap();
    let load = binding.router.routing_occupancy_state().unwrap();
    // Holding the response stream open keeps just the producing encoder busy.
    let (route, stream) = binding
        .router
        .select_and_dispatch_with_pinned_route(SingleIn::new(multimodal_request()))
        .await
        .unwrap();
    let busy = route.worker_id();
    assert_eq!(load.load(busy), 1);
    let free = next().await.unwrap();
    assert_ne!(free, busy);
    assert_eq!(next().await, Some(free));
    assert_eq!(load.load(free), 0);
    drop(stream);
    assert_eq!(load.load(busy), 0);
    drop(binding);
    fixture.shutdown().await;
}

#[tokio::test]
async fn encoder_work_tracks_mixed_requests_through_error_and_cancellation() {
    use dynamo_kv_router::plugins::{experimental::encoder_work::*, worker_selection::*};
    if isolated(concat!(
        module_path!(),
        "::encoder_work_tracks_mixed_requests_through_error_and_cancellation"
    ))
    .await
    {
        return;
    }

    struct PickByAudio;

    impl WorkerPicker for PickByAudio {
        fn required_worker_inputs(&self) -> WorkerInputs {
            ENCODER_WORK | WorkerInputs::ACTIVE_REQUESTS
        }

        fn pick(
            &self,
            request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            let incoming = request.encoder_work().unwrap();
            if incoming.videos() != 0 {
                assert_eq!(
                    (incoming.images(), incoming.videos(), incoming.audio_clips()),
                    (1, 1, 2)
                );
                assert_eq!(incoming.video_frames(), None);
            }
            let mut best = (usize::MAX, 0);
            for row in 0..input.len() {
                let active = input.active_encoder_work(row).unwrap();
                let calls = input.active_requests(row).unwrap();
                assert_eq!(active.images() as u64, calls);
                assert_eq!(
                    active.images(),
                    active.videos(),
                    "only the mixed request can be active"
                );
                assert_eq!(input.active_encoder_work(input.len()), None);
                assert_eq!(active.audio_clips(), 2 * active.videos());
                best = best.min((active.audio_clips(), row));
            }
            Ok(best.1)
        }
    }

    let mut registry = dynamo_router_policies::default_registry();
    registry
        .register_worker_selection(
            "by-audio",
            Arc::new(|_| {
                Ok(Arc::new(|_| {
                    WorkerSelectionPolicy::new("encode", vec![], Box::new(PickByAudio))
                }))
            }),
        )
        .unwrap();
    let mut fixture = Fixture::new().await;
    fixture.admit_all().await;
    let router = fixture.router.clone();
    router.set_needs_encoder(true);
    router.set_target_with_selection(
        Some(fixture.target(2, fixture.admissions.subscribe())),
        encoder_selection(&registry, "encode: by-audio").unwrap(),
    );
    fixture.wait_ready(2).await;
    let first = *fixture.ids.iter().min().unwrap();
    let second = *fixture.ids.iter().max().unwrap();
    let mut mixed = media_request("image_url");
    let data = Arc::make_mut(mixed.multi_modal_data.as_mut().unwrap());
    data.insert(
        "video_url".into(),
        vec![MultimodalData::RawUrl("https://example.org/v.mp4".into())],
    );
    data.insert(
        "audio_url".into(),
        vec![MultimodalData::RawUrl("data:audio/wav;base64,AA==".into()); 2],
    );
    mixed.extra_args = Some(json!({"hold_encode": true}));
    let pending = router.generate(SingleIn::new(mixed), Arc::new(CaptureEngine::default()));
    {
        tokio::pin!(pending);
        tokio::select! {
            result = &mut pending => panic!("blocked encoder finished early: {result:?}"),
            seen = tokio::time::timeout(Duration::from_secs(5), fixture.released.recv()) => {
                assert_eq!(seen.unwrap().unwrap().0, first);
            }
        }
        assert_eq!(super::encoded_worker(&router).await, Some(second));
        let mut failed = multimodal_request();
        failed.sampling_options.n = Some(2);
        let error = router
            .generate(SingleIn::new(failed), Arc::new(CaptureEngine::default()))
            .await
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("encoder rejected request"),
            "{error:#}"
        );
        assert_eq!(super::encoded_worker(&router).await, Some(second));
    }
    fixture.release_gate.add_permits(1);
    assert_eq!(super::encoded_worker(&router).await, Some(first));
    fixture.shutdown().await;
}

#[tokio::test]
async fn encoder_work_moves_to_the_transport_fallback() {
    use dynamo_kv_router::plugins::{experimental::encoder_work::*, worker_selection::*};
    if isolated(concat!(
        module_path!(),
        "::encoder_work_moves_to_the_transport_fallback"
    ))
    .await
    {
        return;
    }

    struct Observe(Arc<AtomicUsize>);
    impl WorkerPicker for Observe {
        fn required_worker_inputs(&self) -> WorkerInputs {
            ENCODER_WORK
        }

        fn pick(
            &self,
            _: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            assert_eq!(input.len(), 1);
            assert_eq!(input.active_requests(0), None);
            self.0.store(
                input.active_encoder_work(0).unwrap().images(),
                Ordering::Relaxed,
            );
            Ok(0)
        }
    }

    let mut registry = dynamo_router_policies::default_registry();
    let observed = Arc::new(AtomicUsize::new(0));
    let seen = observed.clone();
    registry
        .register_worker_selection(
            "observe",
            Arc::new(move |_| {
                let seen = seen.clone();
                Ok(Arc::new(move |_| {
                    WorkerSelectionPolicy::new("encode", vec![], Box::new(Observe(seen.clone())))
                }))
            }),
        )
        .unwrap();

    let fixture = Fixture::new().await;
    fixture.router.set_target_with_selection(
        Some(fixture.target(2, fixture.admissions.subscribe())),
        encoder_selection(&registry, "encode: observe").unwrap(),
    );
    fixture.wait_ready(2).await;
    let binding = fixture.router.binding.load_full().unwrap();
    let work = binding.work.as_ref().unwrap();
    let load = binding.router.routing_occupancy_state().unwrap();
    let request = SingleIn::new(multimodal_request());
    let (selected, mut booking) = work.reserve(&binding.router, &request).unwrap();
    assert_eq!(selected, fixture.ids[0]);
    fixture.retire_producer(2).await;
    let (route, stream) = binding
        .router
        .dispatch_preselected_with_pinned_route(request, selected, work.name(), |id| {
            booking.retarget(id)
        })
        .await
        .unwrap();
    let final_worker = fixture.ids[1];
    assert_eq!(route.worker_id(), final_worker);
    assert_eq!((load.load(selected), load.load(final_worker)), (0, 1));
    assert_eq!(
        super::encoded_worker(&fixture.router).await,
        Some(final_worker)
    );
    assert_eq!(observed.load(Ordering::Relaxed), 1);
    drop(stream);
    drop(booking);
    assert_eq!(
        super::encoded_worker(&fixture.router).await,
        Some(final_worker)
    );
    assert_eq!(observed.load(Ordering::Relaxed), 0);
    assert_eq!(load.load(final_worker), 0);
    drop(binding);
    fixture.shutdown().await;
}
