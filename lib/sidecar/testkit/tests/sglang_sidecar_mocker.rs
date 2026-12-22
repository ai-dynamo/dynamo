// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use tonic_v14 as tonic;

use std::sync::Arc;

use dynamo_backend_common::{
    AsyncEngineContext, BackendError, DisaggregationMode, ErrorType, FinishReason, GenerateContext,
    LLMEngine, MultimodalData, OutputOptions, PrefillResult, PreprocessedRequest, SamplingOptions,
    StopConditions,
};
use dynamo_mocker::common::protocols::{EngineType, MockerConfig};
use dynamo_model_card::local_model::runtime_config::{
    GENERATE_ENGINE_INFO_RUNTIME_KEY, SGLANG_GENERATE_CAPABILITY,
};
use dynamo_sglang::{
    GrpcEndpoint, GrpcTransportConfig, SglangEngine, SglangEngineOptions,
    proto::sglang_service_server::SglangServiceServer,
};
use dynamo_sglang_mocker::{MockerServerConfig, ServerMode, SglangMockerService};
use futures::StreamExt;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;

struct RunningServer {
    endpoint: String,
    service: SglangMockerService,
    shutdown: Option<oneshot::Sender<()>>,
}

impl RunningServer {
    async fn start(mode: ServerMode, engine_args: MockerConfig) -> Self {
        Self::start_with(
            MockerServerConfig {
                mode,
                ..Default::default()
            },
            engine_args,
        )
        .await
    }

    async fn start_with(config: MockerServerConfig, engine_args: MockerConfig) -> Self {
        let service = SglangMockerService::new(config, engine_args).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (shutdown, shutdown_rx) = oneshot::channel();
        let server_service = service.clone();
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(SglangServiceServer::new(server_service))
                .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                    let _ = shutdown_rx.await;
                })
                .await
                .unwrap();
        });
        Self {
            endpoint: format!("http://{address}"),
            service,
            shutdown: Some(shutdown),
        }
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
    }
}

fn fast_engine_args() -> MockerConfig {
    MockerConfig::from_value(serde_json::json!({
        "dp_size": 1,
        "engine": {
            "backend": EngineType::Sglang,
            "block_size": 4,
            "num_gpu_blocks": 4_096,
            "max_num_seqs": 64,
            "max_num_batched_tokens": 1_024,
            "speedup_ratio": 0.0
        }
    }))
    .unwrap()
}

fn options(endpoint: &str) -> SglangEngineOptions {
    let mut options =
        SglangEngineOptions::new(GrpcEndpoint::parse(endpoint, "--grpc-endpoint").unwrap());
    options.transport = GrpcTransportConfig {
        connections: std::num::NonZeroUsize::new(1).unwrap(),
        connect_attempt_timeout: std::time::Duration::from_secs(1),
        retry_interval: std::time::Duration::from_secs(1),
        startup_deadline: std::time::Duration::from_secs(5),
        ..GrpcTransportConfig::default()
    };
    options
}

async fn sidecar(endpoint: &str, mode: DisaggregationMode) -> SglangEngine {
    let mut options = options(endpoint);
    if mode.is_prefill() {
        options.bootstrap_host = Some("127.0.0.1".to_string());
    }
    SglangEngine::connect(options).await.unwrap().0
}

fn request(max_tokens: u32) -> PreprocessedRequest {
    PreprocessedRequest::builder()
        .model("mocker-model".to_string())
        .token_ids(vec![11, 22, 33, 44])
        .stop_conditions(StopConditions {
            max_tokens: Some(max_tokens),
            ignore_eos: Some(true),
            ..Default::default()
        })
        .sampling_options(SamplingOptions {
            temperature: Some(0.0),
            ..Default::default()
        })
        .output_options(OutputOptions {
            logprobs: Some(2),
            prompt_logprobs: Some(1),
            ..Default::default()
        })
        .build()
        .unwrap()
}

async fn collect(
    engine: &SglangEngine,
    request: PreprocessedRequest,
) -> Vec<dynamo_backend_common::LLMEngineOutput> {
    collect_with_context(
        engine,
        request,
        dynamo_backend_common::testing::mock_context(),
    )
    .await
}

async fn collect_with_context(
    engine: &SglangEngine,
    request: PreprocessedRequest,
    context: Arc<dyn AsyncEngineContext>,
) -> Vec<dynamo_backend_common::LLMEngineOutput> {
    engine
        .generate(request, GenerateContext::new(context, None))
        .await
        .unwrap()
        .map(|item| item.unwrap())
        .collect()
        .await
}

#[tokio::test]
async fn sidecar_streams_incremental_mocker_tokens_logprobs_and_usage() {
    let server = RunningServer::start(ServerMode::Aggregated, fast_engine_args()).await;
    let engine = sidecar(&server.endpoint, DisaggregationMode::Aggregated).await;
    let config = engine.start(0).await.unwrap();
    let registration = config.llm.unwrap();
    assert_eq!(registration.context_length, Some(32_768));
    assert_eq!(registration.kv_cache_block_size, Some(4));
    assert_eq!(registration.total_kv_blocks, Some(4_096));
    assert_eq!(registration.max_num_seqs, Some(64));
    assert_eq!(registration.max_num_batched_tokens, Some(1_024));

    let context = dynamo_backend_common::testing::mock_context();
    let outputs = collect_with_context(&engine, request(3), Arc::clone(&context)).await;
    assert_eq!(outputs.len(), 3);
    assert!(outputs.iter().all(|output| output.token_ids.len() == 1));
    assert!(
        outputs
            .iter()
            .all(|output| output.log_probs.as_ref().unwrap().len() == 1)
    );
    assert!(
        outputs
            .iter()
            .all(|output| output.top_logprobs.as_ref().unwrap()[0].len() == 2)
    );
    let terminal = outputs.last().unwrap();
    assert_eq!(terminal.finish_reason, Some(FinishReason::Length));
    let usage = terminal.completion_usage.as_ref().unwrap();
    assert_eq!((usage.prompt_tokens, usage.completion_tokens), (4, 3));
    assert!(terminal.engine_data.as_ref().unwrap()["prompt_logprobs"].is_array());

    // A repeated public ID is a new dispatch with an rid of its own, so the
    // Mocker's tokens, seeded by the rid, may differ.
    let repeated = collect_with_context(&engine, request(3), context).await;
    assert_eq!(repeated.len(), 3);
    assert_eq!(
        repeated.last().unwrap().finish_reason,
        Some(FinishReason::Length)
    );
    assert_eq!(server.service.active_request_count(), 0);
}

#[tokio::test]
async fn prefill_handoff_round_trips_through_a_decode_server() {
    let prefill_server = RunningServer::start(ServerMode::Prefill, fast_engine_args()).await;
    let decode_server = RunningServer::start(ServerMode::Decode, fast_engine_args()).await;
    let prefill = sidecar(&prefill_server.endpoint, DisaggregationMode::Prefill).await;
    let decode = sidecar(&decode_server.endpoint, DisaggregationMode::Decode).await;
    prefill.start(0).await.unwrap();
    decode.start(1).await.unwrap();

    let prefill_outputs = collect(&prefill, request(3)).await;
    assert_eq!(prefill_outputs.len(), 2);
    assert!(prefill_outputs[0].token_ids.is_empty());
    assert!(prefill_outputs[0].finish_reason.is_none());
    let handoff = prefill_outputs[0]
        .disaggregated_params
        .as_deref()
        .cloned()
        .expect("prefill response should carry SGLang rendezvous metadata");
    assert_eq!(handoff["bootstrap_host"], "127.0.0.1");
    assert_eq!(handoff["bootstrap_port"], 8_998);
    assert!(handoff["bootstrap_room"].is_number());
    assert_eq!(prefill_outputs[1].finish_reason, Some(FinishReason::Length));
    assert!(prefill_outputs[1].disaggregated_params.is_none());

    let mut decode_request = request(3);
    decode_request.prefill_result = Some(PrefillResult {
        disaggregated_params: handoff,
        prompt_tokens_details: None,
    });
    let decode_outputs = collect(&decode, decode_request).await;
    assert_eq!(decode_outputs.len(), 3);
    assert_eq!(
        decode_outputs.last().unwrap().finish_reason,
        Some(FinishReason::Length)
    );
}

#[tokio::test]
async fn sidecar_abort_releases_mocker_work() {
    let mut args = fast_engine_args();
    args.speedup_ratio = 0.1;
    let server = RunningServer::start(ServerMode::Aggregated, args).await;
    let engine = sidecar(&server.endpoint, DisaggregationMode::Aggregated).await;
    engine.start(0).await.unwrap();

    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        let context = dynamo_backend_common::testing::mock_context();
        let mut stream = engine
            .generate(
                request(10_000),
                GenerateContext::new(Arc::clone(&context), None),
            )
            .await
            .unwrap();
        let first = stream.next().await.unwrap().unwrap();
        assert!(!first.token_ids.is_empty());
        assert!(first.finish_reason.is_none());
        engine.abort(Arc::clone(&context)).await;
        let outputs = stream.collect::<Vec<_>>().await;
        let (terminal, preceding) = outputs.split_last().expect("Abort must return an error");
        assert!(
            preceding
                .iter()
                .all(|output| output.as_ref().unwrap().finish_reason.is_none())
        );
        assert_eq!(
            terminal.as_ref().unwrap_err().error_type(),
            ErrorType::Backend(BackendError::Cancelled)
        );

        let mut metrics = server.service.metrics_receiver();
        loop {
            let snapshot = metrics.borrow_and_update().clone();
            if server.service.active_request_count() == 0
                && snapshot.running_requests == 0
                && snapshot.waiting_requests == 0
            {
                break;
            }
            metrics.changed().await.unwrap();
        }
        let recovered = collect(&engine, request(1)).await;
        assert_eq!(recovered[0].token_ids.len(), 1);
        assert_eq!(
            recovered.last().unwrap().finish_reason,
            Some(FinishReason::Length)
        );
        assert_eq!(server.service.active_request_count(), 0);
    })
    .await
    .expect("Abort should cancel scheduler work and permit another request");
}

#[tokio::test]
async fn request_cancellation_is_isolated_and_shutdown_reaches_grpc_streams() {
    let server = RunningServer::start(ServerMode::Aggregated, fast_engine_args()).await;
    let engine = sidecar(&server.endpoint, DisaggregationMode::Aggregated).await;
    engine.start(0).await.unwrap();

    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        let first_context = dynamo_backend_common::testing::mock_context();
        let mut streams = Vec::new();
        for context in [
            first_context.clone(),
            dynamo_backend_common::testing::mock_context(),
        ] {
            let mut stream = engine
                .generate(request(64), GenerateContext::new(context, None))
                .await
                .unwrap();
            let first = stream.next().await.unwrap().unwrap();
            assert!(!first.token_ids.is_empty());
            assert!(first.finish_reason.is_none());
            streams.push(stream);
        }

        first_context.stop_generating();
        assert_eq!(
            streams[0].next().await.unwrap().unwrap().finish_reason,
            Some(FinishReason::Cancelled)
        );
        assert!(streams[0].next().await.is_none());
        for stream in &mut streams[1..] {
            let next = stream.next().await.unwrap().unwrap();
            assert!(next.finish_reason.is_none());
        }

        engine.cleanup().await.unwrap();
        for stream in &mut streams[1..] {
            assert_eq!(
                stream.next().await.unwrap().unwrap().finish_reason,
                Some(FinishReason::Cancelled)
            );
            assert!(stream.next().await.is_none());
        }
        let late = collect(&engine, request(1)).await;
        assert_eq!(late.len(), 1);
        assert_eq!(late[0].finish_reason, Some(FinishReason::Cancelled));
    })
    .await
    .expect("request cancellation and engine shutdown must finish promptly");
}

/// SGLang's native HTTP encoder: `/health` answers, and `/encode` stays open
/// as it does until a language worker has taken the embedding. `/server_info`
/// answers as a `--language-only` engine's does, so that a second one serves
/// as a language worker's native HTTP.
struct FakeEncoder {
    address: String,
    /// The body of every `/encode` request.
    encodes: tokio::sync::watch::Receiver<Vec<serde_json::Value>>,
}

impl FakeEncoder {
    async fn start() -> Self {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let (record, encodes) = tokio::sync::watch::channel(Vec::new());
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let record = record.clone();
                tokio::spawn(async move {
                    let mut received = Vec::new();
                    let (head, length) = loop {
                        let mut chunk = [0; 4096];
                        let read = socket.read(&mut chunk).await.unwrap_or(0);
                        if read == 0 {
                            return;
                        }
                        received.extend_from_slice(&chunk[..read]);
                        let Some(end) = received.windows(4).position(|w| w == b"\r\n\r\n") else {
                            continue;
                        };
                        let head = String::from_utf8_lossy(&received[..end]).to_lowercase();
                        let length = head
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length:"))
                            .map_or(0, |value| value.trim().parse::<usize>().unwrap());
                        break (end + 4, length);
                    };
                    while received.len() < head + length {
                        let mut chunk = [0; 4096];
                        let read = socket.read(&mut chunk).await.unwrap_or(0);
                        if read == 0 {
                            return;
                        }
                        received.extend_from_slice(&chunk[..read]);
                    }
                    if received.starts_with(b"POST /encode ") {
                        let body = serde_json::from_slice(&received[head..head + length]).unwrap();
                        record.send_modify(|encodes| encodes.push(body));
                        std::future::pending::<()>().await;
                    }
                    if received.starts_with(b"GET /server_info ") {
                        let body = br#"{"language_only":true}"#;
                        let head = format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = socket.write_all(head.as_bytes()).await;
                        let _ = socket.write_all(body).await;
                        return;
                    }
                    let _ = socket
                        .write_all(
                            b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                        )
                        .await;
                });
            }
        });
        Self { address, encodes }
    }
}

/// What the engine refuses `request` with before SGLang sees it.
async fn refusal(
    engine: &SglangEngine,
    request: PreprocessedRequest,
    context: &Arc<dyn AsyncEngineContext>,
) -> ErrorType {
    let refused = engine
        .generate(request, GenerateContext::new(Arc::clone(context), None))
        .await;
    match refused {
        Ok(_) => panic!("the request must be refused"),
        Err(error) => error.error_type(),
    }
}

/// An encode worker starts the native encoder's `/encode` under a rid of the
/// encode's own and describes it. A `--route-to-encoder` language worker
/// takes media only with that description, and SGLang generates from it
/// under that rid.
#[tokio::test]
async fn a_language_worker_generates_from_an_encode_workers_result() {
    dynamo_sidecar_testkit::bounded(
        "the encode and the generation from its result",
        encode_then_generate(),
    )
    .await;
}

async fn encode_then_generate() {
    let mut encoder = FakeEncoder::start().await;
    // `--route-to-encoder` checks the engine's `--language-only` over its
    // native HTTP.
    let language_http = FakeEncoder::start().await;
    let server = RunningServer::start_with(
        MockerServerConfig {
            http_port: language_http
                .address
                .rsplit_once(':')
                .unwrap()
                .1
                .parse()
                .unwrap(),
            ..Default::default()
        },
        fast_engine_args(),
    )
    .await;

    let mut encode_options = options(&encoder.address);
    encode_options.worker.disaggregation_mode = DisaggregationMode::Encode;
    encode_options.encoder.model_path = Some("mocker-model".into());
    let (encode_worker, config) = SglangEngine::connect(encode_options).await.unwrap();
    assert_eq!(config.component, "encode");
    assert_eq!(config.model_name, "mocker-model");
    assert_eq!(encode_worker.start(0).await.unwrap().model, "mocker-model");
    assert!(encode_worker.kv_event_sources().await.unwrap().is_empty());

    let mut language_options = options(&server.endpoint);
    language_options.worker.route_to_encoder = true;
    let (language, config) = SglangEngine::connect(language_options).await.unwrap();
    assert!(config.route_to_encoder);
    let advertised = language.start(1).await.unwrap().runtime_data;
    assert_eq!(advertised["requires_encoder_result"], true);

    let mut media = request(3);
    media.multi_modal_data = Some(Arc::new(std::collections::HashMap::from([(
        "image_url".to_string(),
        vec![MultimodalData::RawUrl("data:image/png;base64,AAAA".into())],
    )])));
    let context = dynamo_backend_common::testing::mock_context();

    // The language worker cannot encode media itself.
    assert_eq!(
        refusal(&language, media.clone(), &context).await,
        ErrorType::Unavailable
    );

    let encoded = collect_with_context(&encode_worker, media.clone(), Arc::clone(&context)).await;
    let [terminal] = encoded.as_slice() else {
        panic!("an encode yields one terminal, got {encoded:?}");
    };
    assert_eq!(terminal.finish_reason, Some(FinishReason::Stop));
    assert!(terminal.token_ids.is_empty());
    let result = *terminal.encoder_result.clone().unwrap();
    // Drawn at random for each encode, so that a retry has a rid of its own.
    let token = result["token"].as_u64().unwrap();
    let rid = format!("{}-{token:08x}", context.id());
    assert_eq!(
        result,
        serde_json::json!({
            "encoder_url": format!("http://{}", encoder.address),
            "request_id": context.id(),
            "token": token,
            "parts": [{"modality": "image", "items": 1}],
        })
    );
    let encodes = encoder
        .encodes
        .wait_for(|encodes| !encodes.is_empty())
        .await
        .unwrap()
        .clone();
    assert_eq!(encodes.len(), 1);
    assert_eq!(encodes[0]["req_id"], format!("{rid}_local_part_0"));
    assert_eq!(encodes[0]["modality"], "IMAGE");

    // A result of another request is refused before SGLang sees it.
    let mut foreign = media.clone();
    let mut other = result.clone();
    other["request_id"] = "another-request".into();
    foreign.encoder_result = Some(other);
    assert_eq!(
        refusal(&language, foreign, &context).await,
        ErrorType::Backend(BackendError::InvalidArgument)
    );

    media.encoder_result = Some(result);
    let generated = collect_with_context(&language, media, Arc::clone(&context)).await;
    assert_eq!(generated.len(), 3);
    assert_eq!(
        generated.last().unwrap().finish_reason,
        Some(FinishReason::Length)
    );
    // SGLang registers with the encoder under its rid, so the rid must be the
    // one the parts were addressed to. The Mocker derives its tokens from the
    // rid it received.
    let tokens: Vec<u32> = generated
        .iter()
        .flat_map(|output| output.token_ids.iter().copied())
        .collect();
    let seed = server.service.config().seed;
    let expected = dynamo_mocker::live::deterministic_output_tokens(seed, &rid, 3);
    assert_eq!(tokens, expected);
    assert_eq!(server.service.active_request_count(), 0);

    encode_worker.cleanup().await.unwrap();
    language.cleanup().await.unwrap();
}

#[path = "../../../mocker/servers/tests/common/mod.rs"]
mod common;

#[tokio::test]
async fn sidecar_relays_stored_and_evicted_blocks() {
    let mut args = fast_engine_args();
    args.enable_prefix_caching = true;
    args.num_gpu_blocks = 8;
    let block_size = u32::try_from(args.block_size).unwrap();
    let server = RunningServer::start(ServerMode::Aggregated, args).await;
    let engine = sidecar(&server.endpoint, DisaggregationMode::Aggregated).await;
    engine.start(0).await.unwrap();
    common::check_kv_events(&engine, block_size, true).await;
    engine.cleanup().await.unwrap();
}

#[path = "../../../mocker/servers/tests/common/parity.rs"]
mod parity;

/// The `GetServerInfo` fields the sidecar reads that registration does not show.
async fn server_info(endpoint: &str) -> (String, serde_json::Value) {
    let info = dynamo_sglang::proto::sglang_service_client::SglangServiceClient::connect(
        endpoint.to_string(),
    )
    .await
    .unwrap()
    .get_server_info(dynamo_sglang::proto::GetServerInfoRequest {})
    .await
    .unwrap()
    .into_inner();
    (
        info.version,
        serde_json::json!({
            "num_reserved_tokens": info.num_reserved_tokens,
            "incremental_streaming_output": info.incremental_streaming_output,
            "disaggregation_mode": info.disaggregation_mode,
            "allow_auto_truncate": info.allow_auto_truncate,
            "skip_tokenizer_init": info.skip_tokenizer_init,
        }),
    )
}

#[tokio::test]
#[ignore = "needs a live SGLang engine; run lib/mocker/servers/parity/run.py"]
async fn parity_with_live_engine() {
    let live = parity::LiveEngine::from_env();
    let engine = sidecar(&live.endpoint, DisaggregationMode::Aggregated).await;
    let config = engine.start(0).await.unwrap();
    let args = MockerConfig::from_value(parity::mocker_engine_args("sglang", &config)).unwrap();
    let llm = config.llm.clone().unwrap();
    let context_length = llm.context_length.unwrap();
    let block_size = llm.kv_cache_block_size.unwrap();
    let server = RunningServer::start_with(
        MockerServerConfig {
            context_length,
            ..Default::default()
        },
        args,
    )
    .await;
    let mocker = sidecar(&server.endpoint, DisaggregationMode::Aggregated).await;
    let mocker_config = mocker.start(0).await.unwrap();

    let (mocker_version, mocker_info) = server_info(&server.endpoint).await;
    let (live_version, live_info) = server_info(&live.endpoint).await;
    assert_eq!(mocker_info, live_info);
    // The mocker serves gRPC only; real SGLang also offers native HTTP generation.
    let mut engine_registration = parity::registration(&config);
    engine_registration["runtime_data"]
        .as_array_mut()
        .unwrap()
        .retain(|key| key != SGLANG_GENERATE_CAPABILITY && key != GENERATE_ENGINE_INFO_RUNTIME_KEY);
    assert_eq!(parity::registration(&mocker_config), engine_registration);
    parity::assert_same(
        &parity::aggregated(
            &parity::served(&config),
            &engine,
            context_length,
            block_size,
        )
        .await,
        &parity::aggregated(
            &parity::served(&mocker_config),
            &mocker,
            context_length,
            block_size,
        )
        .await,
    );
    for backend in [&engine, &mocker] {
        common::check_kv_events(backend, block_size, false).await;
    }
    engine.cleanup().await.unwrap();
    mocker.cleanup().await.unwrap();
    assert_eq!(mocker_version, live_version);
    live.assert_version(dynamo_sglang_mocker::ENGINE_VERSION);
}
