// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Drives the real TensorRT-LLM sidecar against the Mocker server over a real
//! socket. Nothing here stubs the sidecar: if the mocker violates the OpenEngine
//! contract the sidecar actually enforces, these fail.

use prost_types_v14 as prost_types;
use tonic_health_v14 as tonic_health;
use tonic_v14 as tonic;

use dynamo_backend_common::{
    DisaggregationMode, ErrorType, FinishReason, GenerateContext, LLMEngine, OutputOptions,
    PrefillResult, PreprocessedRequest, SamplingOptions, StopConditions,
};
use dynamo_mocker::common::protocols::{EngineType, MockerConfig};
use dynamo_trtllm::proto::control_server::ControlServer;
use dynamo_trtllm::proto::inference_server::InferenceServer;
use dynamo_trtllm::{GrpcEndpoint, GrpcTransportConfig, TrtllmEngine, TrtllmEngineOptions};
use dynamo_trtllm_mocker::{MockerServerConfig, ServerMode, TrtllmMockerService};
use futures::StreamExt;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;

const MODEL: &str = "mocker-model";

struct RunningServer {
    endpoint: String,
    service: TrtllmMockerService,
    shutdown: Option<oneshot::Sender<()>>,
}

impl RunningServer {
    async fn start(mode: ServerMode, engine_args: MockerConfig) -> Self {
        Self::start_with(
            MockerServerConfig {
                mode,
                model: MODEL.to_string(),
                context_length: 4_096,
                ..Default::default()
            },
            engine_args,
        )
        .await
    }

    async fn start_with(config: MockerServerConfig, engine_args: MockerConfig) -> Self {
        let service = TrtllmMockerService::new(config, engine_args).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (shutdown, shutdown_rx) = oneshot::channel();
        let inference_service = service.clone();
        let control_service = service.clone();
        let (health, health_service) = tonic_health::server::health_reporter();
        health
            .set_serving::<ControlServer<TrtllmMockerService>>()
            .await;
        health
            .set_serving::<InferenceServer<TrtllmMockerService>>()
            .await;
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(InferenceServer::new(inference_service))
                .add_service(ControlServer::new(control_service))
                .add_service(health_service)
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
            "backend": EngineType::Trtllm,
            "block_size": 4,
            "num_gpu_blocks": 4096,
            "max_num_seqs": 64,
            "max_num_batched_tokens": 1024,
            "speedup_ratio": 0.0
        }
    }))
    .unwrap()
}

/// `--model-path` is mandatory and becomes `GenerateRequest.model`. The server
/// does not compare it against its own `--model` -- only an empty model is
/// refused -- so this matches the server's name to keep registration and
/// routing readable, not to get the request served.
async fn sidecar(endpoint: &str, mode: DisaggregationMode) -> TrtllmEngine {
    let mut options = TrtllmEngineOptions::new(
        GrpcEndpoint::parse(endpoint, "--grpc-endpoint").unwrap(),
        MODEL.to_string(),
    );
    options.transport = GrpcTransportConfig {
        connections: std::num::NonZeroUsize::new(1).unwrap(),
        startup_deadline: std::time::Duration::from_secs(5),
        connect_attempt_timeout: std::time::Duration::from_secs(1),
        ..Default::default()
    };
    options.worker.disaggregation_mode = mode;
    TrtllmEngine::connect(options).await.unwrap().0
}

/// Note the absence of `prompt_logprobs`: the TensorRT-LLM sidecar rejects it
/// client-side, so a request carrying it never reaches the server.
fn request(max_tokens: u32) -> PreprocessedRequest {
    PreprocessedRequest::builder()
        .model(MODEL.to_string())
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
            ..Default::default()
        })
        .build()
        .unwrap()
}

async fn collect(
    engine: &TrtllmEngine,
    request: PreprocessedRequest,
) -> Vec<dynamo_backend_common::LLMEngineOutput> {
    let context = dynamo_backend_common::testing::mock_context();
    engine
        .generate(request, GenerateContext::new(context, None))
        .await
        .unwrap()
        .map(|item| item.unwrap())
        .collect()
        .await
}

/// A real TensorRT-LLM server answers `GetModelInfo` for any nonempty model
/// path; the sidecar must register the reported name while keeping its source.
#[tokio::test]
async fn sidecar_registers_the_engine_reported_name() {
    let server = RunningServer::start_with(
        MockerServerConfig {
            model: "some-other-model".to_string(),
            context_length: 4_096,
            ..Default::default()
        },
        fast_engine_args(),
    )
    .await;
    let engine = sidecar(&server.endpoint, DisaggregationMode::Aggregated).await;

    let config = engine.start(0).await.expect("start is not a name check");
    assert_eq!(config.model, MODEL);
    assert_eq!(
        config.served_model_name.as_deref(),
        Some("some-other-model")
    );
    assert_eq!(
        config.llm.expect("llm registration").context_length,
        Some(4_096),
        "the window comes from the engine, whatever it calls its model"
    );
}

/// The flagship: a real prefill sidecar hands off to a real decode sidecar, and
/// the decode server verifies the payload arrived byte-for-byte.
#[tokio::test]
async fn prefill_handoff_round_trips_through_a_decode_server() {
    let prefill_server = RunningServer::start_with(
        MockerServerConfig {
            mode: ServerMode::Prefill,
            context_length: 4_096,
            is_request_recording_enabled: true,
            ..Default::default()
        },
        fast_engine_args(),
    )
    .await;
    let decode_server = RunningServer::start_with(
        MockerServerConfig {
            mode: ServerMode::Decode,
            context_length: 4_096,
            is_request_recording_enabled: true,
            ..Default::default()
        },
        fast_engine_args(),
    )
    .await;
    let prefill = sidecar(&prefill_server.endpoint, DisaggregationMode::Prefill).await;
    let decode = sidecar(&decode_server.endpoint, DisaggregationMode::Decode).await;
    prefill.start(0).await.unwrap();
    decode.start(1).await.unwrap();

    let outputs = collect(&prefill, request(8)).await;
    assert_eq!(outputs.len(), 1);
    let prefill_output = &outputs[0];
    assert!(prefill_output.token_ids.is_empty());
    // The frontend's prefill router treats any other terminal reason as
    // "already complete" and never runs the decode leg.
    assert_eq!(prefill_output.finish_reason, Some(FinishReason::Length));
    let usage = prefill_output.completion_usage.as_ref().unwrap();
    assert_eq!((usage.prompt_tokens, usage.completion_tokens), (4, 0));

    let sent = prefill_server.service.received_requests();
    assert_eq!(sent.len(), 1);
    // The mocker enforces this, so the assertion is belt-and-braces -- but it
    // names the sidecar behaviour the rest of this test depends on.
    assert_eq!(sent[0].stopping.as_ref().unwrap().max_tokens, Some(1));
    assert!(sent[0].extra.is_some());
    assert!(
        sent[0]
            .kv
            .as_ref()
            .and_then(|kv| kv.session.as_ref())
            .is_none()
    );

    let mut handoff = prefill_output
        .disaggregated_params
        .as_deref()
        .cloned()
        .unwrap();
    assert!(
        handoff["session_id"]
            .as_str()
            .unwrap()
            .starts_with("mocker-prefill-")
    );
    assert_eq!(handoff["transfer_backend"], "MOCKER");
    assert_eq!(handoff["endpoints"][0]["port"], 5600);
    assert_eq!(handoff["dp_rank"], 0);
    // Opaque attributes the sidecar cannot interpret must survive verbatim.
    assert!(handoff["attributes"]["mocker_request_id"].is_string());
    assert!(handoff["attributes"]["first_gen_tokens"].is_array());
    // A whole double must arrive as an integer, a fractional one unrounded.
    assert_eq!(handoff["attributes"]["mocker_prompt_tokens"], 4);
    assert_eq!(handoff["attributes"]["mocker_ttft_ms"], 12.5);

    let first_token = handoff["attributes"]["first_gen_tokens"][0]
        .as_u64()
        .unwrap();
    let first_logprobs = &handoff["attributes"]["first_gen_log_probs"][0];
    assert_eq!(first_logprobs.as_array().unwrap().len(), 2);
    assert_eq!(first_logprobs[0][0], first_token);
    assert_eq!(first_logprobs[0][2], 1);
    // The engine can sample outside top-N; all values must come from the handoff.
    handoff["attributes"]["first_gen_log_probs"] = serde_json::json!([[
        [first_token, -0.4242, 3],
        [first_token + 1, -0.25, 1],
        [first_token + 2, -0.5, 2],
        [first_token + 3, -0.7, null],
    ]]);

    let mut decode_request = request(3);
    decode_request.prefill_result = Some(PrefillResult {
        disaggregated_params: handoff,
        prompt_tokens_details: None,
    });
    let outputs = collect(&decode, decode_request).await;
    assert_eq!(outputs.len(), 4);
    assert_eq!(outputs[0].log_probs.as_deref(), Some(&[-0.4242][..]));
    let candidates = &outputs[0].top_logprobs.as_ref().unwrap()[0];
    assert_eq!(candidates.len(), 2);
    assert_eq!(
        (
            candidates[0].token_id,
            candidates[0].logprob,
            candidates[0].rank
        ),
        ((first_token + 1) as u32, -0.25, 1)
    );
    assert_eq!(
        (
            candidates[1].token_id,
            candidates[1].logprob,
            candidates[1].rank
        ),
        ((first_token + 2) as u32, -0.5, 2)
    );
    assert_eq!(
        outputs.last().unwrap().finish_reason,
        Some(FinishReason::Length)
    );

    let sent = decode_server.service.received_requests();
    let replayed = sent[0]
        .kv
        .as_ref()
        .and_then(|kv| kv.session.as_ref())
        .expect("the decode leg must carry the session");
    assert_eq!(replayed.transfer_backend, "MOCKER");
    // The context phase's first token is the decode leg's first output, as a
    // real generation worker would replay it.
    assert_eq!(
        outputs[0].token_ids[0],
        handoff_first_token(replayed).expect("handoff carries a first token")
    );
}

fn handoff_first_token(session: &dynamo_trtllm::proto::KvSessionRef) -> Option<u32> {
    use prost_types::value::Kind;
    let attributes = session.attributes_struct.as_ref()?;
    let Some(Kind::ListValue(list)) = attributes.fields.get("first_gen_tokens")?.kind.as_ref()
    else {
        return None;
    };
    match list.values.first()?.kind.as_ref()? {
        Kind::NumberValue(value) => Some(*value as u32),
        _ => None,
    }
}

/// The decode server must reject a handoff that lost an opaque field, or the
/// round trip above would prove nothing about verbatim forwarding.
#[tokio::test]
async fn decode_rejects_a_handoff_with_a_dropped_opaque_field() {
    let prefill_server = RunningServer::start(ServerMode::Prefill, fast_engine_args()).await;
    let decode_server = RunningServer::start(ServerMode::Decode, fast_engine_args()).await;
    let prefill = sidecar(&prefill_server.endpoint, DisaggregationMode::Prefill).await;
    let decode = sidecar(&decode_server.endpoint, DisaggregationMode::Decode).await;
    prefill.start(0).await.unwrap();
    decode.start(1).await.unwrap();

    let outputs = collect(&prefill, request(8)).await;
    let mut handoff = outputs[0].disaggregated_params.as_deref().cloned().unwrap();
    handoff["attributes"]
        .as_object_mut()
        .unwrap()
        .remove("mocker_request_id");

    let mut decode_request = request(3);
    decode_request.prefill_result = Some(PrefillResult {
        disaggregated_params: handoff,
        prompt_tokens_details: None,
    });
    let context = dynamo_backend_common::testing::mock_context();
    let failed = match decode
        .generate(decode_request, GenerateContext::new(context, None))
        .await
    {
        Err(_) => true,
        Ok(stream) => {
            stream
                .map(|item| item.is_err())
                .any(|failed| async move { failed })
                .await
        }
    };
    assert!(failed, "a mangled handoff must fail the decode request");
}

#[tokio::test]
async fn capacity_rejection_surfaces_as_a_sidecar_error() {
    let server = RunningServer::start(
        ServerMode::Aggregated,
        MockerConfig::from_value(serde_json::json!({
            "dp_size": 1,
            "engine": {
                "backend": EngineType::Trtllm,
                "block_size": 4,
                "num_gpu_blocks": 1,
                "max_num_seqs": 8,
                "max_num_batched_tokens": 64,
                "speedup_ratio": 0.0
            }
        }))
        .unwrap(),
    )
    .await;
    let engine = sidecar(&server.endpoint, DisaggregationMode::Aggregated).await;
    engine.start(0).await.unwrap();

    let mut oversized = request(4);
    oversized.token_ids = std::sync::Arc::new(vec![1, 2, 3, 4, 5]);
    let context = dynamo_backend_common::testing::mock_context();
    let stream = engine
        .generate(oversized, GenerateContext::new(context, None))
        .await
        .unwrap();
    let mut stream = stream;
    let mut error = None;
    while let Some(item) = stream.next().await {
        if let Err(failure) = item {
            error = Some(failure);
            break;
        }
    }
    let error = error.expect("an in-band EngineError must fail the request");
    // Deliberately NOT `WorkerOverloaded`. A capacity rejection reaches the
    // client as the servicer's post-acceptance default, ERROR_CODE_INTERNAL
    // with retryable=false, so the sidecar must not migrate it: upstream
    // spends ERROR_CODE_OVERLOADED only on its consumer-stall watchdog, which
    // measures the sidecar's own backpressure rather than engine capacity.
    //
    // This is a real gap in the protocol rather than a preference -- there is
    // no code today that says "this engine is full, another may have room".
    // Revisit on both sides together if upstream adds one.
    assert!(
        !matches!(error.error_type(), ErrorType::WorkerOverloaded),
        "a capacity rejection must not be migratable while upstream has no \
         code for admission pressure: {error}"
    );
}

/// The only path in this crate with real concurrency: the sidecar's abort
/// travels as `Control.Abort` while the response stream is being polled, and
/// the two answers have to agree.
#[tokio::test]
async fn sidecar_abort_cancels_the_mocker_request() {
    let server = RunningServer::start(
        ServerMode::Aggregated,
        MockerConfig::from_value(serde_json::json!({
            "dp_size": 1,
            "engine": {
                "backend": EngineType::Trtllm,
                "block_size": 4,
                "num_gpu_blocks": 4096,
                "max_num_seqs": 64,
                "max_num_batched_tokens": 1024,
                "speedup_ratio": 0.1
            }
        }))
        .unwrap(),
    )
    .await;
    let engine = sidecar(&server.endpoint, DisaggregationMode::Aggregated).await;
    engine.start(0).await.unwrap();

    let context = dynamo_backend_common::testing::mock_context();
    let mut stream = engine
        .generate(request(2_000), GenerateContext::new(context.clone(), None))
        .await
        .unwrap();
    let _first = stream.next().await.unwrap().unwrap();

    engine.abort(context.clone()).await;

    // The request must still terminate rather than surfacing an engine error.
    let mut terminal = None;
    while let Some(item) = stream.next().await {
        if let Ok(output) = item
            && output.finish_reason.is_some()
        {
            terminal = output.finish_reason;
        }
    }
    assert!(
        terminal.is_some(),
        "an aborted request must still terminate"
    );

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while server.service.active_request_count() != 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "abort must release the request"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

#[path = "../../tests/common/parity.rs"]
mod parity;

#[tokio::test]
#[ignore = "needs a live TensorRT-LLM engine; run lib/mocker/servers/parity/run.py"]
async fn parity_with_live_engine() {
    let live = parity::LiveEngine::from_env();
    let engine = sidecar(&live.endpoint, DisaggregationMode::Aggregated).await;
    let config = engine.start(0).await.unwrap();
    // run.py leaves the engine's chunked prefill at its default, off, which
    // the Control API does not report.
    let mut engine_args = parity::mocker_engine_args("trtllm", &config);
    engine_args["engine"]["enable_chunked_prefill"] = false.into();
    let args = MockerConfig::from_value(engine_args).unwrap();
    let llm = config.llm.as_ref().unwrap();
    let context_length = llm.context_length.unwrap();
    let block_size = llm.kv_cache_block_size.unwrap();
    let max_num_tokens = u32::try_from(llm.max_num_batched_tokens.unwrap()).unwrap();
    assert!(
        max_num_tokens < context_length,
        "run.py must set max_num_tokens below the context length to exercise its prompt limit"
    );
    let mocker_server = |mode| {
        RunningServer::start_with(
            MockerServerConfig {
                mode,
                model: MODEL.to_string(),
                context_length,
                ..Default::default()
            },
            args.clone(),
        )
    };
    let server = mocker_server(ServerMode::Aggregated).await;
    let mocker = sidecar(&server.endpoint, DisaggregationMode::Aggregated).await;
    let mocker_config = mocker.start(0).await.unwrap();

    assert_eq!(
        parity::registration(&mocker_config),
        parity::registration(&config)
    );
    assert_eq!(
        mocker.kv_event_sources().await.unwrap().len(),
        engine.kv_event_sources().await.unwrap().len()
    );
    parity::assert_same(
        &parity::aggregated(MODEL, &engine, context_length, block_size).await,
        &parity::aggregated(MODEL, &mocker, context_length, block_size).await,
    );
    let engine_over = parity::over_max_num_tokens(MODEL, &engine, max_num_tokens).await;
    assert!(
        engine_over.is_err(),
        "the engine must reject a prompt over max_num_tokens: {engine_over:?}"
    );
    parity::assert_same(
        &[("over_max_num_tokens", engine_over)],
        &[(
            "over_max_num_tokens",
            parity::over_max_num_tokens(MODEL, &mocker, max_num_tokens).await,
        )],
    );

    // The engine runs a cache transceiver, so the same process serves a context leg.
    let prefill_server = mocker_server(ServerMode::Prefill).await;
    let engine_prefill = sidecar(&live.endpoint, DisaggregationMode::Prefill).await;
    let mocker_prefill = sidecar(&prefill_server.endpoint, DisaggregationMode::Prefill).await;
    engine_prefill.start(1).await.unwrap();
    mocker_prefill.start(1).await.unwrap();
    assert_eq!(
        parity::prefill(MODEL, &mocker_prefill).await,
        parity::prefill(MODEL, &engine_prefill).await,
    );
    // A context-only request is not exempt from the limit.
    parity::assert_same(
        &[(
            "prefill_over_max_num_tokens",
            parity::over_max_num_tokens(MODEL, &engine_prefill, max_num_tokens).await,
        )],
        &[(
            "prefill_over_max_num_tokens",
            parity::over_max_num_tokens(MODEL, &mocker_prefill, max_num_tokens).await,
        )],
    );
    for backend in [&engine, &mocker, &engine_prefill, &mocker_prefill] {
        backend.cleanup().await.unwrap();
    }
    live.assert_version(dynamo_trtllm_mocker::ENGINE_VERSION);
}
