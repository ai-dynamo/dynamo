// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use tonic_health_v14 as tonic_health;
use tonic_v14 as tonic;

use dynamo_backend_common::transport::DEFAULT_MAX_GRPC_MESSAGE_SIZE;
use dynamo_backend_common::{
    DisaggregationMode, FinishReason, GenerateContext, LLMEngine, MultimodalData, OutputOptions,
    PrefillResult, PreprocessedRequest, SamplingOptions, StopConditions,
};
use dynamo_mocker::common::protocols::MockerConfig;
use dynamo_vllm::proto::control_server::ControlServer;
use dynamo_vllm::proto::inference_server::InferenceServer;
use dynamo_vllm::proto::kv_events_server::KvEventsServer;
use dynamo_vllm::{GrpcEndpoint, GrpcTransportConfig, VllmEngine, VllmEngineOptions};
use dynamo_vllm_mocker::{MockerServerConfig, ServerMode, VllmMockerService};
use futures::StreamExt;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;

struct RunningServer {
    endpoint: String,
    service: VllmMockerService,
    shutdown: Option<oneshot::Sender<()>>,
    _model_dir: Option<tempfile::TempDir>,
}

impl RunningServer {
    async fn start(mode: ServerMode, engine_args: MockerConfig, supports_multimodal: bool) -> Self {
        Self::start_with(mode, engine_args, supports_multimodal, true).await
    }

    /// `kv_events: false` emulates an engine that predates the `KvEvents` service.
    async fn start_with(
        mode: ServerMode,
        engine_args: MockerConfig,
        supports_multimodal: bool,
        kv_events: bool,
    ) -> Self {
        // Keep image-token discovery local; text fixtures keep their original model.
        let model_dir = supports_multimodal.then(|| {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(
                dir.path().join("config.json"),
                r#"{"model_type":"qwen2_5_vl","vision_token_id":151654,"image_token_id":151655}"#,
            )
            .unwrap();
            std::fs::write(dir.path().join("preprocessor_config.json"), "{}").unwrap();
            dir
        });
        let mut config = MockerServerConfig {
            mode,
            supports_multimodal,
            ..Default::default()
        };
        if let Some(dir) = &model_dir {
            config.model = dir.path().to_string_lossy().into_owned();
        }
        let service = VllmMockerService::new(config, engine_args).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (shutdown, shutdown_rx) = oneshot::channel();
        let inference_service = service.clone();
        let control_service = service.clone();
        let kv_events_service = service.clone();
        let (health, health_service) = tonic_health::server::health_reporter();
        health
            .set_serving::<ControlServer<VllmMockerService>>()
            .await;
        health
            .set_serving::<InferenceServer<VllmMockerService>>()
            .await;
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(
                    InferenceServer::new(inference_service)
                        .max_decoding_message_size(DEFAULT_MAX_GRPC_MESSAGE_SIZE)
                        .max_encoding_message_size(DEFAULT_MAX_GRPC_MESSAGE_SIZE),
                )
                .add_service(ControlServer::new(control_service))
                .add_optional_service(kv_events.then(|| KvEventsServer::new(kv_events_service)))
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
            _model_dir: model_dir,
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
            "block_size": 4,
            "num_gpu_blocks": 4096,
            "max_num_seqs": 64,
            "max_num_batched_tokens": 1024,
            "speedup_ratio": 0.0
        }
    }))
    .unwrap()
}

async fn sidecar(endpoint: &str, mode: DisaggregationMode) -> VllmEngine {
    let mut options =
        VllmEngineOptions::new(GrpcEndpoint::parse(endpoint, "--grpc-endpoint").unwrap());
    options.transport = GrpcTransportConfig {
        connections: std::num::NonZeroUsize::new(1).unwrap(),
        startup_deadline: std::time::Duration::from_secs(5),
        connect_attempt_timeout: std::time::Duration::from_secs(1),
        ..Default::default()
    };
    options.worker.disaggregation_mode = mode;
    VllmEngine::connect(options).await.unwrap().0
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
    engine: &VllmEngine,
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

fn with_image(mut request: PreprocessedRequest, source: String) -> PreprocessedRequest {
    request.multi_modal_data = Some(std::collections::HashMap::from([(
        "image_url".to_string(),
        vec![MultimodalData::RawUrl(source)],
    )]));
    request
}

#[tokio::test]
async fn large_inline_image_streams_through_sidecar() {
    let mut args = fast_engine_args();
    args.enable_prefix_caching = false;
    let server = RunningServer::start(ServerMode::Aggregated, args, true).await;
    let engine = sidecar(&server.endpoint, DisaggregationMode::Aggregated).await;
    engine.start(0).await.unwrap();
    // Exceeds Tonic's default 4 MiB limit. The mock must not decode the image.
    let req = with_image(
        request(3),
        format!("data:image/png;base64,{}", "A".repeat(5 * 1024 * 1024)),
    );
    let outputs = collect(&engine, req).await;
    assert_eq!(
        outputs
            .iter()
            .map(|output| output.token_ids.len())
            .sum::<usize>(),
        3
    );
    let terminal = outputs.last().unwrap();
    assert_eq!(terminal.finish_reason, Some(FinishReason::Length));
    let usage = terminal.completion_usage.as_ref().unwrap();
    assert_eq!((usage.prompt_tokens, usage.completion_tokens), (4, 3));
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn prefill_handoff_round_trips_through_a_decode_server() {
    for image in [false, true] {
        let mut args = fast_engine_args();
        if image {
            args.enable_prefix_caching = false;
        }
        let prefill_server = RunningServer::start(ServerMode::Prefill, args.clone(), image).await;
        let decode_server = RunningServer::start(ServerMode::Decode, args, image).await;
        let prefill = sidecar(&prefill_server.endpoint, DisaggregationMode::Prefill).await;
        let decode = sidecar(&decode_server.endpoint, DisaggregationMode::Decode).await;
        prefill.start(0).await.unwrap();
        decode.start(1).await.unwrap();

        let mut prefill_request = request(3);
        if image {
            prefill_request =
                with_image(prefill_request, "https://example.invalid/image.png".into());
        }
        prefill_request.token_ids = vec![11, 22, 33, 44, 55].into();
        let prefill_outputs = collect(&prefill, prefill_request.clone()).await;
        assert_eq!(prefill_outputs.len(), 1);
        assert!(prefill_outputs[0].token_ids.is_empty());
        let handoff = prefill_outputs[0]
            .disaggregated_params
            .as_deref()
            .cloned()
            .expect("prefill response should carry an opaque KV handoff");
        assert_eq!(handoff["do_remote_prefill"], true);
        assert!(handoff["remote_engine_id"].is_string());
        assert!(handoff["remote_request_id"].is_string());
        let groups = handoff["remote_block_ids"].as_array().unwrap();
        assert_eq!(groups.len(), 1);
        let blocks = groups[0].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert!(blocks.iter().all(|block| block.as_u64().is_some()));
        // The non-rendezvous sentinel proves the sidecar preserved opaque handoff
        // fields rather than reconstructing only the keys it recognizes.
        assert!(
            handoff["mocker_request_id"].is_string(),
            "sidecar must forward opaque KV-transfer fields verbatim"
        );

        let mut decode_request = prefill_request;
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
        let usage = decode_outputs
            .last()
            .unwrap()
            .completion_usage
            .as_ref()
            .unwrap();
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (5, 3));
        prefill.cleanup().await.unwrap();
        decode.cleanup().await.unwrap();
    }
}

#[path = "../../tests/common/mod.rs"]
mod common;

async fn relays_stored_and_evicted_blocks(grpc: bool) {
    let mut args = fast_engine_args();
    args.num_gpu_blocks = 8;
    args.max_num_seqs = 1;
    let block_size = u32::try_from(args.block_size).unwrap();
    let server = RunningServer::start_with(ServerMode::Aggregated, args, false, grpc).await;
    let engine = sidecar(&server.endpoint, DisaggregationMode::Aggregated).await;
    engine.start(0).await.unwrap();
    let clear = || server.service.publish_all_blocks_cleared();
    common::check_kv_events_with_clear(&engine, block_size, true, grpc.then_some(&clear)).await;
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn sidecar_relays_stored_and_evicted_blocks() {
    relays_stored_and_evicted_blocks(true).await;
}

#[tokio::test]
async fn sidecar_relays_the_zmq_events_of_an_engine_without_the_grpc_stream() {
    relays_stored_and_evicted_blocks(false).await;
}

#[tokio::test]
async fn restarted_sidecar_rebuilds_kv_index_from_engine_snapshot() {
    let args = fast_engine_args();
    let block_size = u32::try_from(args.block_size).unwrap();
    let server = RunningServer::start(ServerMode::Aggregated, args, false).await;
    let engine = sidecar(&server.endpoint, DisaggregationMode::Aggregated).await;
    engine.start(0).await.unwrap();
    let drop_stream = || server.service.drop_kv_event_subscribers();
    common::check_kv_snapshot(&engine, block_size, &drop_stream).await;
}

#[path = "../../tests/common/parity.rs"]
mod parity;

#[tokio::test]
#[ignore = "needs a live vLLM engine; run lib/mocker/servers/parity/run.py"]
async fn parity_with_live_engine() {
    let live = parity::LiveEngine::from_env();
    let engine = sidecar(&live.endpoint, DisaggregationMode::Aggregated).await;
    let config = engine.start(0).await.unwrap();
    let args = MockerConfig::from_value(parity::mocker_engine_args("vllm", &config)).unwrap();
    let llm = config.llm.clone().unwrap();
    let block_size = llm.kv_cache_block_size.unwrap();
    let server = RunningServer::start(ServerMode::Aggregated, args.clone(), false).await;
    let mocker = sidecar(&server.endpoint, DisaggregationMode::Aggregated).await;
    let mocker_config = mocker.start(0).await.unwrap();

    assert_eq!(
        parity::registration(&mocker_config),
        parity::registration(&config)
    );
    parity::assert_same(
        &parity::aggregated(
            &parity::served(&config),
            &engine,
            llm.context_length.unwrap(),
            block_size,
        )
        .await,
        &parity::aggregated(
            &parity::served(&mocker_config),
            &mocker,
            llm.context_length.unwrap(),
            block_size,
        )
        .await,
    );
    for backend in [&engine, &mocker] {
        common::check_kv_events(backend, block_size, false).await;
    }

    // The engine runs a KV connector, so the same process serves a prefill leg.
    let prefill_server = RunningServer::start(ServerMode::Prefill, args, false).await;
    let engine_prefill = sidecar(&live.endpoint, DisaggregationMode::Prefill).await;
    let mocker_prefill = sidecar(&prefill_server.endpoint, DisaggregationMode::Prefill).await;
    let engine_prefill_config = engine_prefill.start(1).await.unwrap();
    let mocker_prefill_config = mocker_prefill.start(1).await.unwrap();
    assert_eq!(
        parity::prefill(&parity::served(&mocker_prefill_config), &mocker_prefill).await,
        parity::prefill(&parity::served(&engine_prefill_config), &engine_prefill).await,
    );
    for backend in [&engine, &mocker, &engine_prefill, &mocker_prefill] {
        backend.cleanup().await.unwrap();
    }
    live.assert_version(dynamo_vllm_mocker::ENGINE_VERSION);
}
