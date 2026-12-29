// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use dynamo_backend_common::{
    BackendError, ErrorType, OutputOptions, SamplingOptions, StopConditions,
    testing::{mock_context, run_conformance},
};
use futures::StreamExt;
use futures::stream::BoxStream;
use tokio::net::TcpListener;
use tokio::sync::Notify;
use tokio_stream::wrappers::TcpListenerStream;
use tonic_v14::{Request, Response, transport::Server};

use super::*;

#[derive(Clone, Default)]
struct Mock {
    healthy: Arc<AtomicBool>,
    health_unimplemented: bool,
    server_info_unavailable: Arc<AtomicBool>,
    server_info_failed: Arc<Notify>,
    server_info_succeeded: Arc<Notify>,
    load_unavailable: Arc<AtomicBool>,
    generate_unavailable: Arc<AtomicBool>,
    model_unavailable_once: Arc<AtomicBool>,
    extra_model: bool,
    generate_error: Option<Status>,
    generate_frame_error: Option<pb::EngineError>,
    generate_request_limit: Option<usize>,
    first_token_text_bytes: usize,
    reported_prompt_tokens: Option<u32>,
    abort: Arc<Mutex<Option<pb::AbortRequest>>>,
    telemetry: bool,
    empty_load: bool,
    missing_used_kv_blocks: bool,
    full_kv_cache: bool,
}

#[async_trait::async_trait]
impl pb::inference_server::Inference for Mock {
    type GenerateStream = BoxStream<'static, Result<pb::GenerateResponse, Status>>;

    async fn generate(
        &self,
        request: Request<pb::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        if self.generate_unavailable.load(Ordering::Relaxed) {
            return Err(Status::unavailable("mock generation is unavailable"));
        }
        if let Some(status) = &self.generate_error {
            return Err(status.clone());
        }
        use pb::generate_response::Event;
        let request = request.into_inner();
        assert_eq!(request.model, "mock");
        assert!(matches!(
            request.input,
            Some(pb::generate_request::Input::TokenIds(_))
        ));
        let request_id = request.request_id;
        if let Some(error) = &self.generate_frame_error {
            let response = pb::GenerateResponse {
                request_id,
                event: Some(Event::Error(error.clone())),
                usage: None,
            };
            return Ok(Response::new(Box::pin(futures::stream::iter([Ok(
                response,
            )]))));
        }
        let first_token_text_bytes = self.first_token_text_bytes;
        let prompt_tokens = self.reported_prompt_tokens.unwrap_or(3);
        let stream = async_stream::stream! {
            yield Ok(pb::GenerateResponse {
                request_id: request_id.clone(),
                event: Some(Event::Token(pb::TokenOutput {
                    output_index: Some(0),
                    tokens: vec![pb::TokenInfo { token_id: 11, ..Default::default() }],
                    text: "x".repeat(first_token_text_bytes),
                })),
                usage: None,
            });
            yield Ok(pb::GenerateResponse {
                request_id,
                event: Some(Event::Finished(pb::GenerationFinished {
                    output_index: Some(0),
                    reason: pb::FinishReason::Length as i32,
                    ..Default::default()
                })),
                usage: Some(pb::Usage { prompt_tokens, completion_tokens: 1, ..Default::default() }),
            });
        };
        Ok(Response::new(Box::pin(stream)))
    }
}

#[async_trait::async_trait]
impl pb::control_server::Control for Mock {
    async fn get_server_info(
        &self,
        _: Request<pb::GetServerInfoRequest>,
    ) -> Result<Response<pb::ServerInfo>, Status> {
        if self.server_info_unavailable.load(Ordering::Relaxed) {
            self.server_info_failed.notify_one();
            return Err(Status::unavailable("mock server is unavailable"));
        }
        self.server_info_succeeded.notify_one();
        Ok(Response::new(pb::ServerInfo {
            engine_role: pb::EngineRole::Aggregated as i32,
            supported_models: if self.extra_model {
                vec!["other".into(), "mock".into()]
            } else {
                vec!["mock".into()]
            },
            capacity: self.telemetry.then_some(pb::DeploymentCapacity {
                kv_block_size: Some(16),
                total_kv_blocks: Some(8),
                ..Default::default()
            }),
            ..Default::default()
        }))
    }

    async fn get_model_info(
        &self,
        request: Request<pb::GetModelInfoRequest>,
    ) -> Result<Response<pb::ModelInfo>, Status> {
        assert_eq!(request.into_inner().model, "mock");
        if self.model_unavailable_once.swap(false, Ordering::Relaxed) {
            return Err(Status::unavailable("model still starting"));
        }
        Ok(Response::new(pb::ModelInfo {
            model_id: "example/mock".into(),
            served_model_name: "mock".into(),
            max_context_length: Some(64),
            supports_token_ids_input: Some(true),
            ..Default::default()
        }))
    }

    async fn get_load(
        &self,
        request: Request<pb::GetLoadRequest>,
    ) -> Result<Response<pb::LoadInfo>, Status> {
        if self.load_unavailable.load(Ordering::Relaxed) {
            return Err(Status::unavailable("mock load is unavailable"));
        }
        if self.empty_load {
            return Ok(Response::new(pb::LoadInfo::default()));
        }
        if !self.telemetry {
            return Err(Status::unimplemented("GetLoad"));
        }
        let include_per_rank = request.into_inner().include_per_rank;
        Ok(Response::new(pb::LoadInfo {
            timestamp_unix_nanos: Some(
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos() as u64,
            ),
            ranks: include_per_rank
                .then_some(pb::RankLoadInfo {
                    data_parallel_rank: Some(0),
                    used_kv_blocks: (!self.missing_used_kv_blocks)
                        .then_some(if self.full_kv_cache { 8 } else { 1 }),
                    total_kv_blocks: Some(8),
                    ..Default::default()
                })
                .into_iter()
                .collect(),
            ..Default::default()
        }))
    }

    async fn health(
        &self,
        _: Request<pb::HealthRequest>,
    ) -> Result<Response<pb::HealthResponse>, Status> {
        if self.health_unimplemented {
            return Err(Status::unimplemented("Health"));
        }
        let state = if self.healthy.load(Ordering::Relaxed) {
            pb::HealthState::Ready
        } else {
            pb::HealthState::NotReady
        };
        Ok(Response::new(pb::HealthResponse {
            state: state as i32,
            ..Default::default()
        }))
    }

    async fn abort(
        &self,
        request: Request<pb::AbortRequest>,
    ) -> Result<Response<pb::AbortResponse>, Status> {
        *self.abort.lock().unwrap() = Some(request.into_inner());
        Ok(Response::new(pb::AbortResponse::default()))
    }

    async fn get_kv_event_sources(
        &self,
        _: Request<pb::GetKvEventSourcesRequest>,
    ) -> Result<Response<pb::GetKvEventSourcesResponse>, Status> {
        Ok(Response::new(pb::GetKvEventSourcesResponse {
            sources: self
                .telemetry
                .then(|| pb::KvEventSource {
                    transport: "grpc".into(),
                    encoding: "protobuf".into(),
                    schema_version: Some(1),
                    data_parallel_rank: Some(0),
                    ..Default::default()
                })
                .into_iter()
                .collect(),
        }))
    }

    type SubscribeKvEventsStream =
        BoxStream<'static, Result<pb::SubscribeKvEventsResponse, Status>>;

    async fn subscribe_kv_events(
        &self,
        request: Request<pb::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        if !self.telemetry {
            return Err(Status::unimplemented("SubscribeKvEvents"));
        }
        let request = request.into_inner();
        assert_eq!(request.data_parallel_ranks, [0]);
        assert!(request.include_snapshot);
        use pb::kv_event::Event;
        let block = pb::KvBlockHash {
            value: vec![42],
            encoding: "bytes".into(),
        };
        let events = [
            Event::BlockStored(pb::BlockStored {
                block_hashes: vec![block.clone()],
                token_ids: vec![7; 16],
                block_size: 16,
                medium: pb::StorageMedium::Gpu as i32,
                ..Default::default()
            }),
            Event::BlockRemoved(pb::BlockRemoved {
                block_hashes: vec![block],
                medium: pb::StorageMedium::Gpu as i32,
                group_idx: 0,
            }),
            Event::AllBlocksCleared(pb::AllBlocksCleared {}),
        ]
        .into_iter()
        .map(|event| pb::KvEvent {
            event: Some(event),
            ..Default::default()
        })
        .collect();
        let response = pb::SubscribeKvEventsResponse {
            event: Some(pb::subscribe_kv_events_response::Event::Batch(
                pb::KvEventBatch {
                    events,
                    ..Default::default()
                },
            )),
        };
        Ok(Response::new(
            futures::stream::once(async { Ok(response) }).boxed(),
        ))
    }

    async fn shutdown(
        &self,
        _: Request<pb::ShutdownRequest>,
    ) -> Result<Response<pb::ShutdownResponse>, Status> {
        Err(Status::unimplemented("Shutdown"))
    }

    async fn load_lora(
        &self,
        _: Request<pb::LoadLoraRequest>,
    ) -> Result<Response<pb::LoadLoraResponse>, Status> {
        Err(Status::unimplemented("LoadLora"))
    }

    async fn unload_lora(
        &self,
        _: Request<pb::UnloadLoraRequest>,
    ) -> Result<Response<pb::UnloadLoraResponse>, Status> {
        Err(Status::unimplemented("UnloadLora"))
    }

    async fn list_loras(
        &self,
        _: Request<pb::ListLorasRequest>,
    ) -> Result<Response<pb::ListLorasResponse>, Status> {
        Err(Status::unimplemented("ListLoras"))
    }
}

async fn serve(mock: Mock) -> GrpcEndpoint {
    let socket = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = socket.local_addr().unwrap().to_string();
    tokio::spawn(async move {
        let control = pb::control_server::ControlServer::new(mock.clone());
        let request_limit = mock.generate_request_limit;
        let inference = pb::inference_server::InferenceServer::new(mock);
        let inference = if let Some(limit) = request_limit {
            inference.max_decoding_message_size(limit)
        } else {
            inference
        };
        Server::builder()
            .add_service(control)
            .add_service(inference)
            .serve_with_incoming(TcpListenerStream::new(socket))
            .await
            .unwrap();
    });
    GrpcEndpoint::parse(&address, "--grpc-endpoint").unwrap()
}

#[tokio::test]
async fn generate_header_error_uses_stream_mapping() {
    let endpoint = serve(Mock {
        generate_error: Some(Status::unknown(
            "protocol error: missing grpc-status trailer",
        )),
        ..Default::default()
    })
    .await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    engine.start(0).await.unwrap();
    let ctx = GenerateContext::new(mock_context(), None);
    let request = PreprocessedRequest::builder()
        .model("mock".to_string())
        .token_ids(vec![1, 2, 3])
        .stop_conditions(StopConditions::default())
        .sampling_options(SamplingOptions::default())
        .output_options(OutputOptions::default())
        .build()
        .unwrap();
    let mut stream = engine.generate(request, ctx).await.unwrap();
    assert_eq!(
        stream.next().await.unwrap().unwrap_err().error_type(),
        dynamo_backend_common::ErrorType::Backend(
            dynamo_backend_common::BackendError::StreamIncomplete
        )
    );
    assert!(stream.next().await.is_none());
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn generate_distinguishes_oversized_response_from_engine_request_limit() {
    let endpoint = serve(Mock {
        generate_request_limit: Some(128),
        first_token_text_bytes: 4096,
        ..Default::default()
    })
    .await;
    let transport = GrpcTransportConfig {
        max_message_size_bytes: NonZeroUsize::new(4096).unwrap(),
        ..Default::default()
    };
    let engine = OpenEngine::new(endpoint, transport);
    engine.start(0).await.unwrap();
    for (token_ids, expected, limit) in [
        (vec![1, 2, 3], BackendError::Unknown, 4096),
        (vec![u32::MAX; 40], BackendError::InvalidArgument, 128),
    ] {
        let request = PreprocessedRequest::builder()
            .model("mock".to_string())
            .token_ids(token_ids)
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .unwrap();
        let ctx = GenerateContext::new(mock_context(), None);
        let mut stream = engine.generate(request, ctx).await.unwrap();
        let error = stream.next().await.unwrap().unwrap_err();
        assert_eq!(error.error_type(), ErrorType::Backend(expected), "{error}");
        assert!(
            error
                .to_string()
                .contains(&format!("the limit is: {limit} bytes")),
            "{error}"
        );
        assert!(stream.next().await.is_none());
    }
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn cancellation_after_first_token_reports_partial_usage() {
    let endpoint = serve(Mock::default()).await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    engine.start(0).await.unwrap();
    let ctx = mock_context();
    let request = PreprocessedRequest::builder()
        .model("mock".to_string())
        .token_ids(vec![1, 2, 3])
        .stop_conditions(StopConditions::default())
        .sampling_options(SamplingOptions::default())
        .output_options(OutputOptions::default())
        .build()
        .unwrap();
    let mut stream = engine
        .generate(request, GenerateContext::new(ctx.clone(), None))
        .await
        .unwrap();
    assert_eq!(stream.next().await.unwrap().unwrap().token_ids, [11]);
    ctx.stop_generating();
    let cancelled = stream.next().await.unwrap().unwrap();
    assert_eq!(
        cancelled.finish_reason,
        Some(dynamo_backend_common::FinishReason::Cancelled)
    );
    let usage = cancelled.completion_usage.unwrap();
    assert_eq!((usage.prompt_tokens, usage.completion_tokens), (3, 1));
    assert!(stream.next().await.is_none());
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn finished_usage_falls_back_to_the_request_prompt_count() {
    for (reported, expected) in [(0, 4), (3, 3)] {
        let endpoint = serve(Mock {
            reported_prompt_tokens: Some(reported),
            ..Default::default()
        })
        .await;
        let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
        engine.start(0).await.unwrap();
        let request = PreprocessedRequest::builder()
            .model("mock".to_string())
            .token_ids(vec![1, 2, 3, 4])
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .unwrap();
        let mut stream = engine
            .generate(request, GenerateContext::new(mock_context(), None))
            .await
            .unwrap();
        assert_eq!(stream.next().await.unwrap().unwrap().token_ids, [11]);
        let finished = stream.next().await.unwrap().unwrap();
        let usage = finished.completion_usage.unwrap();
        assert_eq!(usage.prompt_tokens, expected);
        assert_eq!(usage.completion_tokens, 1);
        assert_eq!(usage.total_tokens, expected + 1);
        assert!(stream.next().await.is_none());
        engine.cleanup().await.unwrap();
    }
}

#[tokio::test]
async fn no_kv_events_conformance() {
    let endpoint = serve(Mock::default()).await;
    run_conformance(|| OpenEngine::new(endpoint.clone(), GrpcTransportConfig::default()))
        .await
        .unwrap();
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    engine.start(0).await.unwrap();
    assert!(engine.kv_event_sources().await.unwrap().is_empty());
    assert!(engine.connected().unwrap().load_ranks.is_empty());
    engine.cleanup().await.unwrap();
}

#[test]
fn stop_completion_preserves_matched_reason() {
    let response = pb::GenerateResponse {
        event: Some(pb::generate_response::Event::Finished(
            pb::GenerationFinished {
                output_index: Some(0),
                reason: pb::FinishReason::Stop as i32,
                stop_match: Some(pb::StopMatch {
                    r#match: Some(pb::stop_match::Match::StopTokenId(18)),
                }),
                ..Default::default()
            },
        )),
        ..Default::default()
    };
    let output = convert::response(response, 0).unwrap().unwrap();
    assert_eq!(
        output.stop_reason,
        Some(dynamo_backend_common::StopReason::Int(18))
    );
    assert!(output.token_ids.is_empty());
}

#[test]
fn in_stream_cancelled_error_keeps_its_cancellation_type() {
    for retryable in [false, true] {
        let response = pb::GenerateResponse {
            event: Some(pb::generate_response::Event::Error(pb::EngineError {
                code: pb::ErrorCode::Cancelled as i32,
                message: "request cancelled".into(),
                retryable,
            })),
            ..Default::default()
        };
        let error = convert::response(response, 3).unwrap_err();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::Cancelled)
        );
    }
}

#[tokio::test]
async fn unsupported_sampling_controls_are_rejected() {
    let endpoint = serve(Mock::default()).await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    engine.start(0).await.unwrap();
    let state = engine.connected().unwrap();
    for (sampling, rejected) in [
        (
            SamplingOptions {
                use_beam_search: Some(true),
                ..Default::default()
            },
            Some("beam search"),
        ),
        (
            SamplingOptions {
                watermarking: Some(true),
                ..Default::default()
            },
            Some("watermarking"),
        ),
        (
            SamplingOptions {
                watermarking: Some(false),
                ..Default::default()
            },
            Some("watermarking"),
        ),
        (
            SamplingOptions {
                logit_bias: Some([(18, -10.0)].into()),
                ..Default::default()
            },
            Some("logit_bias"),
        ),
        (
            SamplingOptions {
                logit_bias: Some(Default::default()),
                ..Default::default()
            },
            None,
        ),
    ] {
        let request = PreprocessedRequest::builder()
            .model("mock".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(StopConditions::default())
            .sampling_options(sampling)
            .output_options(OutputOptions::default())
            .build()
            .unwrap();
        let converted = convert::request(&request, "sampling-controls", state);
        if let Some(field) = rejected {
            assert!(converted.unwrap_err().to_string().contains(field));
        } else {
            assert!(converted.is_ok());
        }
    }
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn unsupported_token_restrictions_are_rejected() {
    use serde_json::json;

    let endpoint = serve(Mock::default()).await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    engine.start(0).await.unwrap();
    let state = engine.connected().unwrap();
    for (field, value, reject) in [
        ("allowed_token_ids", json!([7]), true),
        ("allowed_token_ids", json!([]), true),
        ("logprob_token_ids", json!([7]), true),
        ("logprob_token_ids", json!([]), true),
        ("bad_words_token_ids", json!([[7, 8]]), true),
        ("bad_words_token_ids", json!([]), false),
    ] {
        let request = PreprocessedRequest::builder()
            .model("mock".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .extra_args(Some(json!({"sampling_options": {(field): value}})))
            .build()
            .unwrap();
        let result = convert::request(&request, "token-restrictions", state);
        if reject {
            let error = result.unwrap_err();
            assert_eq!(
                error.error_type(),
                ErrorType::Backend(BackendError::InvalidArgument)
            );
            assert!(error.to_string().contains(field));
        } else {
            assert!(result.is_ok());
        }
    }
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn minimum_tokens_must_fit_effective_budget() {
    let endpoint = serve(Mock::default()).await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    engine.start(0).await.unwrap();
    for (min_tokens, accepted) in [(61, true), (62, false)] {
        let request = PreprocessedRequest::builder()
            .model("mock".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(StopConditions {
                min_tokens: Some(min_tokens),
                max_tokens: Some(64),
                ..Default::default()
            })
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .unwrap();
        let converted = convert::request(&request, "budget", engine.connected().unwrap());
        if accepted {
            let stopping = converted.unwrap().stopping.unwrap();
            assert_eq!(
                (stopping.min_tokens, stopping.max_tokens),
                (Some(61), Some(61))
            );
        } else {
            assert!(
                converted
                    .unwrap_err()
                    .to_string()
                    .contains("effective max_tokens (61)")
            );
        }
    }
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn discovery_selects_configured_model_over_first_advertised() {
    let endpoint = serve(Mock {
        extra_model: true,
        ..Default::default()
    })
    .await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    assert!(
        engine
            .prepare("unknown", None)
            .await
            .unwrap_err()
            .to_string()
            .contains("multiple models")
    );
    engine.prepare("/models/local", Some("mock")).await.unwrap();
    assert_eq!(
        engine.start(0).await.unwrap().served_model_name.as_deref(),
        Some("mock")
    );
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn discovery_rejects_unadvertised_served_name_without_fallback() {
    for extra_model in [false, true] {
        let endpoint = serve(Mock {
            extra_model,
            ..Default::default()
        })
        .await;
        let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
        let error = engine.prepare("mock", Some("unknown")).await.unwrap_err();
        assert_eq!(
            error.error_type(),
            dynamo_backend_common::ErrorType::Backend(
                dynamo_backend_common::BackendError::InvalidArgument
            )
        );
        assert!(error.to_string().contains("unknown"));
    }
}

#[tokio::test]
async fn model_discovery_retries_unavailable() {
    let endpoint = serve(Mock {
        model_unavailable_once: Arc::new(AtomicBool::new(true)),
        ..Default::default()
    })
    .await;
    let transport = GrpcTransportConfig {
        retry_interval: Duration::from_millis(10),
        startup_deadline: Duration::from_secs(3),
        ..Default::default()
    };
    let engine = OpenEngine::new(endpoint, transport);
    assert_eq!(
        engine.start(0).await.unwrap().served_model_name.as_deref(),
        Some("mock")
    );
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn server_info_probes_detect_engine_loss_without_health_or_load() {
    let mock = Mock {
        health_unimplemented: true,
        ..Default::default()
    };
    let endpoint = serve(mock.clone()).await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    engine.start(0).await.unwrap();
    assert!(engine.readiness().is_none());
    assert!(engine.connected().unwrap().load_ranks.is_empty());
    assert!(!engine.lost.is_cancelled());
    mock.server_info_unavailable.store(true, Ordering::Relaxed);
    let error = timeout(Duration::from_secs(35), engine.engine_lost())
        .await
        .expect("fallback probe detects engine loss");
    assert!(error.to_string().contains("liveness check failed"));
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn server_info_is_probed_when_get_load_returns_no_ranks() {
    let mock = Mock {
        health_unimplemented: true,
        empty_load: true,
        ..Default::default()
    };
    let endpoint = serve(mock.clone()).await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    engine.start(0).await.unwrap();
    assert!(engine.readiness().is_none());
    assert!(engine.connected().unwrap().load_ranks.is_empty());
    mock.server_info_unavailable.store(true, Ordering::Relaxed);
    timeout(Duration::from_secs(5), mock.server_info_failed.notified())
        .await
        .expect("GetServerInfo probe runs without load ranks");
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn discovery_accepts_load_with_unknown_kv_usage() {
    let endpoint = serve(Mock {
        telemetry: true,
        missing_used_kv_blocks: true,
        ..Default::default()
    })
    .await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    let config = engine.start(0).await.unwrap();
    assert_eq!(config.llm.unwrap().total_kv_blocks, Some(8));
    assert!(engine.connected().unwrap().load_ranks.is_empty());
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn server_info_is_probed_with_load_ranks_but_no_publishers() {
    let mock = Mock {
        health_unimplemented: true,
        telemetry: true,
        ..Default::default()
    };
    let endpoint = serve(mock.clone()).await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    engine.start(0).await.unwrap();
    assert_eq!(engine.connected().unwrap().load_ranks, [0]);
    assert!(engine.readiness().is_none());
    // The worker does not call the publisher-ready callbacks when KV routing is disabled.
    mock.server_info_unavailable.store(true, Ordering::Relaxed);
    timeout(Duration::from_secs(5), mock.server_info_failed.notified())
        .await
        .expect("GetServerInfo probe runs without snapshot publishing");
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn stale_load_withdraws_worker_with_ready_health() {
    assert_stale_load_withdraws_worker(false).await;
}

#[tokio::test]
async fn stale_load_withdraws_worker_without_health() {
    assert_stale_load_withdraws_worker(true).await;
}

async fn assert_stale_load_withdraws_worker(health_unimplemented: bool) {
    use dynamo_backend_common::SnapshotPublisher;
    use dynamo_backend_common::metrics::{ComponentGauges, EngineMetrics, TestHierarchy};

    let mock = Mock {
        health_unimplemented,
        healthy: Arc::new(AtomicBool::new(true)),
        telemetry: true,
        full_kv_cache: true,
        ..Default::default()
    };
    let endpoint = serve(mock.clone()).await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    engine.start(0).await.unwrap();
    mock.server_info_succeeded.notified().await;
    let ready = engine.readiness();
    assert_eq!(
        ready.as_ref().map(|ready| *ready.borrow()),
        (!health_unimplemented).then_some(true)
    );

    let bindings = telemetry::metrics(&engine, engine.connected().unwrap()).unwrap();
    let metrics = EngineMetrics::from_hierarchy(TestHierarchy::new());
    let gauges = ComponentGauges::new(&metrics, &bindings.dp_ranks).unwrap();
    bindings.on_publisher_ready.unwrap()(Arc::new(SnapshotPublisher::new(
        Arc::new(gauges),
        Default::default(),
    )))
    .unwrap();
    let registry = metrics.hierarchy().get_metrics_registry();
    let full_cache_is_published = || {
        registry
            .prometheus_expfmt_combined()
            .unwrap()
            .lines()
            .any(|line| {
                line.starts_with("dynamo_component_gpu_cache_usage_percent{")
                    && line
                        .split_whitespace()
                        .last()
                        .and_then(|value| value.parse::<f32>().ok())
                        == Some(1.0)
            })
    };
    timeout(Duration::from_secs(5), async {
        while !full_cache_is_published() {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("full KV cache usage is published");
    mock.load_unavailable.store(true, Ordering::Relaxed);
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(20)).await;
    tokio::time::resume();
    if health_unimplemented {
        for _ in 0..2 {
            timeout(
                Duration::from_secs(5),
                mock.server_info_succeeded.notified(),
            )
            .await
            .expect("GetServerInfo stays healthy");
        }
    }
    assert!(!engine.lost.is_cancelled());
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(11)).await;
    tokio::time::resume();
    timeout(Duration::from_secs(5), engine.engine_lost())
        .await
        .expect("stale load withdraws the worker");
    assert_eq!(
        ready.as_ref().map(|ready| *ready.borrow()),
        (!health_unimplemented).then_some(true)
    );
    assert!(
        full_cache_is_published(),
        "the poller did not publish a zero snapshot"
    );
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn successful_load_and_generation_prevent_false_liveness_withdrawal() {
    async fn elapse(seconds: u64) {
        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(seconds)).await;
        tokio::time::resume();
    }

    async fn generate(engine: &OpenEngine) {
        let request = PreprocessedRequest::builder()
            .model("mock".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .unwrap();
        let mut stream = engine
            .generate(request, GenerateContext::new(mock_context(), None))
            .await
            .unwrap();
        assert_eq!(
            timeout(Duration::from_secs(5), stream.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap()
                .token_ids,
            [11]
        );
    }

    let mock = Mock {
        health_unimplemented: true,
        telemetry: true,
        ..Default::default()
    };
    let endpoint = serve(mock.clone()).await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    engine.start(0).await.unwrap();
    let failed_probe = || async {
        timeout(Duration::from_secs(5), mock.server_info_failed.notified())
            .await
            .expect("GetServerInfo outage is observed");
    };
    mock.server_info_unavailable.store(true, Ordering::Relaxed);
    elapse(20).await;
    failed_probe().await;
    failed_probe().await;
    elapse(11).await;
    failed_probe().await;
    assert!(
        !engine.lost.is_cancelled(),
        "GetLoad alone keeps the worker alive"
    );
    generate(&engine).await;

    mock.load_unavailable.store(true, Ordering::Relaxed);
    for _ in 0..2 {
        elapse(20).await;
        generate(&engine).await;
        assert!(
            !engine.lost.is_cancelled(),
            "Generate alone keeps the worker alive"
        );
    }

    mock.generate_unavailable.store(true, Ordering::Relaxed);
    elapse(28).await;
    failed_probe().await;
    assert!(!engine.lost.is_cancelled());
    elapse(3).await;
    timeout(Duration::from_secs(5), engine.engine_lost())
        .await
        .expect("everything unavailable for the recovery window marks the worker lost");
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn failing_generate_frames_do_not_keep_the_worker_alive() {
    let mock = Mock {
        health_unimplemented: true,
        telemetry: true,
        generate_frame_error: Some(pb::EngineError {
            code: pb::ErrorCode::Unspecified as i32,
            message: "mock retryable engine error".into(),
            retryable: true,
        }),
        ..Default::default()
    };
    let endpoint = serve(mock.clone()).await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    engine.start(0).await.unwrap();
    assert!(engine.readiness().is_none());
    mock.server_info_unavailable.store(true, Ordering::Relaxed);
    mock.load_unavailable.store(true, Ordering::Relaxed);

    let request = PreprocessedRequest::builder()
        .model("mock".to_string())
        .token_ids(vec![1, 2, 3])
        .stop_conditions(StopConditions::default())
        .sampling_options(SamplingOptions::default())
        .output_options(OutputOptions::default())
        .build()
        .unwrap();
    for _ in 0..3 {
        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(8)).await;
        tokio::time::resume();
        let mut stream = engine
            .generate(request.clone(), GenerateContext::new(mock_context(), None))
            .await
            .unwrap();
        let error = timeout(Duration::from_secs(2), stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::CannotConnect)
        );
        assert!(error.to_string().contains("mock retryable engine error"));
        assert!(!engine.lost.is_cancelled());
    }

    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(7)).await;
    tokio::time::resume();
    let error = timeout(Duration::from_secs(2), engine.engine_lost())
        .await
        .expect("error frames must not extend the outage deadline");
    assert!(error.to_string().contains("liveness check failed"));
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn health_load_kv_discovery_and_abort() {
    let mock = Mock {
        telemetry: true,
        ..Default::default()
    };
    let endpoint = serve(mock.clone()).await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    let config = engine.start(0).await.unwrap();
    assert_eq!(config.llm.unwrap().total_kv_blocks, Some(8));
    assert_eq!(engine.connected().unwrap().load_ranks, [0]);
    let sources = engine.kv_event_sources().await.unwrap();
    assert!(matches!(
        sources.as_slice(),
        [KvEventSource::Push { dp_rank: 0, .. }]
    ));
    let mut ready = engine.readiness().unwrap();
    assert!(!*ready.borrow_and_update());
    mock.healthy.store(true, Ordering::Relaxed);
    timeout(Duration::from_secs(3), ready.wait_for(|ready| *ready))
        .await
        .unwrap()
        .unwrap();
    let context = mock_context();
    engine.abort(context.clone()).await;
    assert_eq!(
        mock.abort.lock().unwrap().as_ref().unwrap().target,
        Some(pb::abort_request::Target::RequestId(
            context.id().to_owned()
        ))
    );
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn multi_model_server_does_not_expose_rank_only_kv_sources() {
    let endpoint = serve(Mock {
        extra_model: true,
        telemetry: true,
        ..Default::default()
    })
    .await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    engine.prepare("mock", None).await.unwrap();
    let config = engine.start(0).await.unwrap();
    assert_eq!(config.served_model_name.as_deref(), Some("mock"));
    assert_eq!(config.llm.unwrap().kv_cache_block_size, Some(16));
    assert_eq!(engine.connected().unwrap().load_ranks, [0]);
    assert!(engine.kv_event_sources().await.unwrap().is_empty());
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn kv_subscription_decodes_store_remove_and_clear() {
    use dynamo_kv_events::event::KvCacheEventData;

    let endpoint = serve(Mock {
        telemetry: true,
        ..Default::default()
    })
    .await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    engine.start(0).await.unwrap();
    let mut events = Vec::new();
    telemetry::watch_kv(engine.connected().unwrap().pool.clone(), 0, 16, |batch| {
        events.extend(batch);
        Ok(())
    })
    .await
    .unwrap();
    assert_eq!(
        events
            .iter()
            .map(|event| event.event_id)
            .collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    let KvCacheEventData::Stored(stored) = &events[0].data else {
        panic!("missing store")
    };
    let KvCacheEventData::Removed(removed) = &events[1].data else {
        panic!("missing remove")
    };
    assert_eq!(stored.blocks[0].block_hash, removed.block_hashes[0]);
    assert_eq!(events[2].data, KvCacheEventData::Cleared);
    assert_eq!(events[3].data, KvCacheEventData::Cleared);
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn kv_subscription_does_not_advance_past_rejected_batch() {
    use dynamo_kv_events::event::KvCacheEventData;

    let endpoint = serve(Mock {
        telemetry: true,
        ..Default::default()
    })
    .await;
    let engine = OpenEngine::new(endpoint, GrpcTransportConfig::default());
    engine.start(0).await.unwrap();
    let mut attempts = Vec::new();
    let error = telemetry::watch_kv(engine.connected().unwrap().pool.clone(), 0, 16, |batch| {
        attempts.push(batch);
        if attempts.len() == 1 {
            Err(engine_shutdown("mock rejected batch"))
        } else {
            Ok(())
        }
    })
    .await
    .unwrap_err();
    assert!(error.to_string().contains("mock rejected batch"));
    assert_eq!(attempts.len(), 2);
    let [reset] = attempts[1].as_slice() else {
        panic!("expected one final reset");
    };
    assert_eq!(reset.event_id, 0);
    assert_eq!(reset.data, KvCacheEventData::Cleared);
    engine.cleanup().await.unwrap();
}

#[tokio::test]
#[ignore = "requires a live OpenEngine endpoint"]
async fn live_conformance() {
    let address = std::env::var("DYN_OPENENGINE_TEST_ENDPOINT").unwrap();
    let endpoint = GrpcEndpoint::parse(&address, "DYN_OPENENGINE_TEST_ENDPOINT").unwrap();
    run_conformance(|| OpenEngine::new(endpoint.clone(), GrpcTransportConfig::default()))
        .await
        .unwrap();
}
