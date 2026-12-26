// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use prost_types_v14 as prost_types;
use tonic_v14 as tonic;

use super::request::*;
use super::*;
use futures::StreamExt;
use pb::kv_cache_parameters::KvTransferParamsEncoding::KvTransferParams;
use prost_types::Struct;
use std::collections::BTreeMap;

/// Engine arguments with ample capacity and instant simulated timing, for
/// tests that need requests to be admitted and run to completion quickly.
fn admitting_args() -> MockerConfig {
    MockerConfig::from_value(serde_json::json!({
        "engine": {
            "block_size": 4,
            "enable_prefix_caching": false,
            "num_gpu_blocks": 4096,
            "max_num_seqs": 64,
            "max_num_batched_tokens": 1024,
            "speedup_ratio": 0.0
        }
    }))
    .unwrap()
}

fn request(id: &str) -> pb::GenerateRequest {
    pb::GenerateRequest {
        request_id: id.to_string(),
        prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
            ids: vec![1, 2, 3],
        })),
        stopping: Some(pb::StoppingCriteria {
            max_new_tokens: 2,
            ..Default::default()
        }),
        response: Some(pb::ResponseOptions {
            prompt_logprobs: true,
            output_text: Some(true),
            output_token_ids: true,
            output_logprobs: true,
            output_candidates: Some(pb::CandidateTokens {
                select: Some(pb::candidate_tokens::Select::TopN(2)),
            }),
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[test]
fn lora_requests_are_rejected() {
    let mut request = request("lora");
    request.lora_name = "adapter".to_string();
    let error = PreparedRequest::new(request, &MockerServerConfig::default(), 4, None).unwrap_err();
    assert_eq!(error.code(), tonic::Code::Unimplemented);
}

#[test]
fn preparation_is_deterministic() {
    let config = MockerServerConfig::default();
    let first = PreparedRequest::new(request("stable"), &config, 4, None).unwrap();
    let second = PreparedRequest::new(request("stable"), &config, 4, None).unwrap();
    assert_eq!(first.uuid, second.uuid);
    assert_eq!(first.output_token(0), second.output_token(0));
    assert_eq!(first.output_token(1), second.output_token(1));
    assert_eq!(
        first.direct_request().output_token_ids,
        second.direct_request().output_token_ids
    );
}

#[test]
fn generation_output_limit_is_one_million_tokens() {
    let config = MockerServerConfig::default();
    for max_model_len in [None, Some(1_000_003)] {
        for max_new_tokens in [32_769, 1_000_000] {
            let mut req = request("large-output");
            req.stopping.as_mut().unwrap().max_new_tokens = max_new_tokens;
            let prepared = PreparedRequest::new(req, &config, 4, max_model_len).unwrap();
            assert_eq!(prepared.max_output_tokens, max_new_tokens as usize);
        }

        let mut oversized = request("too-many-tokens");
        oversized.stopping.as_mut().unwrap().max_new_tokens = 1_000_001;
        let error = PreparedRequest::new(oversized, &config, 4, max_model_len).unwrap_err();
        assert_eq!(error.code(), tonic::Code::InvalidArgument);
        assert!(
            error
                .message()
                .contains("max_new_tokens must not exceed 1000000")
        );
    }
}

#[test]
fn image_sources_are_opaque_but_require_payloads() {
    use pb::media_item::Source;

    let features = pb::PreprocessedMediaFeatures {
        kwargs: Some(vec![0xc1]), // Deliberately opaque, not valid MessagePack.
        identifier: "image-1".to_string(),
        length: 1,
        ..Default::default()
    };
    let cases = [
        (
            "url",
            Some(Source::Url("https://example.invalid/image.png".into())),
            true,
        ),
        (
            "data URI",
            Some(Source::DataUri("data:image/png;base64,b3BhcXVl".into())),
            true,
        ),
        ("bytes", Some(Source::RawBytes(vec![1, 2, 3])), true),
        ("features", Some(Source::Features(features.clone())), true),
        ("missing source", None, false),
        ("empty URL", Some(Source::Url(String::new())), false),
        (
            "empty data URI",
            Some(Source::DataUri(String::new())),
            false,
        ),
        ("empty bytes", Some(Source::RawBytes(Vec::new())), false),
        (
            "missing kwargs",
            Some(Source::Features(pb::PreprocessedMediaFeatures {
                kwargs: None,
                ..features.clone()
            })),
            false,
        ),
        (
            "empty kwargs",
            Some(Source::Features(pb::PreprocessedMediaFeatures {
                kwargs: Some(Vec::new()),
                ..features.clone()
            })),
            false,
        ),
        (
            "missing identifier",
            Some(Source::Features(pb::PreprocessedMediaFeatures {
                identifier: String::new(),
                ..features.clone()
            })),
            false,
        ),
        (
            "missing length",
            Some(Source::Features(pb::PreprocessedMediaFeatures {
                length: 0,
                ..features
            })),
            false,
        ),
    ];
    let config = MockerServerConfig {
        supports_multimodal: true,
        ..Default::default()
    };
    let text = PreparedRequest::new(request("image"), &config, 4, None).unwrap();
    for (name, source, valid) in cases {
        let mut req = request("image");
        req.media.push(pb::MediaItem {
            modality: pb::Modality::Image as i32,
            source,
            ..Default::default()
        });
        let result = PreparedRequest::new(req, &config, 4, None);
        if valid {
            let prepared = result.unwrap();
            assert_eq!(
                prepared.direct_request().tokens,
                text.direct_request().tokens,
                "{name}"
            );
            assert_eq!(prepared.output_token(0), text.output_token(0), "{name}");
        } else {
            assert_eq!(
                result.unwrap_err().code(),
                tonic::Code::InvalidArgument,
                "{name}"
            );
        }
    }
}

#[test]
fn non_image_modalities_are_rejected() {
    let config = MockerServerConfig {
        supports_multimodal: true,
        ..Default::default()
    };
    for modality in [
        pb::Modality::Audio as i32,
        pb::Modality::Video as i32,
        pb::Modality::Unspecified as i32,
        99,
    ] {
        let mut req = request("non-image");
        req.media.push(pb::MediaItem {
            modality,
            source: Some(pb::media_item::Source::RawBytes(vec![1, 2, 3])),
            ..Default::default()
        });
        let error = PreparedRequest::new(req, &config, 4, None).unwrap_err();
        assert_eq!(error.code(), tonic::Code::InvalidArgument, "{modality}");
    }
}

#[test]
fn image_requests_require_multimodal_support() {
    let mut req = request("image");
    req.media.push(pb::MediaItem {
        modality: pb::Modality::Image as i32,
        source: Some(pb::media_item::Source::RawBytes(vec![1, 2, 3])),
        ..Default::default()
    });
    let error = PreparedRequest::new(req, &MockerServerConfig::default(), 4, None).unwrap_err();
    assert_eq!(error.code(), tonic::Code::Unimplemented);
}

#[tokio::test]
async fn model_discovery_reports_configured_multimodal_support() {
    for supports_multimodal in [false, true] {
        let service = VllmMockerService::new(
            MockerServerConfig {
                supports_multimodal,
                ..Default::default()
            },
            admitting_args(),
        )
        .unwrap();
        let model = pb::control_server::Control::get_model_info(
            &service,
            Request::new(pb::GetModelInfoRequest::default()),
        )
        .await
        .unwrap()
        .into_inner();
        assert_eq!(model.supports_multimodal, supports_multimodal);
    }
}

#[test]
fn minimum_tokens_must_not_exceed_the_effective_maximum() {
    let config = MockerServerConfig::default();
    let mut contradictory = request("contradictory-stopping");
    let stopping = contradictory.stopping.as_mut().unwrap();
    stopping.max_new_tokens = 1;
    stopping.min_new_tokens = 2;
    let error = PreparedRequest::new(contradictory, &config, 4, None).unwrap_err();
    assert_eq!(error.code(), tonic::Code::InvalidArgument);

    let mut default_boundary = request("default-boundary");
    let stopping = default_boundary.stopping.as_mut().unwrap();
    stopping.max_new_tokens = 0;
    stopping.min_new_tokens = DEFAULT_MAX_NEW_TOKENS;
    let prepared = PreparedRequest::new(default_boundary, &config, 4, None).unwrap();
    assert_eq!(prepared.max_output_tokens, DEFAULT_MAX_NEW_TOKENS as usize);

    let mut above_default = request("above-default");
    let stopping = above_default.stopping.as_mut().unwrap();
    stopping.max_new_tokens = 0;
    stopping.min_new_tokens = DEFAULT_MAX_NEW_TOKENS + 1;
    let error = PreparedRequest::new(above_default, &config, 4, None).unwrap_err();
    assert_eq!(error.code(), tonic::Code::InvalidArgument);
}

#[tokio::test]
async fn context_limit_finishes_by_length_before_a_planned_stop() {
    let config = MockerServerConfig::default();
    let mut req = request("context-window");
    req.prompt = Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
        ids: vec![1, 2, 3, 4],
    }));
    req.stopping.as_mut().unwrap().max_new_tokens = 10;
    let baseline = PreparedRequest::new(req.clone(), &config, 4, None).unwrap();
    let tokens: Vec<_> = (0..5)
        .map(|position| baseline.output_token(position))
        .collect();
    assert!(!tokens[..4].contains(&tokens[4]));
    req.stopping.as_mut().unwrap().stop_token_ids = vec![tokens[4]];

    let prepared = PreparedRequest::new(req.clone(), &config, 4, None).unwrap();
    let shortened = prepared.sequence_output(&tokens[..4], 4, true, None);
    let finish = shortened.finish_info.unwrap();
    assert_eq!(
        finish.finish_reason,
        pb::finish_info::FinishReason::Length as i32
    );
    assert!(finish.stop_reason.is_none());
    // An unknown cache count stays unknown; a measured zero stays zero.
    assert_eq!(finish.num_cached_tokens, None);
    let measured = prepared.sequence_output(&tokens[..4], 4, true, Some(0));
    assert_eq!(measured.finish_info.unwrap().num_cached_tokens, Some(0));
    let aborted = prepared.aborted_output(&[], None);
    assert_eq!(aborted.finish_info.unwrap().num_cached_tokens, None);

    let mut args = admitting_args();
    args.max_model_len = Some(8);
    let service = VllmMockerService::new(config, args).unwrap();
    let mut stream =
        pb::inference_server::Inference::generate_stream(&service, Request::new(req.clone()))
            .await
            .unwrap()
            .into_inner();
    let mut emitted = Vec::new();
    let mut finishes = Vec::new();
    while let Some(response) = stream.next().await {
        if let Some(output) = response.unwrap().outputs {
            emitted.extend(output.token_ids);
            finishes.extend(output.finish_info);
        }
    }
    assert_eq!(emitted, tokens[..4]);
    assert_eq!(finishes.len(), 1);
    assert_eq!(finishes[0].num_output_tokens, 4);
    assert_eq!(
        finishes[0].finish_reason,
        pb::finish_info::FinishReason::Length as i32
    );
    assert!(finishes[0].stop_reason.is_none());

    req.stopping.as_mut().unwrap().min_new_tokens = 6;
    let error = pb::inference_server::Inference::generate(&service, Request::new(req))
        .await
        .unwrap_err();
    assert_eq!(error.code(), tonic::Code::InvalidArgument);
    assert!(error.message().contains("effective max_new_tokens (4)"));
}

#[test]
fn role_validation_rejects_missing_ambiguous_or_malformed_handoffs() {
    let prefill_config = MockerServerConfig {
        mode: ServerMode::Prefill,
        ..Default::default()
    };
    let error = PreparedRequest::new(request("missing"), &prefill_config, 4, None).unwrap_err();
    assert_eq!(error.code(), tonic::Code::FailedPrecondition);

    let mut ambiguous = request("ambiguous");
    ambiguous.kv = Some(pb::KvCacheParameters {
        kv_transfer_params_encoding: Some(KvTransferParams(Struct {
            fields: BTreeMap::from([
                ("do_remote_decode".to_string(), bool_value(true)),
                ("do_remote_prefill".to_string(), bool_value(true)),
            ]),
        })),
        ..Default::default()
    });
    let error = PreparedRequest::new(ambiguous, &prefill_config, 4, None).unwrap_err();
    assert_eq!(error.code(), tonic::Code::InvalidArgument);

    for field in DECODE_RENDEZVOUS_FIELDS {
        let mut contradictory = request(field);
        contradictory.kv = Some(pb::KvCacheParameters {
            kv_transfer_params_encoding: Some(KvTransferParams(Struct {
                fields: BTreeMap::from([
                    ("do_remote_decode".to_string(), bool_value(true)),
                    (field.to_string(), number_value(1.0)),
                ]),
            })),
            ..Default::default()
        });
        let error = PreparedRequest::new(contradictory, &prefill_config, 4, None).unwrap_err();
        assert_eq!(error.code(), tonic::Code::InvalidArgument, "field: {field}");
    }

    let mut malformed = request("malformed");
    malformed.kv = Some(pb::KvCacheParameters {
        kv_transfer_params_encoding: Some(KvTransferParams(Struct {
            fields: BTreeMap::from([
                ("do_remote_prefill".to_string(), bool_value(true)),
                ("remote_engine_id".to_string(), number_value(1.0)),
            ]),
        })),
        ..Default::default()
    });
    let decode_config = MockerServerConfig {
        mode: ServerMode::Decode,
        ..Default::default()
    };
    let error = PreparedRequest::new(malformed, &decode_config, 4, None).unwrap_err();
    assert_eq!(error.code(), tonic::Code::InvalidArgument);
}

#[test]
fn text_prompts_fail_with_an_actionable_status() {
    let mut request = request("text");
    request.prompt = Some(pb::generate_request::Prompt::Text("hello".to_string()));
    let error = PreparedRequest::new(request, &MockerServerConfig::default(), 4, None).unwrap_err();
    assert_eq!(error.code(), tonic::Code::Unimplemented);
    assert!(error.message().contains("token_ids"));
}

#[tokio::test]
async fn service_rejects_non_vllm_or_multi_rank_engines() {
    let mut sglang = MockerConfig::from_value(serde_json::json!({
        "engine": {
            "backend": EngineType::Sglang
        }
    }))
    .unwrap();
    // Service-specific errors must take priority over general validation.
    sglang.num_gpu_blocks = 0;
    assert!(
        VllmMockerService::new(MockerServerConfig::default(), sglang)
            .err()
            .unwrap()
            .to_string()
            .contains("engine_type")
    );

    let mut multi_rank = MockerConfig::from_value(serde_json::json!({"dp_size":2})).unwrap();
    multi_rank.num_gpu_blocks = 0;
    assert!(
        VllmMockerService::new(MockerServerConfig::default(), multi_rank)
            .err()
            .unwrap()
            .to_string()
            .contains("dp_size")
    );

    let mut disaggregated = MockerConfig::from_value(serde_json::json!({
        "engine": {
            "worker_type": WorkerType::Prefill
        }
    }))
    .unwrap();
    disaggregated.num_gpu_blocks = 0;
    assert!(
        VllmMockerService::new(MockerServerConfig::default(), disaggregated)
            .err()
            .unwrap()
            .to_string()
            .contains("worker_type")
    );

    let disabled = MockerServerConfig {
        max_concurrent_requests: 0,
        ..Default::default()
    };
    assert!(
        VllmMockerService::new(disabled, MockerConfig::default())
            .err()
            .unwrap()
            .to_string()
            .contains("max_concurrent_requests")
    );

    let mut invalid = admitting_args();
    invalid.num_gpu_blocks = 0;
    assert!(
        VllmMockerService::new(MockerServerConfig::default(), invalid)
            .err()
            .unwrap()
            .to_string()
            .contains("num_gpu_blocks")
    );
}

/// Regression: a mocker without RL capabilities could classify an unsupported
/// RPC as a caller or runtime-state error, causing clients to mis-handle
/// capability absence; this test catches it at the Control RPC boundary.
#[tokio::test]
async fn unsupported_rl_control_reports_unimplemented() {
    let service = VllmMockerService::new(MockerServerConfig::default(), admitting_args()).unwrap();
    let server_info = pb::control_server::Control::get_server_info(
        &service,
        Request::new(pb::GetServerInfoRequest {}),
    )
    .await
    .unwrap()
    .into_inner();
    assert!(server_info.rl_capabilities.is_none());

    let error = pb::control_server::Control::pause_generation(
        &service,
        Request::new(pb::PauseGenerationRequest {
            mode: pb::PauseMode::Keep as i32,
            clear_cache: Some(false),
        }),
    )
    .await
    .unwrap_err();
    assert_eq!(error.code(), tonic::Code::Unimplemented);
}

#[tokio::test]
async fn unary_generate_maps_capacity_rejection_to_resource_exhausted() {
    let args = MockerConfig::from_value(serde_json::json!({
        "engine": {
            "block_size": 4,
            "enable_prefix_caching": false,
            "num_gpu_blocks": 1,
            "max_num_seqs": 8,
            "max_num_batched_tokens": 64,
            "speedup_ratio": 0.0
        }
    }))
    .unwrap();
    let service = VllmMockerService::new(MockerServerConfig::default(), args).unwrap();
    let mut oversized = request("oversized");
    oversized.prompt = Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
        ids: vec![1, 2, 3, 4, 5],
    }));

    let error = pb::inference_server::Inference::generate(&service, Request::new(oversized))
        .await
        .unwrap_err();
    assert_eq!(error.code(), tonic::Code::ResourceExhausted);
}

#[tokio::test]
async fn concurrent_request_limit_rejects_a_stalled_stream() {
    let args = MockerConfig::from_value(serde_json::json!({
        "engine": {
            "block_size": 4,
            "enable_prefix_caching": false,
            "num_gpu_blocks": 128,
            "max_num_seqs": 1,
            "speedup_ratio": 0.01
        }
    }))
    .unwrap();
    let service = VllmMockerService::new(
        MockerServerConfig {
            max_concurrent_requests: 2,
            ..Default::default()
        },
        args,
    )
    .unwrap();
    let mut first_request = request("stalled");
    first_request.stopping.as_mut().unwrap().max_new_tokens = 100;
    let first =
        pb::inference_server::Inference::generate_stream(&service, Request::new(first_request))
            .await
            .unwrap();

    let mut queued_request = request("queued");
    queued_request.stopping.as_mut().unwrap().max_new_tokens = 100;
    let queued =
        pb::inference_server::Inference::generate_stream(&service, Request::new(queued_request))
            .await
            .unwrap();

    let error = match pb::inference_server::Inference::generate_stream(
        &service,
        Request::new(request("rejected")),
    )
    .await
    {
        Ok(_) => panic!("third request unexpectedly exceeded the concurrency limit"),
        Err(error) => error,
    };
    assert_eq!(error.code(), tonic::Code::ResourceExhausted);
    drop(queued);
    drop(first);
}

#[tokio::test]
async fn abort_finishes_the_stream_without_a_transport_error() {
    let mut args = admitting_args();
    args.speedup_ratio = 0.01;
    let service = VllmMockerService::new(MockerServerConfig::default(), args).unwrap();
    let mut input = request("aborted");
    input.stopping.as_mut().unwrap().max_new_tokens = 100;
    let mut stream =
        pb::inference_server::Inference::generate_stream(&service, Request::new(input))
            .await
            .unwrap()
            .into_inner();
    assert!(stream.next().await.unwrap().unwrap().prompt_info.is_some());

    pb::control_server::Control::abort(
        &service,
        Request::new(pb::AbortRequest {
            request_ids: vec!["aborted".to_string()],
        }),
    )
    .await
    .unwrap();

    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        let mut generated = 0;
        let finish = loop {
            let output = stream.next().await.unwrap().unwrap().outputs.unwrap();
            generated += output.num_tokens;
            if let Some(finish) = output.finish_info {
                assert!(output.token_ids.is_empty());
                break finish;
            }
        };
        assert_eq!(
            finish.finish_reason,
            pb::finish_info::FinishReason::Aborted as i32
        );
        assert_eq!(finish.num_output_tokens, generated);
        assert!(finish.kv_transfer_params.is_none());
        assert!(stream.next().await.is_none());
    })
    .await
    .unwrap();
    assert_eq!(service.active_request_count(), 0);
}

#[test]
fn decode_rejects_incomplete_or_flat_handoffs() {
    let prefill_config = MockerServerConfig {
        mode: ServerMode::Prefill,
        ..Default::default()
    };
    let mut prefill_request = request("sentinel-source");
    prefill_request.kv = Some(pb::KvCacheParameters {
        kv_transfer_params_encoding: Some(KvTransferParams(Struct {
            fields: BTreeMap::from([("do_remote_decode".to_string(), bool_value(true))]),
        })),
        ..Default::default()
    });
    let prepared = PreparedRequest::new(prefill_request, &prefill_config, 4, None).unwrap();
    let decode_config = MockerServerConfig {
        mode: ServerMode::Decode,
        ..Default::default()
    };
    for field in [
        HANDOFF_SENTINEL_FIELD,
        "remote_request_id",
        "remote_block_ids",
    ] {
        let mut handoff = prepared.handoff(None);
        if field == "remote_block_ids" {
            handoff.fields.insert(
                field.to_string(),
                prost_types::Value {
                    kind: Some(prost_types::value::Kind::ListValue(
                        prost_types::ListValue {
                            values: vec![number_value(0.0)],
                        },
                    )),
                },
            );
        } else {
            assert!(handoff.fields.remove(field).is_some());
        }
        let mut decode_request = request("malformed-handoff");
        decode_request.kv = Some(pb::KvCacheParameters {
            kv_transfer_params_encoding: Some(KvTransferParams(handoff)),
            ..Default::default()
        });
        let error = PreparedRequest::new(decode_request, &decode_config, 4, None).unwrap_err();
        assert_eq!(error.code(), tonic::Code::InvalidArgument);
        assert!(error.message().contains(field), "{error}");
    }
}

#[tokio::test]
async fn unary_generate_accumulates_output_and_terminal_metadata() {
    let service = VllmMockerService::new(MockerServerConfig::default(), admitting_args()).unwrap();

    let mut routed_request = Request::new(request("unary"));
    routed_request.metadata_mut().insert(
        "x-data-parallel-rank",
        tonic::metadata::MetadataValue::from(DP_RANK),
    );
    let response = pb::inference_server::Inference::generate(&service, routed_request)
        .await
        .unwrap()
        .into_inner();

    assert!(response.prompt_info.is_some());
    let outputs = response
        .outputs
        .expect("unary response accumulates a single sequence output");
    // request() sets max_new_tokens = 2 and output_token_ids = true.
    assert_eq!(outputs.num_tokens, 2);
    assert_eq!(outputs.token_ids.len(), 2);
    let finish = outputs
        .finish_info
        .expect("unary response carries terminal finish info");
    assert_eq!(
        finish.finish_reason,
        pb::finish_info::FinishReason::Length as i32
    );
    assert_eq!(finish.num_output_tokens, 2);
    assert_eq!(finish.num_cached_tokens, Some(0));
    assert_eq!(service.active_request_count(), 0);

    let mut wrong_rank_request = Request::new(request("wrong-rank"));
    wrong_rank_request.metadata_mut().insert(
        "x-data-parallel-rank",
        tonic::metadata::MetadataValue::from(DP_RANK + 1),
    );
    let error = pb::inference_server::Inference::generate(&service, wrong_rank_request)
        .await
        .unwrap_err();
    assert_eq!(error.code(), tonic::Code::InvalidArgument);
}

/// A 9-token prompt spans two full 4-token blocks plus one partial block.
fn nine_token_request(id: &str) -> pb::GenerateRequest {
    let mut req = request(id);
    req.prompt = Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
        ids: (1..=9).collect(),
    }));
    req
}

async fn unary_finish(service: &VllmMockerService, req: pb::GenerateRequest) -> pb::FinishInfo {
    pb::inference_server::Inference::generate(service, Request::new(req))
        .await
        .unwrap()
        .into_inner()
        .outputs
        .and_then(|outputs| outputs.finish_info)
        .expect("unary response carries terminal finish info")
}

#[tokio::test]
async fn unary_generate_reports_measured_cache_usage() {
    let mut args = admitting_args();
    args.enable_prefix_caching = true;
    let service = VllmMockerService::new(MockerServerConfig::default(), args).unwrap();

    // A cold prompt is a measured zero, not an unknown count.
    let cold = unary_finish(&service, nine_token_request("cold")).await;
    assert_eq!(cold.num_cached_tokens, Some(0));
    // The repeat hits the two full blocks; the partial block is recomputed.
    let warm = unary_finish(&service, nine_token_request("warm")).await;
    assert_eq!(warm.num_cached_tokens, Some(8));
}

#[tokio::test]
async fn prefill_reports_its_cache_count_and_decode_counts_no_transferred_kv() {
    let mut args = admitting_args();
    args.enable_prefix_caching = true;
    let prefill = VllmMockerService::new(
        MockerServerConfig {
            mode: ServerMode::Prefill,
            ..Default::default()
        },
        args.clone(),
    )
    .unwrap();
    let decode = VllmMockerService::new(
        MockerServerConfig {
            mode: ServerMode::Decode,
            ..Default::default()
        },
        args,
    )
    .unwrap();

    let mut prefill_request = nine_token_request("prefill");
    prefill_request.stopping.as_mut().unwrap().max_new_tokens = 1;
    prefill_request.kv = Some(pb::KvCacheParameters {
        kv_transfer_params: Some(Struct {
            fields: BTreeMap::from([("do_remote_decode".to_string(), bool_value(true))]),
        }),
        ..Default::default()
    });
    let finish = unary_finish(&prefill, prefill_request).await;
    assert_eq!(finish.num_cached_tokens, Some(0));
    let handoff = finish
        .kv_transfer_params
        .expect("prefill terminal carries a KV handoff");

    // Transferred prompt KV must not count as a cache hit (8 here);
    // a measured zero and an unknown count are both correct.
    let mut decode_request = nine_token_request("decode");
    decode_request.kv = Some(pb::KvCacheParameters {
        kv_transfer_params: Some(handoff),
        ..Default::default()
    });
    let finish = unary_finish(&decode, decode_request).await;
    assert_eq!(
        finish.finish_reason,
        pb::finish_info::FinishReason::Length as i32
    );
    assert_eq!(finish.num_cached_tokens.unwrap_or(0), 0);
}

#[tokio::test]
async fn streaming_generate_maps_capacity_rejection_to_resource_exhausted() {
    // Same undersized KV cache as the unary case, but exercised through the
    // streaming RPC the production sidecar uses: the call opens successfully and
    // the rejection arrives as a later stream item after prompt info.
    let args = MockerConfig::from_value(serde_json::json!({
        "engine": {
            "block_size": 4,
            "enable_prefix_caching": false,
            "num_gpu_blocks": 1,
            "max_num_seqs": 8,
            "max_num_batched_tokens": 64,
            "speedup_ratio": 0.0
        }
    }))
    .unwrap();
    let service = VllmMockerService::new(MockerServerConfig::default(), args).unwrap();
    let mut oversized = request("oversized-stream");
    oversized.prompt = Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
        ids: vec![1, 2, 3, 4, 5],
    }));

    let mut stream =
        pb::inference_server::Inference::generate_stream(&service, Request::new(oversized))
            .await
            .expect("streaming RPC opens before the scheduler rejects")
            .into_inner();

    let prompt = stream
        .next()
        .await
        .expect("prompt info precedes the rejection")
        .expect("prompt info is not an error");
    assert!(prompt.prompt_info.is_some());

    let status = stream
        .next()
        .await
        .expect("a rejection stream item follows prompt info")
        .expect_err("capacity rejection surfaces as a stream error");
    assert_eq!(status.code(), tonic::Code::ResourceExhausted);
}

#[tokio::test]
async fn streaming_survives_a_producer_that_outruns_a_stalled_consumer() {
    // speedup_ratio 0.0 runs at unscaled 1x timing and never fills the default
    // 8-slot buffer during the stall; 1000x overflows it.
    let mut args = admitting_args();
    args.speedup_ratio = 1000.0;
    let service = VllmMockerService::new(MockerServerConfig::default(), args).unwrap();
    let mut bursty = request("bursty");
    bursty.stopping.as_mut().unwrap().max_new_tokens = 50;

    let mut stream =
        pb::inference_server::Inference::generate_stream(&service, Request::new(bursty))
            .await
            .unwrap()
            .into_inner();

    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    let prompt = stream.next().await.unwrap().unwrap();
    assert!(prompt.prompt_info.is_some());

    let mut tokens = 0usize;
    let mut terminal = None;
    while let Some(item) = stream.next().await {
        let response = item.expect("a stalled consumer must not be shed into an INTERNAL error");
        if let Some(output) = response.outputs {
            tokens += output.num_tokens as usize;
            if let Some(finish) = output.finish_info {
                terminal = Some(finish);
            }
        }
    }
    assert_eq!(tokens, 50);
    let finish = terminal.expect("the stream must terminate");
    assert_eq!(
        finish.finish_reason,
        pb::finish_info::FinishReason::Length as i32
    );
    assert_eq!(finish.num_output_tokens, 50);
    assert_eq!(service.active_request_count(), 0);
}

#[tokio::test]
async fn kv_event_discovery_follows_regular_mocker_rules() {
    for (mode, prefix_caching, expected_sources) in [
        (ServerMode::Aggregated, true, 1),
        (ServerMode::Prefill, true, 1),
        (ServerMode::Decode, true, 0),
        (ServerMode::Aggregated, false, 0),
    ] {
        let mut args = admitting_args();
        args.enable_prefix_caching = prefix_caching;
        let service = VllmMockerService::new(
            MockerServerConfig {
                mode,
                ..Default::default()
            },
            args,
        )
        .unwrap();
        assert_eq!(
            pb::control_server::Control::get_kv_event_sources(
                &service,
                Request::new(pb::GetKvEventSourcesRequest {})
            )
            .await
            .unwrap()
            .into_inner()
            .sources
            .len(),
            expected_sources
        );
    }
}

#[tokio::test]
async fn failed_kv_publisher_is_not_advertised() {
    let occupied = tokio::net::TcpListener::bind("0.0.0.0:0").await.unwrap();
    let mut args = admitting_args();
    args.enable_prefix_caching = true;
    args.runtime.zmq_kv_events_port = Some(occupied.local_addr().unwrap().port());
    let service = VllmMockerService::new(MockerServerConfig::default(), args).unwrap();
    assert_eq!(
        pb::control_server::Control::get_kv_event_sources(
            &service,
            Request::new(pb::GetKvEventSourcesRequest {})
        )
        .await
        .unwrap()
        .into_inner()
        .sources
        .len(),
        0
    );
}
