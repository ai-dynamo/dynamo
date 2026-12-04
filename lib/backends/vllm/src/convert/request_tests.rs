// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::test_fixtures::*;
use dynamo_backend_common::engine::RoutingHints;
use dynamo_backend_common::{BackendError, ErrorType, SamplingOptions, StopConditions};
use serde_json::json;

fn assert_invalid(error: DynamoError) {
    assert_eq!(
        error.error_type(),
        ErrorType::Backend(BackendError::InvalidArgument)
    );
}

#[test]
fn media_strings_move_into_generate_request() {
    for media in [
        MultimodalData::RawUrl("data:image/jpeg;base64,AA==".to_string()),
        MultimodalData::Url("https://example.com/image.jpg".parse().unwrap()),
    ] {
        let pointer = match &media {
            MultimodalData::RawUrl(value) => value.as_ptr(),
            MultimodalData::Url(value) => value.as_str().as_ptr(),
            _ => unreachable!(),
        };
        let request = epd_request(vec![("image_url", vec![media])]);
        let wire =
            build_generate_request(request, "move-media".into(), DisaggregationMode::Aggregated)
                .unwrap();
        let source = match wire.media[0].source.as_ref().unwrap() {
            pb::media_item::Source::DataUri(value) | pb::media_item::Source::Url(value) => value,
            other => panic!("unexpected media source: {other:?}"),
        };
        assert_eq!(source.as_ptr(), pointer);
    }
}

// Exercise the real frontend projection before lowering to the engine protocol.
fn plugin_request(body: serde_json::Value) -> PreprocessedRequest {
    use dynamo_generate_format::{ClientRequest, GenerateFormat, Worker};
    let body = serde_json::to_vec(&body).unwrap();
    let opened = crate::generate_format::VllmFormat
        .open(ClientRequest {
            body: &body,
            headers: &[(
                "content-type".parse().unwrap(),
                "application/json".parse().unwrap(),
            )]
            .into_iter()
            .collect(),
            default_request_id: "native",
        })
        .unwrap();
    opened.validation.unwrap();
    (opened.bind)(&Worker {
        model: "served-model",
        engine_info: &serde_json::Value::Null,
        kv_cache_block_size: 16,
        lora_name: None,
        tower_connector_lora_enabled: false,
        supports_content_parts: false,
    })
    .unwrap()
    .request
}

#[test]
fn plugin_preserves_typed_controls() {
    for mode in [DisaggregationMode::Aggregated, DisaggregationMode::Decode] {
        let mut request = plugin_request(json!({
            "token_ids": [11, 22, 33],
            "sampling_params": {
                "max_tokens": 8, "min_tokens": 2, "ignore_eos": true,
                "logprobs": 2, "prompt_logprobs": 3,
                "skip_special_tokens": false, "return_token_ids": true
            }
        }));
        if mode.is_decode() {
            request.prefill_result = decode_request().prefill_result;
        }
        let wire = build_generate_request(request, "native".to_string(), mode).unwrap();
        let stopping = wire.stopping.expect("stopping");
        assert_eq!(stopping.max_new_tokens, 8);
        assert_eq!(stopping.min_new_tokens, 2);
        assert!(stopping.ignore_eos);
        let response = wire.response.expect("response");
        assert!(response.output_logprobs);
        assert_eq!(
            response.output_candidates.and_then(|tokens| tokens.select),
            Some(pb::candidate_tokens::Select::TopN(2))
        );
        assert!(response.prompt_logprobs);
        assert_eq!(
            response.prompt_candidates.and_then(|tokens| tokens.select),
            Some(pb::candidate_tokens::Select::TopN(3))
        );
        assert!(response.output_token_ids);
    }
}

#[test]
fn prefill_uses_canonical_controls_without_decode_sampling_json() {
    let request = plugin_request(json!({
        "token_ids": [11, 22, 33],
        "sampling_params": {"skip_special_tokens": false, "max_tokens": 100}
    }));
    let wire = build_generate_request(request, "prefill".to_string(), DisaggregationMode::Prefill)
        .expect("prefill does not require native decode sampling");
    let stopping = wire.stopping.expect("stopping");
    assert_eq!(stopping.max_new_tokens, 1);
    assert_eq!(stopping.min_new_tokens, 1);
}

#[test]
fn plugin_projects_kv_transfer() {
    for mode in [DisaggregationMode::Aggregated, DisaggregationMode::Prefill] {
        let request = plugin_request(json!({
            "token_ids": [11], "sampling_params": {},
            "kv_transfer_params": {"remote_engine_id": "caller"}
        }));
        let wire = build_generate_request(request, "native".into(), mode).unwrap();
        let kv = struct_to_json_v14(
            wire.kv.unwrap().kv_transfer_params.unwrap(),
            PEER,
            KV_TRANSFER_PARAMS,
        )
        .unwrap();
        assert_eq!(kv["remote_engine_id"], "caller");
        if mode.is_prefill() {
            assert_eq!(kv["do_remote_decode"], true);
        }
    }
}

#[test]
fn unsafe_media_uuids_are_rejected() {
    for uuid in [
        "/tmp/escape",
        "../escape",
        "nested/item",
        "nested\\item",
        ".",
        "..",
        "nul\0item",
    ] {
        let mut request = epd_image_request();
        request
            .multi_modal_uuids
            .as_mut()
            .and_then(|by_modality| by_modality.get_mut("image_url"))
            .expect("image UUIDs")[0] = Some(uuid.to_string());
        let error = build_generate_request(
            request,
            "unsafe-media-uuid".to_string(),
            DisaggregationMode::Encode,
        )
        .expect_err("unsafe UUID must be rejected");
        assert!(error.to_string().contains("safe identifier"));
    }
}

#[test]
fn encode_requests_accept_image_and_video_media_only() {
    for (shape, request) in [
        ("video", epd_video_request()),
        ("image+video", epd_image_video_request()),
    ] {
        let wire = build_generate_request(
            request.clone(),
            format!("encode-{shape}"),
            DisaggregationMode::Encode,
        )
        .unwrap_or_else(|error| panic!("{shape}: {error}"));
        assert_eq!(wire_media(&wire), expected_wire_media(&request), "{shape}");
    }

    let audio = vec![MultimodalData::RawUrl(
        "https://example.com/sample.wav".to_string(),
    )];
    let audio_only = epd_request(vec![("audio_url", audio.clone())]);
    let mut image_audio = epd_image_request();
    image_audio
        .multi_modal_data
        .as_mut()
        .expect("image media")
        .insert("audio_url".to_string(), audio);
    let preprocessed_audio = request_with_preprocessed_features(json!({
        "mm_hashes": {"audio": ["producer-audio-hash"]},
        "mm_placeholders": {"audio": [{"offset": 1, "length": 2}]},
        "kwargs_data": {"audio": [VALID_MM_KWARGS_BASE64]}
    }));
    for (shape, request) in [
        ("audio", audio_only),
        ("image+audio", image_audio),
        ("preprocessed audio", preprocessed_audio),
    ] {
        let Err(error) = build_generate_request(
            request,
            format!("encode-{shape}"),
            DisaggregationMode::Encode,
        ) else {
            panic!("{shape}: Encode must reject audio");
        };
        assert!(
            error
                .to_string()
                .contains("encode requests support image and video media only"),
            "{shape}: {error}"
        );
    }
}

#[test]
fn absent_and_explicit_zero_controls_preserve_native_sentinels() {
    for explicit in [false, true] {
        let mut request = crate::test_fixtures::minimal_request();
        if explicit {
            request.sampling_options.temperature = Some(0.0);
            request.sampling_options.top_p = Some(1.0);
            request.sampling_options.seed = Some(0);
            request.sampling_options.presence_penalty = Some(0.0);
            request.sampling_options.frequency_penalty = Some(0.0);
            request.sampling_options.repetition_penalty = Some(0.0);
            request.sampling_options.include_stop_str_in_output = Some(false);
            request.stop_conditions.max_tokens = Some(0);
            request.stop_conditions.min_tokens = Some(0);
            request.stop_conditions.ignore_eos = Some(false);
            request.output_options.logprobs = Some(0);
            request.output_options.prompt_logprobs = Some(0);
        }
        let wire = build_generate_request(
            request,
            "zero-controls".into(),
            DisaggregationMode::Aggregated,
        )
        .unwrap();
        assert_eq!(wire.request_id, "zero-controls");
        assert_eq!(
            wire.prompt,
            Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
                ids: vec![11, 22, 33]
            }))
        );
        assert_eq!(wire.temperature, Some(if explicit { 0.0 } else { 1.0 }));
        assert_eq!(
            wire.sampling,
            Some(pb::RandomSampling {
                num_sequences: 1,
                top_k: None,
                top_p: explicit.then_some(1.0),
                min_p: None,
                seed: explicit.then_some(0)
            })
        );
        assert_eq!(
            wire.decoding,
            Some(pb::DecodingParameters {
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                repetition_penalty: 0.0,
                ..Default::default()
            })
        );
        assert_eq!(wire.stopping, Some(pb::StoppingCriteria::default()));
        let response = wire.response.unwrap();
        assert_eq!(response.output_logprobs, explicit);
        assert_eq!(response.prompt_logprobs, explicit);
        assert_eq!(response.prompt_token_ids, explicit);
        assert_eq!(
            response.output_candidates.and_then(|value| value.select),
            explicit.then_some(pb::candidate_tokens::Select::TopN(0))
        );
        assert_eq!(
            response.prompt_candidates.and_then(|value| value.select),
            explicit.then_some(pb::candidate_tokens::Select::TopN(0))
        );
        assert!(wire.kv.unwrap().cache_salt.is_empty());
    }
}

#[test]
fn native_envelope_controls_are_validated() {
    type RequestMutation = fn(&mut PreprocessedRequest);
    let cases: &[(&str, RequestMutation)] = &[
        ("extra_args must be", |r| r.extra_args = Some(json!([]))),
        ("extra_args.unknown", |r| {
            r.extra_args = Some(json!({"unknown": true}))
        }),
        ("must be a boolean", |r| {
            r.extra_args = Some(json!({"bypass_prefix_cache": 0}))
        }),
        ("does not match", |r| {
            r.extra_args = Some(json!({"nvext": {"cache_salt": "other"}}))
        }),
        ("token_in must be true", |r| {
            r.extra_args = Some(json!({"nvext": {"token_in": false}}))
        }),
    ];
    assert!(
        build_generate_request(
            request(),
            "supported".into(),
            DisaggregationMode::Aggregated
        )
        .is_ok()
    );
    for (expected, change) in cases {
        let mut request = request();
        change(&mut request);
        let error =
            build_generate_request(request, "rejected".into(), DisaggregationMode::Aggregated)
                .expect_err(expected);
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument),
            "{expected}"
        );
        assert!(error.to_string().contains(expected), "{expected}: {error}");
    }
}

#[test]
fn canonical_cache_identity_and_bypass_alias_precedence_are_preserved() {
    for (extra, expected) in [
        (json!({"bypass_prefix_cache": false}), false),
        (json!({"bypass_prefix_cache": true}), true),
        (
            json!({"bypass_prefix_cache": false, "skip_reading_prefix_cache": true}),
            false,
        ),
        (json!({"skip_reading_prefix_cache": true}), true),
        (json!({}), false),
    ] {
        let mut request = request();
        request.extra_args = Some(extra);
        let wire = build_generate_request(request, "cache".into(), DisaggregationMode::Aggregated)
            .unwrap();
        let kv = wire.kv.unwrap();
        assert_eq!(kv.cache_salt, "dynamo-cache-salt:cache-salt");
        assert_eq!(kv.bypass_prefix_cache, expected);
    }
    let mut prefixed = request();
    prefixed.routing.as_mut().unwrap().cache_namespace = Some("dynamo-cache-salt:caller".into());
    prefixed.extra_args = None;
    let wire = build_generate_request(prefixed, "prefixed".into(), DisaggregationMode::Aggregated)
        .unwrap();
    assert_eq!(
        wire.kv.unwrap().cache_salt,
        "dynamo-cache-salt:dynamo-cache-salt:caller"
    );
    let mut no_namespace = request();
    no_namespace.routing = None;
    no_namespace.extra_args = None;
    let wire = build_generate_request(
        no_namespace,
        "no-cache-identity".into(),
        DisaggregationMode::Aggregated,
    )
    .unwrap();
    assert!(wire.kv.unwrap().cache_salt.is_empty());
}

#[test]
fn native_handoff_ports_and_opaque_payloads_are_preserved() {
    for (port, expected) in [
        (json!(5600), json!("5600")),
        (json!(5600.0), json!("5600")),
        (json!("5600"), json!("5600")),
    ] {
        let mut request = decode_request();
        let handoff =
            json!({"remote_port": port, "opaque": {"flags": [true, null, {"ids": [1, 2]}]}});
        request
            .prefill_result
            .as_mut()
            .unwrap()
            .disaggregated_params = handoff.clone();
        let mut expected_handoff = handoff;
        expected_handoff["remote_port"] = expected;
        for _ in 0..2 {
            let wire = build_generate_request(
                request.clone(),
                "decode".into(),
                DisaggregationMode::Decode,
            )
            .unwrap();
            assert_eq!(
                struct_to_json_v14(
                    wire.kv.unwrap().kv_transfer_params.unwrap(),
                    PEER,
                    KV_TRANSFER_PARAMS
                )
                .unwrap(),
                expected_handoff
            );
        }
    }
}

#[test]
fn vllm_extensions_preserve_native_fields() {
    let sent = build_generate_request(
        request(),
        "native-fields".into(),
        DisaggregationMode::Aggregated,
    )
    .unwrap();
    assert_eq!(sent.priority, 0);
    let sampling = sent.sampling.as_ref().unwrap();
    assert_eq!(sampling.seed, Some(123));
    let decoding = sent.decoding.as_ref().unwrap();
    assert!(matches!(
        decoding.structured_output,
        Some(pb::decoding_parameters::StructuredOutput::Json(_))
    ));
    let kv = sent.kv.as_ref().unwrap();
    assert!(kv.bypass_prefix_cache);
    assert_eq!(kv.cache_salt, "dynamo-cache-salt:cache-salt");
    assert_eq!(
        struct_to_json_v14(
            kv.kv_transfer_params.clone().unwrap(),
            PEER,
            KV_TRANSFER_PARAMS
        )
        .unwrap(),
        json!({"connector_data": {"values": [1, true, null]}})
    );
}

#[test]
fn encode_ignores_routing_rank() {
    let mut request = request();
    let routing = request.routing.as_mut().unwrap();
    routing.dp_rank = Some(5);
    routing.prefill_dp_rank = Some(3);
    assert_eq!(
        data_parallel_rank(&request, DisaggregationMode::Encode),
        None
    );
}

#[test]
fn canonical_priority_preserves_native_ordering() {
    for (priority, expected) in [(-7, 7), (7, -7), (i32::MIN, i32::MAX)] {
        let mut request = minimal_request();
        request.routing = Some(RoutingHints {
            priority: Some(priority),
            ..Default::default()
        });
        let wire =
            build_generate_request(request, "priority".into(), DisaggregationMode::Aggregated)
                .unwrap();
        assert_eq!(wire.priority, expected);
    }
}

#[test]
fn completion_marker_preserves_native_token_limits() {
    for max_tokens in [None, Some(64)] {
        let mut request = minimal_request();
        request.extra_args = Some(json!({"request_type": "completions"}));
        request.stop_conditions.max_tokens = max_tokens;
        let wire = build_generate_request(
            request,
            "completion-marker".into(),
            DisaggregationMode::Aggregated,
        )
        .unwrap();
        assert_eq!(
            wire.stopping.unwrap().max_new_tokens,
            max_tokens.unwrap_or(0)
        );
    }
}

#[test]
fn prefill_limits_generation() {
    let mut request = minimal_request();
    request.stop_conditions.max_tokens = Some(100);
    request.stop_conditions.min_tokens = Some(4);
    let wire =
        build_generate_request(request, "prefill".into(), DisaggregationMode::Prefill).unwrap();
    let stopping = wire.stopping.unwrap();
    assert_eq!(stopping.max_new_tokens, 1);
    assert_eq!(stopping.min_new_tokens, 1);
}

#[test]
fn invalid_canonical_controls_are_rejected_before_submission() {
    type Mutation = fn(&mut PreprocessedRequest);
    let cases: &[(&str, Mutation)] = &[
        ("token_ids", |r| r.token_ids = Arc::new(Vec::new())),
        ("n must be 1", |r| r.sampling_options.n = Some(2)),
        ("prompt embeddings", |r| {
            r.prompt_embeds = Some("encoded".into())
        }),
        ("best_of", |r| r.sampling_options.best_of = Some(2)),
        ("beam search", |r| {
            r.sampling_options.use_beam_search = Some(true)
        }),
        ("length_penalty", |r| {
            r.sampling_options.length_penalty = Some(0.5)
        }),
        ("top_k", |r| r.sampling_options.top_k = Some(-2)),
        ("top_p", |r| r.sampling_options.top_p = Some(0.0)),
        ("top_p", |r| r.sampling_options.top_p = Some(1.5)),
        ("top_p", |r| r.sampling_options.top_p = Some(f32::NAN)),
        ("reasoning_parser_kwargs", |r| {
            r.extra_args = Some(json!({"reasoning_parser_kwargs": {"chat_template_kwargs": false}}))
        }),
        ("bad_words_token_ids", |r| {
            r.extra_args = Some(json!({"sampling_options": {"bad_words_token_ids": [[]]}}))
        }),
        ("sampling_options", |r| {
            r.extra_args = Some(json!({"sampling_options": {"bad_words_token_ids": [[-1]]}}))
        }),
        ("at most 128 sequences", |r| {
            r.extra_args =
                Some(json!({"sampling_options": {"bad_words_token_ids": vec![[1]; 129]}}))
        }),
        ("1024 tokens in total", |r| {
            r.extra_args =
                Some(json!({"sampling_options": {"bad_words_token_ids": [vec![1; 1025]]}}))
        }),
        ("allowed_token_ids must not be empty", |r| {
            r.extra_args = Some(json!({"sampling_options": {"allowed_token_ids": []}}))
        }),
        ("logprob_token_ids is not supported", |r| {
            r.extra_args = Some(json!({"sampling_options": {"logprob_token_ids": [1]}}))
        }),
        ("mm_processor_kwargs", |r| {
            r.mm_processor_kwargs = Some(json!({}))
        }),
        ("without multi_modal_data", |r| {
            r.multi_modal_uuids = Some(std::collections::HashMap::from([(
                "image_url".into(),
                vec![Some("image-a".into())],
            )]));
        }),
    ];
    build_generate_request(
        minimal_request(),
        "supported".into(),
        DisaggregationMode::Aggregated,
    )
    .unwrap();
    for &(expected, mutate) in cases {
        let mut request = minimal_request();
        mutate(&mut request);
        let error =
            build_generate_request(request, "invalid".into(), DisaggregationMode::Aggregated)
                .expect_err("invalid canonical control");
        assert!(error.to_string().contains(expected), "{expected}: {error}");
        assert_invalid(error);
    }
}

#[test]
fn reasoning_parser_kwargs_ignore_keys_the_gate_cannot_carry() {
    let mut request = minimal_request();
    request.extra_args = Some(json!({"reasoning_parser_kwargs": {
        "chat_template_kwargs": {"enable_thinking": false},
        "future_control": true,
    }}));
    let gate = build_generate_request(request, "id".into(), DisaggregationMode::Aggregated)
        .unwrap()
        .engine_reasoning_gate
        .unwrap();
    assert_eq!(
        gate.chat_template_kwargs.unwrap().fields["enable_thinking"].kind,
        Some(prost_types_v14::value::Kind::BoolValue(false))
    );
}

#[test]
fn sampling_passthrough_reaches_decoding_parameters() {
    let mut request = minimal_request();
    request.extra_args = Some(json!({"sampling_options": {
        "allowed_token_ids": [10, 11],
        "bad_words_token_ids": vec![[1]; 128],
        "detokenize": false,
    }}));
    let decoding = build_generate_request(request, "id".into(), DisaggregationMode::Aggregated)
        .unwrap()
        .decoding
        .unwrap();
    assert_eq!(decoding.allowed_token_ids, vec![10, 11]);
    assert_eq!(decoding.bad_words_token_ids.len(), 128);
}

#[test]
fn guide_variants_preserve_type_and_payload() {
    use pb::decoding_parameters::StructuredOutput;
    for (guide, expected) in [
        (
            GuidedDecodingOptions {
                json: Some(
                    json!({"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}),
                ),
                ..Default::default()
            },
            StructuredOutput::Json(
                r#"{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}"#
                    .into(),
            ),
        ),
        (
            GuidedDecodingOptions {
                regex: Some("[a-z]+".into()),
                ..Default::default()
            },
            StructuredOutput::Regex("[a-z]+".into()),
        ),
        (
            GuidedDecodingOptions {
                grammar: Some("root ::= 'yes'".into()),
                ..Default::default()
            },
            StructuredOutput::Grammar("root ::= 'yes'".into()),
        ),
        (
            GuidedDecodingOptions {
                choice: Some(vec!["yes".into(), "no".into()]),
                ..Default::default()
            },
            StructuredOutput::Choice(pb::decoding_parameters::StringChoices {
                choices: vec!["yes".into(), "no".into()],
            }),
        ),
        (
            GuidedDecodingOptions {
                structural_tag: Some(json!("<answer>")),
                ..Default::default()
            },
            StructuredOutput::StructuralTag("<answer>".into()),
        ),
        (
            GuidedDecodingOptions {
                structural_tag: Some(json!({"tag": "answer"})),
                ..Default::default()
            },
            StructuredOutput::StructuralTag(r#"{"tag":"answer"}"#.into()),
        ),
    ] {
        let mut request = minimal_request();
        request.sampling_options.guided_decoding = Some(guide);
        let wire = build_generate_request(request, "guide".into(), DisaggregationMode::Aggregated)
            .unwrap();
        assert_eq!(wire.decoding.unwrap().structured_output, Some(expected));
    }
}

#[test]
fn guide_modifiers_are_rejected() {
    for backend in [true, false] {
        let mut request = minimal_request();
        request.sampling_options.guided_decoding = Some(if backend {
            GuidedDecodingOptions {
                backend: Some("xgrammar".into()),
                ..Default::default()
            }
        } else {
            GuidedDecodingOptions {
                whitespace_pattern: Some(" *".into()),
                ..Default::default()
            }
        });
        let error = build_generate_request(
            request,
            "guide-modifier".into(),
            DisaggregationMode::Aggregated,
        )
        .unwrap_err();
        assert_invalid(error);
    }
}

#[test]
fn conflicting_guides_are_rejected() {
    let mut request = minimal_request();
    request.sampling_options.guided_decoding = Some(GuidedDecodingOptions {
        json: Some(json!({})),
        regex: Some(".*".into()),
        ..Default::default()
    });
    assert_invalid(
        build_generate_request(
            request,
            "conflicting-guides".into(),
            DisaggregationMode::Aggregated,
        )
        .unwrap_err(),
    );
}

#[test]
fn stopping_tokens_are_merged_and_deduplicated() {
    let mut request = minimal_request();
    request.stop_conditions.stop_token_ids = Some(vec![3, 2, 3]);
    request.stop_conditions.stop_token_ids_hidden = Some(vec![2, 4]);
    let wire =
        build_generate_request(request, "stops".into(), DisaggregationMode::Aggregated).unwrap();
    assert_eq!(wire.stopping.unwrap().stop_token_ids, [2, 3, 4]);
}

#[test]
fn top_k_preserves_default_and_explicit_limits() {
    for (top_k, expected) in [
        (None, None),
        (Some(-1), Some(0)),
        (Some(0), Some(0)),
        (Some(7), Some(7)),
        (Some(i32::MAX), Some(i32::MAX as u32)),
    ] {
        let mut request = minimal_request();
        request.sampling_options.top_k = top_k;
        let wire = build_generate_request(request, "top-k".into(), DisaggregationMode::Aggregated)
            .unwrap();
        assert_eq!(wire.sampling.unwrap().top_k, expected);
    }
}

#[test]
fn decode_unwraps_a_handoff_made_from_nixl_push_coordinates() {
    // The frontend makes this handoff from the coordinates that a push-mode
    // prefill worker published, in the Python worker's shape.
    let mut request = minimal_request();
    request.prefill_result = Some(PrefillResult {
        disaggregated_params: json!({"kv_transfer_params": {
            "do_remote_decode": false,
            "do_remote_prefill": true,
            "remote_engine_id": "prefill-0",
            "remote_request_id": "req-42",
            "remote_host": "10.0.0.5",
            "remote_port": 5600,
            "tp_size": 4,
            "pp_size": 1,
        }}),
        prompt_tokens_details: None,
    });
    let wire =
        build_generate_request(request, "decode".into(), DisaggregationMode::Decode).unwrap();
    assert_eq!(
        struct_to_json_v14(
            wire.kv.unwrap().kv_transfer_params.unwrap(),
            PEER,
            KV_TRANSFER_PARAMS
        )
        .unwrap(),
        json!({
            "do_remote_decode": false,
            "do_remote_prefill": true,
            "remote_engine_id": "prefill-0",
            "remote_request_id": "req-42",
            "remote_host": "10.0.0.5",
            "remote_port": "5600",
            "tp_size": 4,
            "pp_size": 1,
        }),
    );
}

#[test]
fn decode_requires_and_preserves_valid_handoff_metadata() {
    let mut request = minimal_request();
    request.prefill_result = Some(PrefillResult {
        disaggregated_params: json!({"remote_engine_id": "prefill-0", "remote_host": "127.0.0.1", "remote_port": 20097, "remote_block_ids": [7, 8]}),
        prompt_tokens_details: None,
    });
    let wire =
        build_generate_request(request, "decode".into(), DisaggregationMode::Decode).unwrap();
    assert_eq!(
        struct_to_json_v14(
            wire.kv.unwrap().kv_transfer_params.unwrap(),
            PEER,
            KV_TRANSFER_PARAMS
        )
        .unwrap(),
        json!({"remote_engine_id": "prefill-0", "remote_host": "127.0.0.1", "remote_port": "20097", "remote_block_ids": [7, 8]}),
    );
    for value in [None, Some(json!([])), Some(json!("invalid"))] {
        let mut request = minimal_request();
        request.prefill_result = value.map(|disaggregated_params| PrefillResult {
            disaggregated_params,
            prompt_tokens_details: None,
        });
        assert_invalid(
            build_generate_request(request, "bad-handoff".into(), DisaggregationMode::Decode)
                .unwrap_err(),
        );
    }
}

#[test]
fn canonical_sampling_and_stopping_fields_are_preserved() {
    let mut request = minimal_request();
    request.sampling_options = SamplingOptions {
        temperature: Some(0.2),
        top_p: Some(0.9),
        top_k: Some(4),
        min_p: Some(0.1),
        presence_penalty: Some(0.3),
        frequency_penalty: Some(0.4),
        repetition_penalty: Some(1.1),
        ..Default::default()
    };
    request.stop_conditions = StopConditions {
        max_tokens: Some(1),
        min_tokens: Some(1),
        ignore_eos: Some(true),
        ..Default::default()
    };
    let wire = build_generate_request(
        request,
        "canonical-fields".into(),
        DisaggregationMode::Aggregated,
    )
    .unwrap();
    assert_eq!(wire.request_id, "canonical-fields");
    assert_eq!(
        wire.prompt,
        Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
            ids: vec![11, 22, 33],
        }))
    );
    assert_eq!(wire.temperature, Some(0.2));
    let sampling = wire.sampling.unwrap();
    assert_eq!(
        (sampling.top_k, sampling.top_p, sampling.min_p),
        (Some(4), Some(0.9), Some(0.1))
    );
    let decoding = wire.decoding.unwrap();
    assert_eq!(
        (
            decoding.presence_penalty,
            decoding.frequency_penalty,
            decoding.repetition_penalty
        ),
        (0.3, 0.4, 1.1),
    );
    let stopping = wire.stopping.unwrap();
    assert_eq!((stopping.max_new_tokens, stopping.min_new_tokens), (1, 1));
    assert!(stopping.ignore_eos);
}

#[test]
fn frontend_owns_output_text_and_stop_strings() {
    // `request()` carries the stop string "done", include_stop_str_in_output
    // and hidden stop token 2. vLLM gets the stop token IDs only.
    let mut request = request();
    request.output_options.skip_special_tokens = Some(false);
    let wire = build_generate_request(request, "token-only".into(), DisaggregationMode::Aggregated)
        .unwrap();
    let stopping = wire.stopping.unwrap();
    assert!(stopping.stop_strings.is_empty());
    assert!(!stopping.include_stop_strings);
    assert_eq!(stopping.stop_token_ids, [2]);
    let response = wire.response.unwrap();
    assert_eq!(response.output_text, Some(false));
    assert_eq!(response.skip_special_tokens, None);
}

#[test]
fn oversized_logprob_counts_are_rejected() {
    for prompt in [false, true] {
        let mut request = minimal_request();
        let count = i32::MAX as u32 + 1;
        if prompt {
            request.output_options.prompt_logprobs = Some(count);
        } else {
            request.output_options.logprobs = Some(count);
        }
        let error = build_generate_request(
            request,
            "shared-request".into(),
            DisaggregationMode::Aggregated,
        )
        .expect_err("oversized logprob count");
        assert!(error.to_string().contains("fit in i32"));
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
    }
}

#[test]
fn selected_lora_adapter_is_forwarded() {
    let mut request = minimal_request();
    request.routing = Some(RoutingHints {
        lora_name: Some("adapter-a".into()),
        ..Default::default()
    });
    let wire = build_generate_request(
        request,
        "shared-lora".into(),
        DisaggregationMode::Aggregated,
    )
    .unwrap();
    assert_eq!(wire.lora_name, "adapter-a");
}

#[test]
fn prefill_rank_overrides_decode_rank_with_fallback() {
    let mut request = minimal_request();
    request.routing = Some(RoutingHints {
        dp_rank: Some(5),
        prefill_dp_rank: Some(3),
        ..Default::default()
    });
    for (mode, expected) in [
        (DisaggregationMode::Aggregated, Some(5)),
        (DisaggregationMode::Decode, Some(5)),
        (DisaggregationMode::Prefill, Some(3)),
    ] {
        assert_eq!(data_parallel_rank(&request, mode), expected);
    }
    request.routing.as_mut().unwrap().prefill_dp_rank = None;
    assert_eq!(
        data_parallel_rank(&request, DisaggregationMode::Prefill),
        Some(5)
    );
}

#[test]
fn full_vocabulary_logprobs_select_all_candidates() {
    let candidates = top_n_candidates(u32::MAX).expect("map full vocabulary");
    assert_eq!(
        candidates.select,
        Some(pb::candidate_tokens::Select::All(true))
    );
}

#[test]
fn plugin_sampling_reaches_proto() {
    for mode in [DisaggregationMode::Aggregated, DisaggregationMode::Decode] {
        let mut request = plugin_request(json!({
            "token_ids": [11, 22, 33],
            "sampling_params": {
                "temperature": 0.2, "top_p": 0.9, "top_k": 4, "min_p": 0.1,
                "seed": 123, "presence_penalty": 0.3, "frequency_penalty": 0.4,
                "repetition_penalty": 1.1, "max_tokens": 1, "min_tokens": 1,
                "stop_token_ids": [2], "ignore_eos": true,
                "logprobs": 1, "prompt_logprobs": 1, "skip_special_tokens": false
            }
        }));
        if mode.is_decode() {
            request.prefill_result = decode_request().prefill_result;
        }
        let wire = build_generate_request(request, "native".to_string(), mode)
            .expect("vllm-proto 0.3 preserves projected sampling controls");
        assert_eq!(wire.temperature, Some(0.2));
        let sampling = wire.sampling.expect("sampling");
        assert_eq!(sampling.top_p, Some(0.9));
        assert_eq!(sampling.top_k, Some(4));
        assert_eq!(sampling.min_p, Some(0.1));
        assert_eq!(sampling.seed, Some(123));
        let decoding = wire.decoding.expect("decoding");
        assert_eq!(decoding.presence_penalty, 0.3);
        assert_eq!(decoding.frequency_penalty, 0.4);
        assert_eq!(decoding.repetition_penalty, 1.1);
        assert_eq!(wire.stopping.expect("stopping").stop_token_ids, vec![2]);
    }
}

#[test]
fn native_generate_preserves_explicitly_disabled_sampling_controls() {
    let mut defaults = request();
    defaults.sampling_options.temperature = None;
    let wire = build_generate_request(
        defaults,
        "defaults".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect("omitted rendered temperature resolves to the vLLM default");
    assert_eq!(wire.temperature, Some(1.0));

    for top_k in [-1, 0] {
        let mut disabled = request();
        disabled.sampling_options.top_k = Some(top_k);
        let wire = build_generate_request(
            disabled,
            "disabled".to_string(),
            DisaggregationMode::Aggregated,
        )
        .expect("proto 0.5 preserves explicit zero");
        assert_eq!(wire.sampling.unwrap().top_k, Some(0));
    }

    let mut disabled = request();
    disabled.sampling_options.min_p = Some(0.0);
    let wire = build_generate_request(
        disabled,
        "disabled".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect("proto 0.5 preserves explicit zero");
    assert_eq!(wire.sampling.unwrap().min_p, Some(0.0));
}

#[test]
fn plugin_projects_prefix_cache_bypass() {
    for bypass in [None, Some(false), Some(true)] {
        let request = plugin_request(json!({
            "token_ids": [11], "sampling_params": {"skip_reading_prefix_cache": bypass}
        }));
        let wire = build_generate_request(
            request,
            "cache-bypass".into(),
            DisaggregationMode::Aggregated,
        )
        .unwrap();
        assert_eq!(
            wire.kv.unwrap().bypass_prefix_cache,
            bypass.unwrap_or(false)
        );
    }
}

#[test]
fn native_envelope_rejects_disabled_token_ids() {
    for mode in [DisaggregationMode::Aggregated, DisaggregationMode::Decode] {
        let mut request = request();
        request.extra_args = Some(json!({
            "vllm_tito": {"sampling_params": {"return_token_ids": false}}
        }));
        let error = build_generate_request(request, "native".to_string(), mode)
            .expect_err("the gRPC response always requires output token ids");
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(
            error
                .to_string()
                .contains("sampling_params.return_token_ids must be true")
        );
    }
}

#[test]
fn rendered_null_passthrough_fields_are_ignored() {
    const NULLABLE_RENDERER_FIELDS: [&str; 5] = [
        "assistant_tokens_mask",
        "token_offsets",
        "content_parts",
        "return_token_ids",
        "ec_transfer_params",
    ];

    let mut defaults_request = request();
    defaults_request.extra_args = Some(json!({
        "vllm_tito": {
            "sampling_params": {},
            "assistant_tokens_mask": null,
            "token_offsets": null,
            "content_parts": null,
            "return_token_ids": null,
            "ec_transfer_params": null
        }
    }));
    build_generate_request(
        defaults_request,
        "renderer-defaults".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect("nullable stock-renderer metadata should be ignored");

    for field in NULLABLE_RENDERER_FIELDS {
        let mut request = request();
        request.extra_args = Some(json!({
            "vllm_tito": {
                "sampling_params": {},
                field: true
            }
        }));
        let error = build_generate_request(
            request,
            format!("unsupported-{field}"),
            DisaggregationMode::Aggregated,
        )
        .expect_err("non-null renderer metadata must not be discarded");
        assert!(error.to_string().contains(field));
    }
}

#[test]
fn unprojected_native_sampling_is_rejected_instead_of_silently_discarded() {
    for mode in [DisaggregationMode::Aggregated, DisaggregationMode::Decode] {
        let mut request = request();
        request.extra_args = Some(json!({
            "vllm_tito": {"sampling_params": {"logit_bias": {"42": 1.0}}}
        }));
        let error = build_generate_request(request, "native".to_string(), mode)
            .expect_err("unprojected sampling controls must not be discarded");
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(
            error
                .to_string()
                .contains("sampling_params.logit_bias is not supported")
        );
    }
}

#[test]
fn logit_bias_is_forwarded_to_decoding_parameters() {
    let mut request = request();
    request.sampling_options = SamplingOptions {
        logit_bias: Some(std::collections::HashMap::from([(18, -100.0), (42, 5.5)])),
        ..Default::default()
    };
    let wire = build_generate_request(
        request,
        "logit-bias".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect("logit_bias request should convert");
    let decoding = wire.decoding.expect("decoding parameters");
    assert_eq!(decoding.logit_bias.len(), 2);
    assert_eq!(decoding.logit_bias.get(&18), Some(&-100.0));
    assert_eq!(decoding.logit_bias.get(&42), Some(&5.5));
}

#[test]
fn preprocessed_multimodal_features_are_forwarded_to_vllm_grpc() {
    let request = request_with_preprocessed_features(image_features(VALID_MM_KWARGS_BASE64));
    let wire = build_generate_request(
        request,
        "request-1".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect("preprocessed features should be forwarded");

    let feature = match wire.media[0].source.as_ref() {
        Some(pb::media_item::Source::Features(feature)) => feature,
        other => panic!("expected preprocessed features, got {other:?}"),
    };
    assert!(feature.identifier.starts_with("grpc-mm:"));
    assert_eq!(
        feature.mm_hash.as_deref(),
        Some(feature.identifier.as_str())
    );
    assert_eq!((feature.offset, feature.length), (1, 2));
    let expected_kwargs = base64::Engine::decode(&BASE64_STANDARD, VALID_MM_KWARGS_BASE64).unwrap();
    assert_eq!(feature.kwargs.as_deref(), Some(expected_kwargs.as_slice()));
    assert!(feature.is_embed.is_empty());
}

#[test]
fn preprocessed_sparse_embedding_mask_is_forwarded_to_vllm_grpc() {
    let mut features = image_features(VALID_MM_KWARGS_BASE64);
    features["mm_placeholders"]["image"][0]["offset"] = json!(0);
    features["mm_placeholders"]["image"][0]["length"] = json!(3);
    features["mm_placeholders"]["image"][0]["is_embed"] = json!([false, true, false]);
    let wire = build_generate_request(
        request_with_preprocessed_features(features),
        "request-1".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect("sparse embedding mask should be forwarded");

    let Some(pb::media_item::Source::Features(feature)) = wire.media[0].source.as_ref() else {
        panic!("expected preprocessed features")
    };
    assert_eq!(feature.is_embed, vec![false, true, false]);
}

#[test]
fn preprocessed_routing_identity_matches_inline_content() {
    let marker = image_routing_marker(VALID_MM_KWARGS_BASE64);
    let mut request = request_with_preprocessed_features(image_features(VALID_MM_KWARGS_BASE64));
    request
        .extra_args
        .as_mut()
        .and_then(serde_json::Value::as_object_mut)
        .expect("object extra_args")
        .insert("dynamo_mm_routing_hashes".to_string(), json!([marker]));
    let wire = build_generate_request(
        request,
        "request-1".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect("matching content-derived routing identity");
    let Some(pb::media_item::Source::Features(feature)) = wire.media[0].source.as_ref() else {
        panic!("expected preprocessed features")
    };
    assert_eq!(feature.identifier, marker);

    let mut mismatched =
        request_with_preprocessed_features(image_features(ALTERNATE_MM_KWARGS_BASE64));
    mismatched
        .extra_args
        .as_mut()
        .and_then(serde_json::Value::as_object_mut)
        .expect("object extra_args")
        .insert(
            "dynamo_mm_routing_hashes".to_string(),
            json!([image_routing_marker(VALID_MM_KWARGS_BASE64)]),
        );
    let error = build_generate_request(
        mismatched,
        "request-2".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect_err("routing identity from different content must be rejected");
    assert!(error.to_string().contains("does not match"));
}

#[test]
fn preprocessed_multimodal_identifier_is_bound_to_inline_content() {
    let first = build_generate_request(
        request_with_preprocessed_features(image_features(VALID_MM_KWARGS_BASE64)),
        "request-1".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect("first feature should be forwarded");
    let second = build_generate_request(
        request_with_preprocessed_features(image_features(ALTERNATE_MM_KWARGS_BASE64)),
        "request-2".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect("second feature should be forwarded");

    let cache_key = |request: &pb::GenerateRequest| match request.media[0].source.as_ref() {
        Some(pb::media_item::Source::Features(feature)) => feature.mm_hash.clone().unwrap(),
        other => panic!("expected preprocessed features, got {other:?}"),
    };
    assert_ne!(cache_key(&first), cache_key(&second));
}

#[test]
fn preprocessed_multimodal_identifier_is_scoped_by_lora() {
    let build = |lora_name: Option<&str>| {
        let mut request =
            request_with_preprocessed_features(image_features(VALID_MM_KWARGS_BASE64));
        request.routing.as_mut().unwrap().lora_name = lora_name.map(str::to_string);
        build_generate_request(
            request,
            "request-1".to_string(),
            DisaggregationMode::Aggregated,
        )
        .expect("preprocessed features should be forwarded")
    };
    fn feature(request: &pb::GenerateRequest) -> &pb::PreprocessedMediaFeatures {
        match request.media[0].source.as_ref() {
            Some(pb::media_item::Source::Features(feature)) => feature,
            other => panic!("expected preprocessed features, got {other:?}"),
        }
    }

    let base = build(None);
    let adapter_a = build(Some("adapter-a"));
    let adapter_b = build(Some("adapter-b"));
    let base_feature = feature(&base);
    let adapter_a_feature = feature(&adapter_a);
    let adapter_b_feature = feature(&adapter_b);

    assert_eq!(
        base_feature.mm_hash.as_deref(),
        Some(base_feature.identifier.as_str())
    );
    assert_eq!(adapter_a_feature.mm_hash, base_feature.mm_hash);
    assert_eq!(adapter_b_feature.mm_hash, base_feature.mm_hash);
    assert_eq!(
        adapter_a_feature.identifier,
        format!("adapter-a:{}", base_feature.identifier)
    );
    assert_eq!(
        adapter_b_feature.identifier,
        format!("adapter-b:{}", base_feature.identifier)
    );

    let marker = image_routing_marker(VALID_MM_KWARGS_BASE64);
    let mut routed_adapter =
        request_with_preprocessed_features(image_features(VALID_MM_KWARGS_BASE64));
    routed_adapter.routing.as_mut().unwrap().lora_name = Some("adapter-a".to_string());
    routed_adapter
        .extra_args
        .as_mut()
        .and_then(serde_json::Value::as_object_mut)
        .expect("object extra_args")
        .insert("dynamo_mm_routing_hashes".to_string(), json!([marker]));
    let routed_adapter = build_generate_request(
        routed_adapter,
        "request-routed-adapter".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect("adapter identity must remain scoped");
    assert_eq!(
        feature(&routed_adapter).identifier,
        adapter_a_feature.identifier
    );
}

#[test]
fn renderer_mm_metadata_is_accepted_with_complete_inline_kwargs() {
    let mut with_null = image_features(VALID_MM_KWARGS_BASE64);
    with_null["mm_metadata"] = serde_json::Value::Null;
    build_generate_request(
        request_with_preprocessed_features(with_null),
        "request-null-metadata".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect("the vLLM renderer serializes mm_metadata as null");

    let mut with_metadata = image_features(VALID_MM_KWARGS_BASE64);
    with_metadata["mm_metadata"] = json!({"image": [{"image_grid_thw": [1, 2, 3]}]});
    build_generate_request(
        request_with_preprocessed_features(with_metadata),
        "request-non-null-metadata".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect("redundant renderer metadata is allowed with complete inline kwargs");

    let mut metadata_only = image_features(VALID_MM_KWARGS_BASE64);
    metadata_only["mm_metadata"] = json!({"image": [{"image_grid_thw": [1, 2, 3]}]});
    metadata_only
        .as_object_mut()
        .expect("feature object")
        .remove("kwargs_data");
    let error = build_generate_request(
        request_with_preprocessed_features(metadata_only),
        "request-metadata-only".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect_err("renderer metadata without inline kwargs must fail closed");
    assert!(error.to_string().contains("kwargs_data"));
}

#[test]
fn preprocessed_features_reject_routing_metadata_without_payload() {
    let mut request = request();
    request
        .extra_args
        .as_mut()
        .and_then(serde_json::Value::as_object_mut)
        .expect("object extra_args")
        .insert(
            "dynamo_mm_routing_hashes".to_string(),
            json!([image_routing_marker(VALID_MM_KWARGS_BASE64)]),
        );
    let error = build_generate_request(
        request,
        "request-1".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect_err("routing metadata without features must be rejected");
    assert!(error.to_string().contains("requires preprocessed"));
}

#[test]
fn preprocessed_features_cannot_mix_with_raw_media() {
    let mut request = request_with_preprocessed_features(image_features(VALID_MM_KWARGS_BASE64));
    request.multi_modal_data = Some(std::collections::HashMap::from([(
        "image_url".to_string(),
        vec![MultimodalData::RawUrl(
            "data:image/png;base64,iVBORw0KGgo=".to_string(),
        )],
    )]));
    let error = build_generate_request(
        request,
        "request-1".to_string(),
        DisaggregationMode::Aggregated,
    )
    .expect_err("raw media and preprocessed features must not be mixed");
    assert!(error.to_string().contains("cannot be mixed"));
}

#[test]
fn frontend_router_metadata_does_not_require_engine_support() {
    let baseline = build_generate_request(
        request(),
        "request-1".to_string(),
        DisaggregationMode::Aggregated,
    )
    .unwrap();
    for (fields, is_supported) in [
        (
            json!([
                "worker_id",
                "timing",
                "completion_token_ids",
                "prompt_token_ids",
                "prompt_logprobs",
                "detailed_finish_reason",
                "stop_reason"
            ]),
            true,
        ),
        (json!(["worker_id", "engine_data"]), false),
    ] {
        let mut request = request();
        request.extra_args.as_mut().unwrap()["nvext"]["extra_fields"] = fields;
        let result = build_generate_request(
            request,
            "request-1".to_string(),
            DisaggregationMode::Aggregated,
        );
        if is_supported {
            assert_eq!(result.unwrap(), baseline);
        } else {
            assert!(result.is_err());
        }
    }
}

#[test]
fn frontend_router_metadata_rejects_non_array_fields() {
    let mut request = request();
    request.extra_args.as_mut().unwrap()["nvext"]["extra_fields"] = json!("worker_id");
    let error = build_generate_request(
        request,
        "request-1".to_string(),
        DisaggregationMode::Aggregated,
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "InvalidRequest: extra_args.nvext.extra_fields must be an array"
    );
}

#[test]
fn the_prompt_codec_writes_the_message_prost_writes() {
    use dynamo_backend_common::transport::v14::encode_prompt_request;
    use pb::generate_request::Prompt;
    use prost_v14::Message;

    // `temperature` (field 5) follows the prompt (field 4), so prost writes the prompt before
    // it. The codec writes every other field, then the prompt, each as prost writes it.
    let token_ids = pb::GenerateRequest {
        request_id: "request-1".to_string(),
        prompt: Some(Prompt::TokenIds(pb::TokenIds {
            ids: vec![1, 300, 70_000],
        })),
        temperature: Some(0.7),
        ..Default::default()
    };
    let rest = pb::GenerateRequest {
        prompt: None,
        ..token_ids.clone()
    };
    let prompt = pb::GenerateRequest {
        prompt: token_ids.prompt.clone(),
        ..Default::default()
    };
    assert_eq!(
        encode_prompt_request::<TokenIdsPrompt>(token_ids.clone()),
        [rest.encode_to_vec(), prompt.encode_to_vec()].concat()
    );

    // A text prompt is left to prost.
    let text = pb::GenerateRequest {
        prompt: Some(Prompt::Text("hello".to_string())),
        ..token_ids
    };
    assert_eq!(
        encode_prompt_request::<TokenIdsPrompt>(text.clone()),
        text.encode_to_vec()
    );
}

#[test]
fn decode_leg_forwards_only_the_actions_for_the_decode_engine() {
    let draft = KvHintAction {
        action_id: "a2".to_string(),
        action_type: "specdec.draft".to_string(),
        action_version: "1.0".to_string(),
        payload: BTreeMap::from([
            ("worker_id".to_string(), json!("7587893940424129537")),
            ("session_endpoint".to_string(), json!("10.0.0.9:49121")),
            ("transport_endpoint".to_string(), json!("10.0.0.9:49120")),
        ]),
    };
    let handoff = PrefillResult {
        disaggregated_params: json!({"remote_engine_id": "prefill-0"}),
        prompt_tokens_details: None,
    };

    let mut request = minimal_request();
    request.prefill_result = Some(handoff.clone());
    request.kv_hint = Some(KvHint::new(
        "msg-1",
        vec![kv_fetch("a1", vec![11]), draft.clone()],
    ));
    let wire =
        build_generate_request(request, "decode".into(), DisaggregationMode::Decode).unwrap();
    let hints = wire.kv_hints.expect("kv_hints");
    assert_eq!(hints.message_id, "msg-1");
    let [action] = hints.actions.as_slice() else {
        panic!("expected only the draft action, got {:?}", hints.actions);
    };
    assert_eq!(action.action_id, "a2");
    assert_eq!(action.action_type, "specdec.draft");
    assert_eq!(
        struct_to_json_v14(action.payload.clone().unwrap(), PEER, KV_HINT_PAYLOAD).unwrap(),
        json!({
            "worker_id": "7587893940424129537",
            "session_endpoint": "10.0.0.9:49121",
            "transport_endpoint": "10.0.0.9:49120",
        })
    );

    // A hint with KV cache actions only does not reach the decode engine.
    let mut request = minimal_request();
    request.prefill_result = Some(handoff);
    request.kv_hint = Some(KvHint::new("msg-2", vec![kv_fetch("a1", vec![11])]));
    let wire =
        build_generate_request(request, "decode".into(), DisaggregationMode::Decode).unwrap();
    assert_eq!(wire.kv_hints, None);
}

fn kv_fetch(action_id: &str, block_hashes: Vec<u64>) -> KvHintAction {
    KvHintAction {
        action_id: action_id.to_string(),
        action_type: "kv.fetch".to_string(),
        action_version: "1.0".to_string(),
        payload: BTreeMap::from([
            (
                "source_control_endpoint".to_string(),
                json!("tcp://127.0.0.1:23280"),
            ),
            ("block_hashes".to_string(), json!(block_hashes)),
        ]),
    }
}

#[test]
fn kv_hints_reach_vllm_without_inexact_actions() {
    let mut request = request();
    request.kv_hint = Some(KvHint::new(
        "msg-123",
        vec![
            kv_fetch("a1", vec![11, 22]),
            kv_fetch("a2", vec![11, (1 << 63) + 1]),
        ],
    ));
    let wire =
        build_generate_request(request, "hints".into(), DisaggregationMode::Aggregated).unwrap();
    let hints = wire.kv_hints.expect("kv_hints");
    assert_eq!(hints.protocol_version, "0.1");
    assert_eq!(hints.message_id, "msg-123");
    // a2's hash is above 2^53, which a Struct cannot hold exactly.
    let [action] = hints.actions.as_slice() else {
        panic!("expected only a1, got {:?}", hints.actions);
    };
    assert_eq!(action.action_id, "a1");
    assert_eq!(action.action_type, "kv.fetch");
    assert_eq!(action.action_version, "1.0");
    assert_eq!(
        struct_to_json_v14(action.payload.clone().unwrap(), PEER, KV_HINT_PAYLOAD).unwrap(),
        json!({"source_control_endpoint": "tcp://127.0.0.1:23280", "block_hashes": [11, 22]})
    );
}
