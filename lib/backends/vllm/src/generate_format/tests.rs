// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{convert::ResponseState, proto, test_fixtures::sequence_response};
use dynamo_backend_common::DisaggregationMode;

fn routing_metadata(
    kv_cache_block_size: u32,
    tower_connector_lora_enabled: bool,
    lora_name: Option<&str>,
) -> Worker<'_> {
    Worker {
        model: "test-model",
        engine_info: &Value::Null,
        kv_cache_block_size,
        tower_connector_lora_enabled,
        lora_name,
        supports_content_parts: true,
        requires_encoder_result: false,
        image_routing: None,
    }
}

fn project(raw: &Value, worker: &Worker<'_>) -> PreprocessedRequest {
    preprocessed_from_generate(
        serde_json::from_value(raw.clone()).unwrap(),
        worker.model,
        None,
        "resolved-request",
        worker,
    )
    .unwrap()
}

#[test]
fn causal_scoring_request_survives_the_native_format_boundary() {
    let native = dynamo_frontend_protocols::systemone::causal_scoring_request(
        &[1, 2, 3],
        &[20, 10],
        "request-cache-scope",
    )
    .unwrap();
    let body = serde_json::to_vec(&native).unwrap();
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/json"),
    );
    let opened = VllmFormat
        .open(ClientRequest {
            body: &body,
            headers: &headers,
            default_request_id: "scoring-request",
        })
        .unwrap();
    opened.validation.unwrap();
    let bound = (opened.bind)(&routing_metadata(16, false, None)).unwrap();
    let request = bound.request;
    assert_eq!(request.token_ids.as_slice(), &[1, 2, 3]);
    assert_eq!(request.stop_conditions.max_tokens, Some(1));
    let routing = request.routing.unwrap();
    assert_eq!(routing.expected_output_tokens, Some(1));
    assert_eq!(
        routing.cache_namespace.as_deref(),
        Some("request-cache-scope")
    );
    let envelope = &request.extra_args.unwrap()["vllm_tito"];
    assert_eq!(
        envelope["sampling_params"]["logprob_token_ids"],
        json!([20, 10])
    );
    assert_eq!(envelope["sampling_params"]["max_tokens"], 1);
    assert_eq!(envelope["cache_salt"], "request-cache-scope");
}

#[test]
fn generate_response_preserves_sidecar_stop_token_id() {
    let body = serde_json::to_vec(&json!({
        "token_ids": [1],
        "sampling_params": {"stop_token_ids": [7]}
    }))
    .unwrap();
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/json"),
    );
    let opened = VllmFormat
        .open(ClientRequest {
            body: &body,
            headers: &headers,
            default_request_id: "stop-request",
        })
        .unwrap();
    opened.validation.unwrap();
    let mut bound = (opened.bind)(&routing_metadata(16, false, None)).unwrap();

    let mut response = sequence_response(true, false, None);
    response
        .outputs
        .as_mut()
        .unwrap()
        .finish_info
        .as_mut()
        .unwrap()
        .stop_reason = Some(proto::finish_info::StopReason::StopTokenId(7));
    let output = ResponseState::new(&bound.request, DisaggregationMode::Aggregated)
        .convert(response)
        .unwrap()
        .unwrap();

    bound.exchange.chunk(output, false, &mut |_| {}).unwrap();
    let wire = bound.exchange.finish().unwrap().unwrap();
    assert_eq!(wire["choices"][0]["stop_reason"], 7);
}

#[test]
fn model_alias_is_canonicalized_only_when_the_client_supplies_a_model() {
    for model in [None, Some("public-alias")] {
        let mut body = json!({"token_ids":[1], "sampling_params":{}});
        if let Some(model) = model {
            body["model"] = json!(model);
        }
        let request = project(&body, &routing_metadata(16, false, None));
        let envelope = &request.extra_args.unwrap()["vllm_tito"];
        assert_eq!(
            envelope.get("model"),
            model.map(|_| json!("test-model")).as_ref()
        );
    }
}

#[test]
fn engine_fields_reach_envelope_with_resolved_id_and_cache_namespace() {
    let raw = serde_json::json!({
        "request_id": "req-forward",
        "token_ids": [1, 2],
        "sampling_params": {
            "max_tokens": 8,
            "future_sampling_field": {"nested": true}
        },
        "model": "test-model",
        "stream": true,
        "stream_options": {"include_usage": true},
        "cache_salt": "tenant-a",
        "features": {"future_feature": [1, 2, 3]},
        "priority": 7,
        "kv_transfer_params": {"remote": "worker-a"},
        "future_top_level_field": {"anything": "works"}
    });
    let preprocessed = project(&raw, &routing_metadata(16, false, None));
    assert_eq!(preprocessed.stop_conditions.max_tokens, Some(8));
    assert_eq!(preprocessed.stop_conditions.min_tokens, None);
    assert_eq!(
        preprocessed
            .routing
            .as_ref()
            .unwrap()
            .expected_output_tokens,
        Some(8)
    );
    assert_eq!(
        preprocessed.routing.as_ref().unwrap().priority,
        Some(-7),
        "vLLM lower-is-higher priority must be inverted for Dynamo routing"
    );
    assert_eq!(
        preprocessed.routing.as_ref().unwrap().priority_jump,
        Some(0.0)
    );
    assert_eq!(
        preprocessed
            .routing
            .as_ref()
            .unwrap()
            .cache_namespace
            .as_deref(),
        Some("tenant-a")
    );
    let envelope = preprocessed
        .extra_args
        .as_ref()
        .unwrap()
        .get("vllm_tito")
        .expect("vllm_tito envelope");

    let mut expected_envelope = raw;
    expected_envelope["request_id"] = serde_json::json!("resolved-request");
    let expected_token_ids = expected_envelope
        .as_object_mut()
        .and_then(|object| object.remove("token_ids"))
        .expect("token_ids in client request");
    assert_eq!(preprocessed.token_ids.as_slice(), &[1, 2]);
    assert_eq!(expected_token_ids, serde_json::json!([1, 2]));
    assert_eq!(envelope, &expected_envelope);
    assert!(envelope.get("token_ids").is_none());
}

#[test]
fn multimodal_routing_matches_worker_events_and_preserves_execution_payload() {
    let hash_a = "a".repeat(64);
    let hash_b = "b".repeat(64);
    let raw = serde_json::json!({
        "token_ids": [10, 11, 12, 12, 12, 15, 16, 12, 12, 19],
        "sampling_params": {},
        "features": {
            "mm_hashes": {"image": [hash_a, hash_b]},
            "mm_placeholders": {"image": [
                {"offset": 2, "length": 3},
                {"offset": 7, "length": 2}
            ]},
            "kwargs_data": {"image": ["b3BhcXVlLWE=", "b3BhcXVlLWI="]}
        }
    });
    let preprocessed = project(&raw, &routing_metadata(4, false, None));

    let hash_a = dynamo_kv_hashing::multimodal::hash_mm_identifier(&preprocessed_mm_identifier(
        "image",
        b"opaque-a",
    ))
    .expect("content-derived hash");
    let hash_b = dynamo_kv_hashing::multimodal::hash_mm_identifier(&preprocessed_mm_identifier(
        "image",
        b"opaque-b",
    ))
    .expect("content-derived hash");
    let pad_a = dynamo_kv_hashing::multimodal::pad_value_for_mm_hash(hash_a);
    let pad_b = dynamo_kv_hashing::multimodal::pad_value_for_mm_hash(hash_b);
    let mm = preprocessed
        .mm_routing_info
        .as_ref()
        .expect("multimodal routing projection");
    assert_eq!(
        mm.routing_token_ids,
        vec![10, 11, pad_a, pad_a, pad_a, 15, 16, pad_b, pad_b, 19, 0, 0]
    );
    assert!(mm.block_mm_infos.is_empty());
    assert_eq!(mm.expanded_prompt_len, 10);

    assert_eq!(
        preprocessed.token_ids.as_slice(),
        &[10, 11, 12, 12, 12, 15, 16, 12, 12, 19]
    );
    let envelope = preprocessed
        .extra_args
        .as_ref()
        .unwrap()
        .get("vllm_tito")
        .expect("vllm_tito envelope");
    assert_eq!(envelope["features"], raw["features"]);
    assert_eq!(
        preprocessed
            .extra_args
            .as_ref()
            .unwrap()
            .get("dynamo_mm_routing_hashes"),
        Some(&serde_json::json!([
            dynamo_frontend_protocols::worker::preprocessed_mm_routing_hash("image", b"opaque-a"),
            dynamo_frontend_protocols::worker::preprocessed_mm_routing_hash("image", b"opaque-b")
        ]))
    );

    // A frontend-approved, marker-form hash must produce the same KV hash
    // on the request and event paths.
    let mm_identifier = "1234567890abcdef".repeat(4);
    let request: GenerateRequest = serde_json::from_value(serde_json::json!({
        "token_ids": [10, 99, 99, 20],
        "sampling_params": {},
        "features": {
            "mm_hashes": {"image": [mm_identifier.clone()]},
            "mm_placeholders": {"image": [{"offset": 1, "length": 2}]},
            "kwargs_data": {"image": ["cm91dGluZy1h"]}
        }
    }))
    .expect("deserialize request");
    let preprocessed = preprocessed_from_generate(
        request,
        "test-model",
        None,
        "resolved-request",
        &routing_metadata(4, false, None),
    )
    .expect("build request");
    let routing = preprocessed
        .mm_routing_info
        .as_ref()
        .expect("base request keeps exact MM routing");
    let request_hashes = dynamo_kv_hashing::routing::compute_block_hash_for_seq(
        &routing.routing_token_ids,
        4,
        dynamo_kv_hashing::routing::BlockHashOptions::default(),
    );
    let marked_identifier = preprocessed
        .extra_args
        .as_ref()
        .unwrap()
        .get("dynamo_mm_routing_hashes")
        .and_then(serde_json::Value::as_array)
        .and_then(|hashes| hashes.first())
        .and_then(serde_json::Value::as_str)
        .expect("frontend-approved marked MM hash")
        .to_string();
    let event_mm_info =
        dynamo_kv_events::zmq_wire::extra_keys_to_block_mm_infos(Some(vec![Some(vec![
            dynamo_kv_events::zmq_wire::ExtraKeyItem::HashWithUnsignedOffset((
                marked_identifier,
                1,
            )),
        ])]))
        .expect("parse canonical offset-bearing MM extra key")
        .into_iter()
        .next()
        .flatten()
        .expect("block MM metadata");
    let event_block = dynamo_kv_events::zmq_wire::create_stored_block_from_parts(
        4,
        7,
        &[10, 99, 99, 20],
        dynamo_kv_events::zmq_wire::StoredBlockOptions {
            mm_extra_info: Some(event_mm_info),
            image_token_id: Some(99),
            ..Default::default()
        },
    );

    assert_eq!(request_hashes[0], event_block.tokens_hash);
}

#[test]
fn sparse_and_ambiguous_multimodal_layouts_are_handled() {
    let mm_identifier = "opaque-renderer-image-0";
    let request: GenerateRequest = serde_json::from_value(serde_json::json!({
        "token_ids": [10, 99, 42, 99, 20],
        "sampling_params": {},
        "features": {
            "mm_hashes": {"image": [mm_identifier]},
            "mm_placeholders": {"image": [{
                "offset": 1,
                "length": 3,
                "is_embed": [true, false, true]
            }]},
            "kwargs_data": {"image": ["c3BhcnNl"]}
        }
    }))
    .expect("deserialize request");
    let routing = generate_mm_routing_info(&request, 5)
        .expect("valid sparse MM routing metadata")
        .expect("MM routing projection");
    let mm_hash = dynamo_kv_hashing::multimodal::hash_mm_identifier(&preprocessed_mm_identifier(
        "image", b"sparse",
    ))
    .expect("content-derived identifier");
    let pad = dynamo_kv_hashing::multimodal::pad_value_for_mm_hash(mm_hash);
    assert_eq!(routing.info.routing_token_ids, vec![10, pad, 42, pad, 20]);

    for (name, token_ids, features, expected_error) in [
        (
            "missing sparse mask",
            serde_json::json!([10, 99, 42, 99, 20]),
            serde_json::json!({
                "mm_hashes": {"image": ["image-0"]},
                "mm_placeholders": {"image": [{"offset": 1, "length": 3}]},
                "kwargs_data": {"image": ["c3BhcnNl"]}
            }),
            "mixed multimodal placeholder spans require is_embed",
        ),
        (
            "undeclared image token",
            serde_json::json!([99, 10, 99, 99, 20]),
            serde_json::json!({
                "mm_hashes": {"image": ["image-0"]},
                "mm_placeholders": {"image": [{"offset": 2, "length": 2}]},
                "kwargs_data": {"image": ["c3BhcnNl"]}
            }),
            "image tokens must be covered by multimodal placeholder ranges",
        ),
        (
            "ambiguous sparse object order",
            serde_json::json!([10, 99, 42, 99, 20, 99, 30]),
            serde_json::json!({
                "mm_hashes": {"image": ["image-a", "image-b"]},
                "mm_placeholders": {"image": [
                    {"offset": 1, "length": 3, "is_embed": [true, false, true]},
                    {"offset": 5, "length": 1}
                ]},
                "kwargs_data": {"image": ["c3BhcnNlLWE=", "c3BhcnNlLWI="]}
            }),
            "sparse multimodal layout cannot be normalized exactly by worker events",
        ),
    ] {
        let request: GenerateRequest = serde_json::from_value(serde_json::json!({
            "token_ids": token_ids,
            "sampling_params": {},
            "features": features,
        }))
        .expect("deserialize request");

        assert_eq!(
            generate_mm_routing_info(&request, 7)
                .expect_err("ambiguous layout must disable exact routing"),
            expected_error,
            "{name}"
        );
    }
}

#[test]
fn invalid_or_unsupported_multimodal_metadata_falls_back_safely() {
    for (name, token_ids, features, expected_error) in [
        (
            "unrelated features",
            serde_json::json!([1, 2, 3, 4]),
            serde_json::json!({"future_feature": [1, 2, 3]}),
            None,
        ),
        (
            "malformed hashes",
            serde_json::json!([1, 2, 3, 4]),
            serde_json::json!({"mm_hashes": ["not-an-object"]}),
            Some("features.mm_hashes must be a JSON object"),
        ),
        (
            "empty identifier",
            serde_json::json!([1, 2, 3, 4]),
            serde_json::json!({
                "mm_hashes": {"image": [""]},
                "mm_placeholders": {"image": [{"offset": 1, "length": 2}]},
                "kwargs_data": {"image": ["opaque"]}
            }),
            Some("multimodal hashes must be non-empty strings"),
        ),
        (
            "overlapping placeholders",
            serde_json::json!([9, 9, 9, 4]),
            serde_json::json!({
                "mm_hashes": {"image": ["a".repeat(64), "b".repeat(64)]},
                "mm_placeholders": {"image": [
                    {"offset": 0, "length": 2},
                    {"offset": 1, "length": 2}
                ]},
                "kwargs_data": {"image": ["YQ==", "Yg=="]}
            }),
            Some("multimodal placeholder ranges must not overlap"),
        ),
        (
            "unsupported modality",
            serde_json::json!([1, 2, 3, 4]),
            serde_json::json!({
                "mm_hashes": {"audio": ["audio-0"]},
                "mm_placeholders": {"audio": [{"offset": 1, "length": 2}]},
                "kwargs_data": {"audio": ["YQ=="]}
            }),
            Some("exact /generate MM routing currently supports image placeholders only"),
        ),
        (
            "unpaired image metadata",
            serde_json::json!([1, 2, 3, 4]),
            serde_json::json!({
                "mm_hashes": {"image": ["image-0"]},
                "mm_placeholders": {},
                "kwargs_data": {"image": ["YQ=="]}
            }),
            Some("image hashes, placeholders, and kwargs_data must all be present"),
        ),
        (
            "unequal item counts",
            serde_json::json!([1, 2, 3, 4]),
            serde_json::json!({
                "mm_hashes": {"image": ["image-0", "image-1"]},
                "mm_placeholders": {"image": [{"offset": 1, "length": 2}]},
                "kwargs_data": {"image": ["YQ==", "Yg=="]}
            }),
            Some("image hashes, placeholders, and kwargs_data must have equal lengths"),
        ),
        (
            "out-of-order placeholders",
            serde_json::json!([99, 99, 3, 99]),
            serde_json::json!({
                "mm_hashes": {"image": ["late", "early"]},
                "mm_placeholders": {"image": [
                    {"offset": 3, "length": 1},
                    {"offset": 0, "length": 2}
                ]},
                "kwargs_data": {"image": ["YQ==", "Yg=="]}
            }),
            Some("multimodal placeholders must be ordered by offset"),
        ),
    ] {
        let raw = serde_json::json!({
            "token_ids": token_ids,
            "sampling_params": {},
            "features": features,
        });
        let request: GenerateRequest =
            serde_json::from_value(raw.clone()).expect("deserialize request");
        match expected_error {
            Some(error) => assert_eq!(
                generate_mm_routing_info(&request, 4).unwrap_err(),
                error,
                "{name}"
            ),
            None => assert!(
                generate_mm_routing_info(&request, 4).unwrap().is_none(),
                "{name}"
            ),
        }
        let expected_token_ids = request.token_ids.clone();

        let preprocessed = preprocessed_from_generate(
            request,
            "test-model",
            None,
            "resolved-request",
            &routing_metadata(4, false, None),
        )
        .expect("invalid routing metadata must not reject execution");

        assert!(preprocessed.mm_routing_info.is_none(), "{name}");
        assert_eq!(
            preprocessed.token_ids.as_slice(),
            expected_token_ids,
            "{name}"
        );
        let envelope = preprocessed
            .extra_args
            .as_ref()
            .unwrap()
            .get("vllm_tito")
            .expect("vllm_tito envelope");
        assert_eq!(envelope["features"], raw["features"], "{name}");
        assert!(
            preprocessed
                .extra_args
                .as_ref()
                .unwrap()
                .get("dynamo_mm_routing_hashes")
                .is_none(),
            "{name}"
        );
    }

    let raw = serde_json::json!({
        "token_ids": [10, 99, 99, 20],
        "sampling_params": {},
        "features": {
            "mm_hashes": {"image": ["image-0"]},
            "mm_placeholders": {"image": [{"offset": 1, "length": 2}]},
            "kwargs_data": {"image": ["YmFzZS1pbWFnZQ=="]}
        }
    });
    let base_request: GenerateRequest =
        serde_json::from_value(raw.clone()).expect("deserialize base request");
    let base = preprocessed_from_generate(
        base_request,
        "test-model",
        None,
        "resolved-request",
        &routing_metadata(4, true, None),
    )
    .expect("build base request");
    assert!(
        base.mm_routing_info.is_some(),
        "the worker setting alone does not activate adapter-scoped MM identity"
    );

    for tower_connector_lora_enabled in [false, true] {
        let adapter_request: GenerateRequest =
            serde_json::from_value(raw.clone()).expect("deserialize adapter request");
        let adapter = preprocessed_from_generate(
            adapter_request,
            "adapter-a",
            None,
            "resolved-request",
            &routing_metadata(4, tower_connector_lora_enabled, Some("adapter-a")),
        )
        .expect("build adapter request");
        assert!(adapter.mm_routing_info.is_none());
        assert_eq!(
            adapter.routing.as_ref().unwrap().lora_name.as_deref(),
            Some("adapter-a")
        );
        assert!(
            adapter
                .extra_args
                .as_ref()
                .unwrap()
                .get("dynamo_mm_routing_hashes")
                .is_none()
        );
        let envelope = adapter
            .extra_args
            .as_ref()
            .unwrap()
            .get("vllm_tito")
            .expect("vllm_tito envelope");
        assert_eq!(envelope["features"], raw["features"]);
    }
}

#[test]
fn routing_preserves_bounds_rank_and_priority() {
    for (sampling, max, min) in [
        (json!({}), None, None),
        (json!({"min_tokens": 0}), None, Some(0)),
        (json!({"max_tokens": 8, "min_tokens": 2}), Some(8), Some(2)),
    ] {
        for (priority, expected) in [(7, -7), (-7, 7), (i32::MIN, i32::MAX)] {
            let request = serde_json::from_value(json!({
                "token_ids": [1, 2], "sampling_params": sampling, "priority": priority,
            }))
            .unwrap();
            let request = preprocessed_from_generate(
                request,
                "test-model",
                Some(3),
                "req",
                &routing_metadata(16, false, None),
            )
            .unwrap();
            assert_eq!(request.stop_conditions.max_tokens, max);
            assert_eq!(request.stop_conditions.min_tokens, min);
            let routing = request.routing.unwrap();
            assert_eq!(routing.expected_output_tokens, max);
            assert_eq!(routing.dp_rank, Some(3));
            assert_eq!(routing.priority, Some(expected));
            assert_eq!(routing.priority_jump, Some(expected.max(0) as f64));
        }
    }
}

#[test]
fn generate_projects_training_text_controls() {
    let request: GenerateRequest = serde_json::from_value(serde_json::json!({
        "token_ids": [1, 2],
        "sampling_params": {
            "temperature": 0.25,
            "top_p": 0.9,
            "top_k": -1,
            "min_p": 0.05,
            "seed": 23,
            "max_tokens": 8,
            "min_tokens": 2,
            "presence_penalty": 0.1,
            "frequency_penalty": 0.2,
            "repetition_penalty": 1.1,
            "stop_token_ids": [7, 8],
            "ignore_eos": true,
            "logprobs": 1,
            "prompt_logprobs": 1,
            "skip_reading_prefix_cache": false,
            "skip_special_tokens": false
        },
        "kv_transfer_params": {
            "connector_data": {"block_ids": [1, 2]}
        },
        "model": "test-model"
    }))
    .expect("deserialize request");

    let preprocessed = preprocessed_from_generate(
        request,
        "test-model",
        None,
        "resolved-request",
        &routing_metadata(16, false, None),
    )
    .expect("build request");

    assert_eq!(preprocessed.sampling_options.temperature, Some(0.25));
    assert_eq!(preprocessed.sampling_options.top_p, Some(0.9));
    assert_eq!(preprocessed.sampling_options.top_k, Some(-1));
    assert_eq!(preprocessed.sampling_options.min_p, Some(0.05));
    assert_eq!(preprocessed.sampling_options.seed, Some(23));
    assert_eq!(preprocessed.sampling_options.presence_penalty, Some(0.1));
    assert_eq!(preprocessed.sampling_options.frequency_penalty, Some(0.2));
    assert_eq!(preprocessed.sampling_options.repetition_penalty, Some(1.1));
    assert_eq!(preprocessed.stop_conditions.max_tokens, Some(8));
    assert_eq!(preprocessed.stop_conditions.min_tokens, Some(2));
    assert_eq!(
        preprocessed.stop_conditions.stop_token_ids,
        Some(vec![7, 8])
    );
    assert_eq!(preprocessed.stop_conditions.ignore_eos, Some(true));
    assert_eq!(preprocessed.output_options.logprobs, Some(1));
    assert_eq!(preprocessed.output_options.prompt_logprobs, Some(1));
    assert_eq!(
        preprocessed
            .extra_args
            .as_ref()
            .unwrap()
            .get("skip_reading_prefix_cache"),
        Some(&serde_json::Value::Bool(false))
    );
    assert_eq!(
        preprocessed
            .extra_args
            .as_ref()
            .unwrap()
            .get("kv_transfer_params"),
        Some(&serde_json::json!({"connector_data": {"block_ids": [1, 2]}}))
    );
    assert_eq!(
        preprocessed
            .extra_args
            .as_ref()
            .unwrap()
            .get("vllm_tito")
            .and_then(|tito| tito.get("sampling_params"))
            .and_then(|sampling| sampling.get("top_k")),
        Some(&serde_json::json!(-1))
    );
    assert_eq!(preprocessed.output_options.skip_special_tokens, Some(false));
}

#[test]
fn content_parts_become_the_workers_multimodal_input() {
    let screenshot = "data:image/png;base64,AAAA";
    let raw = json!({
        "token_ids": [1, 2, 3],
        "sampling_params": {},
        "content_parts": [
            {"type": "image_url", "url": screenshot},
            {"type": "image_url", "uuid": "seen-before"},
            {"type": "image_url", "url": "https://example.com/a.png"},
        ],
        "return_token_ids": true,
    });
    let preprocessed = project(&raw, &routing_metadata(16, false, None));

    let envelope = &preprocessed.extra_args.as_ref().unwrap()["vllm_tito"];
    assert!(
        envelope.get("content_parts").is_none(),
        "media must reach the worker as multimodal input, not in the opaque envelope"
    );
    assert_eq!(envelope["return_token_ids"], json!(true));
    assert_eq!(
        serde_json::to_value(preprocessed.multi_modal_data.as_ref().unwrap()).unwrap(),
        json!({"image_url": [
            {"Url": screenshot},
            {"UuidOnly": "seen-before"},
            {"Url": "https://example.com/a.png"},
        ]})
    );
    assert_eq!(
        preprocessed.multi_modal_uuids,
        Some(std::collections::HashMap::from([(
            "image_url".to_string(),
            vec![
                data_url_identity(screenshot),
                Some("seen-before".to_string()),
                None,
            ],
        )]))
    );

    // Older workers would drop the media and answer without it.
    let old_worker = Worker {
        supports_content_parts: false,
        ..routing_metadata(16, false, None)
    };
    let request = serde_json::from_value(raw).unwrap();
    assert!(preprocessed_from_generate(request, "test-model", None, "id", &old_worker).is_err());
}

/// The chat preprocessor's image routing for a model that expands each image
/// placeholder (99) to three image tokens.
struct ThreeTokensPerImage;

impl dynamo_generate_format::ImageRouting for ThreeTokensPerImage {
    fn project(&self, token_ids: &[u32], data_urls: &[&str]) -> Option<ImageRoutingProjection> {
        let mm_hashes: Vec<u64> = data_urls
            .iter()
            .map(|url| xxhash_rust::xxh3::xxh3_64(url.as_bytes()))
            .collect();
        let mut images = mm_hashes.iter();
        let mut routing_token_ids = Vec::new();
        for &token_id in token_ids {
            if token_id == 99 {
                let pad = dynamo_kv_hashing::multimodal::pad_value_for_mm_hash(*images.next()?);
                routing_token_ids.extend([pad; 3]);
            } else {
                routing_token_ids.push(token_id);
            }
        }
        if images.next().is_some() {
            return None;
        }
        let expanded_prompt_len = routing_token_ids.len();
        routing_token_ids.resize(expanded_prompt_len.div_ceil(4) * 4, 0);
        Some(ImageRoutingProjection {
            info: MmRoutingInfo {
                routing_token_ids,
                block_mm_infos: Vec::new(),
                expanded_prompt_len,
            },
            mm_hashes,
        })
    }
}

#[test]
fn content_parts_routing_matches_worker_events_and_preserves_execution_payload() {
    let image_a = "data:image/png;base64,QUFBQQ==";
    let image_b = "data:image/png;base64,QkJCQg==";
    let raw = json!({
        "token_ids": [10, 99, 11, 12, 99, 13, 14, 15],
        "sampling_params": {},
        "content_parts": [
            {"type": "image_url", "url": image_a},
            {"type": "image_url", "url": image_b},
        ],
    });
    let routing = ThreeTokensPerImage;
    let worker = Worker {
        image_routing: Some(&routing),
        ..routing_metadata(4, false, None)
    };
    let routed = project(&raw, &worker);
    let unrouted = project(&raw, &routing_metadata(4, false, None));

    assert_eq!(routed.token_ids, unrouted.token_ids);
    assert_eq!(
        serde_json::to_value(&routed.multi_modal_data).unwrap(),
        serde_json::to_value(&unrouted.multi_modal_data).unwrap()
    );
    assert_eq!(routed.multi_modal_order, unrouted.multi_modal_order);
    assert_eq!(
        routed.extra_args.as_ref().unwrap()["vllm_tito"],
        unrouted.extra_args.as_ref().unwrap()["vllm_tito"]
    );
    // Each image's cache identity is its routing hash, not the derived uuid.
    assert!(routed.multi_modal_uuids.is_none());
    let mm_hashes: Vec<String> = [image_a, image_b]
        .iter()
        .map(|url| format!("{:016x}", xxhash_rust::xxh3::xxh3_64(url.as_bytes())))
        .collect();
    assert_eq!(
        routed.extra_args.as_ref().unwrap()["mm_hashes"],
        json!(mm_hashes)
    );

    // The worker expands each placeholder and tags each block's images with
    // the forwarded hash. Block 3 holds the end of the second image.
    let worker_prompt = [10, 99, 99, 99, 11, 12, 99, 99, 99, 13, 14, 15];
    let block_images = [vec![0], vec![1], vec![1]];
    let mm = routed
        .mm_routing_info
        .as_ref()
        .expect("content_parts routing");
    assert_eq!(mm.expanded_prompt_len, worker_prompt.len());
    let request_hashes = dynamo_kv_hashing::routing::compute_block_hash_for_seq(
        &mm.routing_token_ids,
        4,
        dynamo_kv_hashing::routing::BlockHashOptions::default(),
    );
    assert_eq!(request_hashes.len(), block_images.len());
    for (index, (tokens, images)) in worker_prompt.chunks(4).zip(&block_images).enumerate() {
        let extra_keys = images
            .iter()
            .map(|&image| {
                dynamo_kv_events::zmq_wire::ExtraKeyItem::HashWithUnsignedOffset((
                    format!("{}{}", mm_hashes[image], "0".repeat(48)),
                    0,
                ))
            })
            .collect();
        let mm_extra_info =
            dynamo_kv_events::zmq_wire::extra_keys_to_block_mm_infos(Some(vec![Some(extra_keys)]))
                .and_then(|infos| infos.into_iter().next().flatten());
        let event_block = dynamo_kv_events::zmq_wire::create_stored_block_from_parts(
            4,
            index as u64,
            tokens,
            dynamo_kv_events::zmq_wire::StoredBlockOptions {
                mm_extra_info,
                image_token_id: Some(99),
                ..Default::default()
            },
        );
        assert_eq!(
            request_hashes[index], event_block.tokens_hash,
            "block {index}"
        );
    }

    let image_identity = format!(
        "xxh3-128:{:032x}",
        xxhash_rust::xxh3::xxh3_128(image_a.as_bytes())
    );
    let mixed = project(
        &json!({
            "token_ids": [10, 99, 11, 99],
            "sampling_params": {},
            "content_parts": [
                {"type": "image_url", "url": image_a},
                {"type": "image_url", "url": "https://example.com/b.png"},
            ],
        }),
        &worker,
    );
    assert!(mixed.mm_routing_info.is_none());
    assert_eq!(
        mixed.multi_modal_uuids.as_ref().unwrap()["image_url"],
        vec![Some(image_identity.clone()), None]
    );
    assert_eq!(
        unrouted.multi_modal_uuids.as_ref().unwrap()["image_url"][0],
        Some(image_identity)
    );

    // These keep token-only routing.
    let remote = "https://example.com/a.png";
    for (name, token_ids, parts, block_size, lora_name) in [
        (
            "LoRA",
            json!([10, 99]),
            json!([{"type": "image_url", "url": image_a}]),
            4,
            Some("adapter"),
        ),
        (
            "no KV routing",
            json!([10, 99]),
            json!([{"type": "image_url", "url": image_a}]),
            0,
            None,
        ),
        (
            "remote URL",
            json!([10, 99]),
            json!([{"type": "image_url", "url": remote}]),
            4,
            None,
        ),
        (
            "uuid only",
            json!([10, 99]),
            json!([{"type": "image_url", "uuid": "seen"}]),
            4,
            None,
        ),
        (
            "client uuid",
            json!([10, 99]),
            json!([{"type": "image_url", "url": image_a, "uuid": "mine"}]),
            4,
            None,
        ),
        (
            "mixed media",
            json!([10, 99, 99]),
            json!([
                {"type": "image_url", "url": image_a},
                {"type": "video_url", "url": "data:video/mp4;base64,AAAA"},
            ]),
            4,
            None,
        ),
        (
            "projection unavailable",
            json!([10, 11]),
            json!([{"type": "image_url", "url": image_a}]),
            4,
            None,
        ),
    ] {
        let raw = json!({"token_ids": token_ids, "sampling_params": {}, "content_parts": parts});
        let hooked = Worker {
            image_routing: Some(&routing),
            ..routing_metadata(block_size, false, lora_name)
        };
        let routed = project(&raw, &hooked);
        let unrouted = project(&raw, &routing_metadata(block_size, false, lora_name));
        assert!(routed.mm_routing_info.is_none(), "{name}");
        assert!(
            routed
                .extra_args
                .as_ref()
                .unwrap()
                .get("mm_hashes")
                .is_none(),
            "{name}"
        );
        assert_eq!(
            routed.multi_modal_uuids, unrouted.multi_modal_uuids,
            "{name}"
        );
        assert_eq!(routed.extra_args, unrouted.extra_args, "{name}");
    }

    // Fallback identities must not enable image-token rewriting in KV events.
    let worker_tokens = [10, 99, 99, 11];
    let fallback_hash = dynamo_kv_hashing::routing::compute_block_hash_for_seq(
        &worker_tokens,
        4,
        dynamo_kv_hashing::routing::BlockHashOptions::default(),
    )[0];
    for request in [&unrouted, &mixed] {
        let uuid = request.multi_modal_uuids.as_ref().unwrap()["image_url"][0]
            .as_ref()
            .unwrap();
        let mm_extra_info =
            dynamo_kv_events::zmq_wire::extra_keys_to_block_mm_infos(Some(vec![Some(vec![
                dynamo_kv_events::zmq_wire::ExtraKeyItem::HashWithUnsignedOffset((uuid.clone(), 0)),
            ])]))
            .and_then(|infos| infos.into_iter().next().flatten());
        let event_block = dynamo_kv_events::zmq_wire::create_stored_block_from_parts(
            4,
            0,
            &worker_tokens,
            dynamo_kv_events::zmq_wire::StoredBlockOptions {
                mm_extra_info,
                image_token_id: Some(99),
                ..Default::default()
            },
        );
        assert_eq!(event_block.tokens_hash, fallback_hash);
    }
}
