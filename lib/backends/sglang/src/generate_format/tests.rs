// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::generate_format::{ClientCodec, Encoded, RESPONSE_KEY, SglangFormat};
use axum::http::{HeaderMap, StatusCode};
use dynamo_generate_format::*;
use serde_json::{Value, json};
use std::sync::Arc;

struct Wrapped;
impl ClientCodec for Wrapped {
    fn decode_request(&self, body: &[u8]) -> Result<Option<Value>, ClientError> {
        let value: Value =
            serde_json::from_slice(body).map_err(|error| ClientError::new(error.to_string()))?;
        Ok(Some(value["request"].clone()))
    }
    fn encode_response(
        &self,
        response: &Value,
    ) -> Result<Encoded, dynamo_runtime::error::DynamoError> {
        Ok(Encoded::Replace(json!({"response": response})))
    }
    fn error_body(&self, message: &str) -> Value {
        json!({"failure": message})
    }
}

#[test]
fn native_exchange_sanitizes_compiler_aborts_in_streams_and_unary_responses() {
    let diagnostic = format!(
        "{}[04:33:48] /source tree/compiler.cc:12: invalid schema\nStack trace: private",
        "x".repeat(8192)
    );
    for stream in [false, true] {
        for (status, message, public) in [
            (
                400,
                diagnostic.as_str(),
                "Invalid structured-output constraint",
            ),
            (
                400,
                "Token ID 999999 is out of vocabulary",
                "Token ID 999999 is out of vocabulary",
            ),
            (500, diagnostic.as_str(), diagnostic.as_str()),
        ] {
            let body = json!({
                "input_ids": [1], "sampling_params": {"max_new_tokens": 2}, "stream": stream,
            })
            .to_string();
            let opened = SglangFormat::native()
                .open(ClientRequest {
                    body: body.as_bytes(),
                    headers: &HeaderMap::from_iter([(
                        axum::http::header::CONTENT_TYPE,
                        axum::http::HeaderValue::from_static("application/json"),
                    )]),
                    default_request_id: "public",
                })
                .unwrap();
            let mut bound = (opened.bind)(&crate::generate_format::testkit::worker()).unwrap();
            let response = json!({"output_ids": [], "text": "", "meta_info": {
                "finish_reason": {"type": "abort", "status_code": status,
                    "err_type": "BadRequestError", "message": message},
                "custom_metadata": {"score": 7},
            }});
            let mut expected = response.clone();
            expected["meta_info"]["finish_reason"]["message"] = json!(public);
            let output = dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput {
                engine_data: Some(Box::new(json!({RESPONSE_KEY: response}))),
                ..Default::default()
            };
            let mut emitted = Vec::new();
            bound
                .exchange
                .chunk(output, false, &mut |value| emitted.push(value.clone()))
                .unwrap();
            let finished = bound.exchange.finish().unwrap();
            if stream {
                assert_eq!(emitted, [expected]);
                assert!(finished.is_none());
            } else {
                assert!(emitted.is_empty());
                assert_eq!(finished, Some(expected));
            }
        }
    }
}

#[test]
fn catalog_format_owns_client_shape_and_reuses_native_exchange() {
    let mut registry = Registry::default();
    registry.register(Arc::new(SglangFormat::native())).unwrap();
    registry
        .register(Arc::new(SglangFormat::with_codec("wrapped", Wrapped)))
        .unwrap();
    assert!(registry.register(Arc::new(SglangFormat::native())).is_err());
    assert!(registry.get("missing").is_err());
    let format = registry.get("wrapped").unwrap();
    assert_eq!(format.capability(), crate::generate_format::CAPABILITY);
    assert_eq!(
        format.error_body(StatusCode::BAD_REQUEST, "bad"),
        json!({"failure": "bad"})
    );
    let opened = format
        .open(ClientRequest {
            body: br#"{"request":{"input_ids":[1],"sampling_params":{"max_new_tokens":2}}}"#,
            headers: &HeaderMap::new(),
            default_request_id: "public",
        })
        .unwrap();
    let mut bound = (opened.bind)(&crate::generate_format::testkit::worker_with(
        &crate::generate_format::testkit::engine_info(),
    ))
    .unwrap();
    assert_eq!(bound.request.token_ids.as_slice(), &[1]);
    assert!(bound.exchange.migration().is_ok());
    for (ids, finish) in [
        (json!([2]), Value::Null),
        (json!([3]), json!({"type":"length"})),
    ] {
        let output = crate::generate_format::inspect(
            json!({"output_ids": ids, "meta_info": {
                "id": "private", "finish_reason": finish, "custom_metadata": {"score": 7},
            }}),
            false,
        )
        .unwrap()
        .output;
        bound.exchange.chunk(output, false, &mut |_| {}).unwrap();
    }
    let response = bound.exchange.finish().unwrap().unwrap();
    assert_eq!(response["response"]["output_ids"], json!([2, 3]));
    assert_eq!(response["response"]["meta_info"]["id"], "public");
    assert_eq!(
        response["response"]["meta_info"]["custom_metadata"]["score"],
        7
    );
}

#[test]
fn codec_extends_native_field_rules_and_joins_structured_sequences() {
    use crate::generate_format::response_merge::{FieldClass, PrefillFlags, RuleSet};
    struct Structured;
    impl ClientCodec for Structured {
        fn rules(&self) -> Arc<RuleSet> {
            Arc::new(crate::generate_format::rules().extend(
                [("/meta_info/custom_scores".into(), FieldClass::Delta)],
                PrefillFlags::default(),
            ))
        }
        fn overlay_sequence(&self, path: &str, prefix: &Value, target: &mut Value) -> bool {
            if path != "/meta_info/routed_experts" {
                return crate::generate_format::Native.overlay_sequence(path, prefix, target);
            }
            let (Some(prefix), Some(target)) =
                (prefix["data"].as_array(), target["data"].as_array_mut())
            else {
                return false;
            };
            target.splice(..prefix.len().min(target.len()), prefix.iter().cloned());
            true
        }
    }
    let format = SglangFormat::with_codec("structured", Structured);
    let opened = format
        .open(ClientRequest {
            body: br#"{"input_ids":[1],"return_routed_experts":true}"#,
            headers: &HeaderMap::from_iter([(
                axum::http::header::CONTENT_TYPE,
                axum::http::HeaderValue::from_static("application/json"),
            )]),
            default_request_id: "public",
        })
        .unwrap();
    let mut bound = (opened.bind)(&crate::generate_format::testkit::worker()).unwrap();
    assert!(
        bound
            .request
            .annotations
            .iter()
            .any(|a| a == dynamo_frontend_protocols::response_merge::PREFILL_OUTPUT_ANNOTATION)
    );
    for (response, prefill) in [
        (
            json!({"meta_info":{"routed_experts":{"data":[1],"dtype":"u8"}}}),
            true,
        ),
        (
            json!({"output_ids":[2],"meta_info":{"custom_scores":[0.25]}}),
            false,
        ),
        (
            json!({"output_ids":[3],"meta_info":{"custom_scores":[0.5],"routed_experts":{"data":[0,2,3],"dtype":"u8"}}}),
            false,
        ),
    ] {
        bound
            .exchange
            .chunk(
                crate::generate_format::inspect(response, prefill)
                    .unwrap()
                    .output,
                prefill,
                &mut |_| {},
            )
            .unwrap();
    }
    let result = bound.exchange.finish().unwrap().unwrap();
    assert_eq!(result["output_ids"], json!([2, 3]));
    assert_eq!(result["meta_info"]["custom_scores"], json!([0.25, 0.5]));
    assert_eq!(
        result["meta_info"]["routed_experts"],
        json!({"data":[1,2,3],"dtype":"u8"})
    );
}

/// A retry asks prefill only for what the client still needs.
#[test]
fn migration_refreshes_prefill_annotations() {
    use dynamo_frontend_protocols::response_merge::{
        PREFILL_OUTPUT_ANNOTATION, PREFILL_OUTPUT_FIRST_ANNOTATION,
    };
    let format = SglangFormat::native();
    let info = crate::generate_format::testkit::engine_info();
    for (experts, expected) in [(false, &[][..]), (true, &[PREFILL_OUTPUT_ANNOTATION][..])] {
        let body = json!({
            "input_ids": [1, 2],
            "sampling_params": {"max_new_tokens": 4},
            "return_logprob": true,
            "logprob_start_len": 0,
            "return_routed_experts": experts,
            "stream": true,
        })
        .to_string();
        let opened = format
            .open(ClientRequest {
                body: body.as_bytes(),
                headers: &HeaderMap::from_iter([(
                    axum::http::header::CONTENT_TYPE,
                    axum::http::HeaderValue::from_static("application/json"),
                )]),
                default_request_id: "public",
            })
            .unwrap();
        let mut bound =
            (opened.bind)(&crate::generate_format::testkit::worker_with(&info)).unwrap();
        let prefill = |request: &dynamo_frontend_protocols::worker::llm_backend::PreprocessedRequest| -> Vec<String> {
            request
                .annotations
                .iter()
                .filter(|a| {
                    *a == PREFILL_OUTPUT_ANNOTATION || *a == PREFILL_OUTPUT_FIRST_ANNOTATION
                })
                .cloned()
                .collect()
        };
        assert_eq!(
            prefill(&bound.request),
            [PREFILL_OUTPUT_ANNOTATION, PREFILL_OUTPUT_FIRST_ANNOTATION]
        );
        let output = crate::generate_format::inspect(
            json!({"output_ids": [5], "meta_info": {
                "input_token_logprobs": [[-0.5, 1, null], [-0.25, 2, null]],
                "finish_reason": null,
            }}),
            false,
        )
        .unwrap()
        .output;
        bound.exchange.chunk(output, false, &mut |_| {}).unwrap();
        bound.request.annotations.push("unrelated".into());
        bound.exchange.migrate(1, &mut bound.request).unwrap();
        assert_eq!(prefill(&bound.request), expected, "experts: {experts}");
        assert!(bound.request.annotations.iter().any(|a| a == "unrelated"));
    }
}
