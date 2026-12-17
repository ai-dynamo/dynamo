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

fn bind_native(body: &Value, requires_encoder_result: bool) -> Result<Bound, ClientError> {
    let worker = Worker {
        requires_encoder_result,
        ..crate::generate_format::testkit::worker()
    };
    bind_native_to(body, &worker)
}

fn bind_native_to(body: &Value, worker: &Worker<'_>) -> Result<Bound, ClientError> {
    let opened = SglangFormat::native().open(ClientRequest {
        body: &serde_json::to_vec(body).unwrap(),
        headers: &HeaderMap::from_iter([(
            axum::http::header::CONTENT_TYPE,
            axum::http::HeaderValue::from_static("application/json"),
        )]),
        default_request_id: "public",
    })?;
    opened.validation?;
    (opened.bind)(worker)
}

#[test]
fn encoder_generate_projects_ordered_images_and_retains_token_ids() {
    let first = "data:image/png;base64,AQ==";
    let second = "data:image/jpeg;base64,Ag==";
    let ids = [11, 151655, 12, 151655, 13];
    let req = bind_native(
        &json!({
            "input_ids": ids, "image_data": [first, second],
            "sampling_params": {"max_new_tokens": 5}, "rid": "original"
        }),
        true,
    )
    .unwrap()
    .request;
    assert_eq!(req.token_ids.as_slice(), ids);
    assert_eq!(
        serde_json::to_value(req.multi_modal_data.as_ref().unwrap()).unwrap(),
        json!({"image_url": [{"Url": first}, {"Url": second}]})
    );
    let payload = &req.extra_args.as_ref().unwrap()[crate::generate_format::PAYLOAD_KEY];
    assert!(payload.get("image_data").is_none());
    assert_eq!(payload["sampling_params"]["max_new_tokens"], 5);
    // One image as rendered by moonshotai/Kimi-VL-A3B-Instruct.
    let kimi_media_ids = [163602, 4017, 163603, 163605, 163604];
    let one = bind_native(
        &json!({"input_ids":kimi_media_ids, "image_data":first}),
        true,
    )
    .unwrap();
    assert_eq!(one.request.token_ids.as_slice(), kimi_media_ids);
    assert_eq!(one.request.multi_modal_data.unwrap()["image_url"].len(), 1);
}

#[test]
fn encoder_generate_bypasses_text_and_legacy_generate_preserves_opaque_media() {
    for media in [Value::Null, json!([])] {
        let req = bind_native(&json!({"input_ids": [1], "image_data": media}), true).unwrap();
        assert!(req.request.multi_modal_data.is_none());
    }
    let legacy = json!({
        "input_ids":[1], "image_data":[{"url":"/native/file.png"}],
        "audio_data":"native-audio", "images_config":{"detail":"high"}
    });
    let req = bind_native(&legacy, false).unwrap().request;
    assert!(req.multi_modal_data.is_none());
    let payload = &req.extra_args.as_ref().unwrap()[crate::generate_format::PAYLOAD_KEY];
    for key in ["image_data", "audio_data", "images_config"] {
        assert_eq!(payload[key], legacy[key]);
    }
}

#[test]
fn encoder_generate_rejects_invalid_sources_and_processor_overrides() {
    let image = "data:image/png;base64,AQ==";
    for fields in [
        json!({"image_data": [[image]]}),
        json!({"image_data": 7}),
        json!({"image_data": "file:///native/file.png"}),
        json!({"image_data": image, "audio_data": ["sound"]}),
        json!({"video_data": "video"}),
        json!({"image_data": image, "images_config":{"width":1024}}),
        json!({"video_data": image, "video_config":{"fps":2}}),
        json!({"image_data": image, "mm_processor_kwargs":{"size":42}}),
        json!({"image_data": image, "modalities":["image"]}),
        // SGLang would ignore the hashes beside the encoder handoff.
        json!({"image_data": image, "mm_hashes":["ab"]}),
    ] {
        let mut body = fields;
        body["input_ids"] = json!([1]);
        assert!(bind_native(&body, true).is_err(), "{body}");
    }
}

/// The encoder handoff checks a media URL with the frontend's media URL
/// policy, which is the one of `dynamo-multimodal`, under
/// `DYN_MM_ALLOW_INTERNAL` and `DYN_MM_ALLOW_REMOTE_URLS`. It reads the two
/// switches for each request.
#[test]
fn encoder_generate_checks_urls_with_the_media_url_policy() {
    const CHILD: &str = "DYNAMO_SGLANG_MEDIA_URL_POLICY_TEST_CHILD";
    const ALLOW_INTERNAL: &str = "DYN_MM_ALLOW_INTERNAL";
    const ALLOW_REMOTE_URLS: &str = "DYN_MM_ALLOW_REMOTE_URLS";
    if std::env::var_os(CHILD).is_none() {
        // The test sets the switches, so it runs alone, in a child process
        // that starts without them.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "generate_format::tests::encoder_generate_checks_urls_with_the_media_url_policy",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env_remove(ALLOW_INTERNAL)
            .env_remove(ALLOW_REMOTE_URLS)
            .output()
            .unwrap();
        assert!(
            output.status.success()
                && String::from_utf8_lossy(&output.stdout).contains("running 1 test"),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        return;
    }

    let bind = |url: &str| bind_native(&json!({"input_ids": [1], "image_data": url}), true);
    // The HTTP 400 message of a refused URL.
    let refusal = |url: &str| {
        let Err(error) = bind(url) else {
            panic!("{url} was accepted");
        };
        assert_eq!(error.status, StatusCode::BAD_REQUEST, "{url}");
        assert!(
            !error.message.contains("secret"),
            "{url}: {}",
            error.message
        );
        error.message
    };

    let allowed = "https://example.com/image.png";
    let internal = "http://127.0.0.1:8080/image.png";
    let with_credentials = "https://user:secret@example.com/image.png";
    let bound = bind(allowed).unwrap();
    assert_eq!(
        serde_json::to_value(bound.request.multi_modal_data.as_ref().unwrap()).unwrap(),
        json!({"image_url": [{"Url": allowed}]})
    );
    for (url, reason) in [
        (internal, "Direct IP access is not allowed"),
        ("https://example.com:8443/image.png", "Direct port access"),
        ("https://localhost/image.png", "blocked"),
        // Refused since the policy is the crate's.
        ("https://media.internal/image.png", "blocked"),
        (with_credentials, "credentials"),
    ] {
        let message = refusal(url);
        assert!(message.contains(reason), "{url}: {message}");
    }

    // A switch that changes applies to the next request.
    // SAFETY: this process runs only this test, so no other thread reads or
    // writes the environment.
    unsafe { std::env::set_var(ALLOW_INTERNAL, "1") };
    for url in [internal, "https://media.internal/image.png"] {
        assert!(bind(url).is_ok(), "{url}");
    }
    assert!(refusal(with_credentials).contains("credentials"));

    // SAFETY: as above.
    unsafe { std::env::set_var(ALLOW_REMOTE_URLS, "0") };
    for url in [allowed, internal] {
        let message = refusal(url);
        assert!(message.contains("DYN_MM_ALLOW_REMOTE_URLS=0"), "{message}");
    }
    assert!(bind("data:image/png;base64,AQ==").is_ok());
}

#[test]
fn encoder_generate_caps_data_urls_whatever_the_case_of_their_scheme() {
    let small = "DATA:image/png;base64,AQ==";
    let bound = bind_native(&json!({"input_ids": [1], "image_data": small}), true).unwrap();
    assert_eq!(
        bound.request.multi_modal_data.unwrap()["image_url"].len(),
        1
    );

    // Just over the default cap of DYN_MM_MAX_DATA_URL_MB.
    let payload = "A".repeat(16 * 1024 * 1024);
    for scheme in ["data:", "DATA:", " Data:"] {
        let body = json!({
            "input_ids": [1],
            "image_data": format!("{scheme}image/png;base64,{payload}"),
        });
        let Err(error) = bind_native(&body, true) else {
            panic!("an oversized {scheme:?} URL was accepted");
        };
        assert!(
            error.message.contains("DYN_MM_MAX_DATA_URL_MB"),
            "{scheme:?}: {}",
            error.message
        );
    }
}

#[test]
fn encoder_video_preserves_clip_order_and_interleaved_prompt() {
    let clip = "data:video/mp4;base64,AA==";
    let clip2 = "data:video/mp4;base64,Ag==";
    let image = "data:image/png;base64,AQ==";
    let body = json!({
        "input_ids": [7, 151656, 8, 151655, 9, 151656],
        "video_data": [clip, clip2], "image_data": image,
    });
    let req = bind_native(&body, true).unwrap().request;
    assert_eq!(req.token_ids.as_slice(), [7, 151656, 8, 151655, 9, 151656]);
    assert_eq!(
        serde_json::to_value(req.multi_modal_data.unwrap()).unwrap(),
        json!({
            "video_url":[{"Url":clip},{"Url":clip2}], "image_url":[{"Url":image}]
        })
    );
    let native = &req.extra_args.unwrap()[crate::generate_format::PAYLOAD_KEY];
    assert!(native.get("video_data").is_none() && native.get("image_data").is_none());
    assert!(bind_native(&json!({"input_ids":[151656], "video_data":clip}), true).is_ok());
    assert!(
        bind_native(
            &json!({"input_ids":[151656], "video_data":clip, "audio_data":"x"}),
            true
        )
        .is_err()
    );
}

#[test]
fn encoder_audio_preserves_native_token_order_for_audio_only_and_mixed_media() {
    let first = "data:audio/wav;base64,AQ==";
    let second = "https://example.test/sound.wav";
    let image = "https://example.test/image.jpg";
    let ids = [41, 1, 50, 2, 41];
    let mut body = json!({"input_ids":ids, "audio_data":[first, second]});
    let req = bind_native(&body, true).unwrap().request;
    assert_eq!(req.token_ids.as_slice(), ids);
    assert!(
        req.extra_args.unwrap()[crate::generate_format::PAYLOAD_KEY]
            .get("audio_data")
            .is_none()
    );
    body["image_data"] = json!(image);
    let req = bind_native(&body, true).unwrap().request;
    assert_eq!(req.token_ids.as_slice(), ids);
    assert_eq!(
        serde_json::to_value(req.multi_modal_data.unwrap()).unwrap(),
        json!({"image_url":[{"Url":image}], "audio_url":[{"Url":first},{"Url":second}]})
    );
    for value in [json!([[first]]), json!("file:///tmp/sound.wav")] {
        body["audio_data"] = value;
        assert!(bind_native(&body, true).is_err());
    }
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

/// A request whose media goes to an encoder still migrates: the retry keeps
/// the media on the request, for the encode hop, and off SGLang's body.
#[test]
fn migration_keeps_encoder_media_on_the_request() {
    let image = "data:image/png;base64,AQ==";
    let info = crate::generate_format::testkit::engine_info();
    let worker = Worker {
        requires_encoder_result: true,
        ..crate::generate_format::testkit::worker_with(&info)
    };
    let body = json!({
        "input_ids": [11, 151655, 12], "image_data": [image],
        "sampling_params": {"max_new_tokens": 4},
    });
    let mut bound = bind_native_to(&body, &worker).unwrap();
    bound.exchange.migration().unwrap();
    let media = |bound: &Bound| {
        serde_json::to_value(bound.request.multi_modal_data.as_ref().unwrap()).unwrap()
    };
    assert_eq!(media(&bound), json!({"image_url": [{"Url": image}]}));
    let output = crate::generate_format::inspect(
        json!({"output_ids": [5], "meta_info": {"finish_reason": null}}),
        false,
    )
    .unwrap()
    .output;
    bound.exchange.chunk(output, false, &mut |_| {}).unwrap();
    // The canonical replay rebases the budget before the format's retry.
    bound.request.stop_conditions.max_tokens = Some(3);
    bound.exchange.migrate(1, &mut bound.request).unwrap();
    assert_eq!(media(&bound), json!({"image_url": [{"Url": image}]}));
    let args = bound.request.extra_args.as_ref().unwrap();
    let payload = &args[crate::generate_format::PAYLOAD_KEY];
    assert!(payload.get("image_data").is_none());
    assert_eq!(payload["sampling_params"]["max_new_tokens"], 3);
}
