// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_frontend_protocols::ValidateRequest;
use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;
use dynamo_frontend_protocols::openai::completions::NvCreateCompletionRequest;
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
use dynamo_frontend_protocols::worker::{SamplingOptions, SamplingOptionsProvider};
use serde_json::{Value, json};

#[test]
fn watermarking_survives_chat_and_completion_worker_transport() {
    for value in [Value::Null, json!(false), json!(true)] {
        let expected = value.as_bool();
        for stream in [false, true] {
            let chat: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": stream,
                "watermarking": value,
            }))
            .unwrap();
            let completion: NvCreateCompletionRequest = serde_json::from_value(json!({
                "model": "test-model", "prompt": "hello", "stream": stream,
                "watermarking": value,
            }))
            .unwrap();
            chat.validate().unwrap();
            completion.validate().unwrap();
            for options in [
                chat.extract_sampling_options().unwrap(),
                completion.extract_sampling_options().unwrap(),
            ] {
                let request = PreprocessedRequest::builder()
                    .model("test-model".to_string())
                    .token_ids(vec![1])
                    .stop_conditions(Default::default())
                    .sampling_options(options)
                    .output_options(Default::default())
                    .build()
                    .unwrap();
                let wire = serde_json::to_value(request).unwrap();
                match expected {
                    Some(flag) => assert_eq!(wire["sampling_options"]["watermarking"], flag),
                    None => assert!(wire["sampling_options"].get("watermarking").is_none()),
                }
                let received: PreprocessedRequest = serde_json::from_value(wire).unwrap();
                let received = serde_json::to_value(received).unwrap();
                assert_eq!(
                    received["sampling_options"].get("watermarking"),
                    expected.map(Value::Bool).as_ref()
                );
            }
        }
    }
}

#[test]
fn omitted_watermarking_keeps_legacy_worker_payload() {
    let legacy = serde_json::to_value(SamplingOptions::default()).unwrap();
    assert!(legacy.get("watermarking").is_none());
    let received: SamplingOptions = serde_json::from_value(legacy).unwrap();
    assert!(
        serde_json::to_value(received)
            .unwrap()
            .get("watermarking")
            .is_none()
    );
    let chat: NvCreateChatCompletionRequest = serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
    }))
    .unwrap();
    let completion: NvCreateCompletionRequest = serde_json::from_value(json!({
        "model": "test-model", "prompt": "hello",
    }))
    .unwrap();
    chat.validate().unwrap();
    completion.validate().unwrap();
    for options in [
        chat.extract_sampling_options().unwrap(),
        completion.extract_sampling_options().unwrap(),
    ] {
        assert!(
            serde_json::to_value(options)
                .unwrap()
                .get("watermarking")
                .is_none()
        );
    }
}

#[test]
fn watermarking_sampling_options_preserve_legacy_reader_compatibility() {
    // The legacy SamplingOptions declaration uses Serde's default unknown-field
    // tolerance. Retain representative old fields without mirroring every option.
    #[derive(serde::Deserialize)]
    struct LegacySamplingOptions {
        temperature: Option<f32>,
        seed: Option<i64>,
    }

    let legacy_wire = json!({"temperature": 0.75, "seed": 17});
    let received: SamplingOptions = serde_json::from_value(legacy_wire).unwrap();
    assert!(received.watermarking.is_none());
    assert_eq!(received.temperature, Some(0.75));
    assert_eq!(received.seed, Some(17));

    for flag in [false, true] {
        let current = SamplingOptions {
            watermarking: Some(flag),
            temperature: Some(0.75),
            seed: Some(17),
            ..Default::default()
        };
        let wire = serde_json::to_value(current).unwrap();
        assert_eq!(wire["watermarking"], flag);
        let legacy: LegacySamplingOptions = serde_json::from_value(wire).unwrap();
        assert_eq!(legacy.temperature, Some(0.75));
        assert_eq!(legacy.seed, Some(17));
    }
}

#[test]
fn malformed_watermarking_is_rejected_by_both_endpoints() {
    for value in [
        json!(1),
        json!("false"),
        json!([]),
        json!({"enabled": false}),
    ] {
        assert!(
            serde_json::from_value::<NvCreateChatCompletionRequest>(json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
                "watermarking": value,
            }))
            .is_err()
        );
        assert!(
            serde_json::from_value::<NvCreateCompletionRequest>(json!({
                "model": "test-model", "prompt": "hello", "watermarking": value,
            }))
            .is_err()
        );
    }
}

#[test]
fn watermarking_inside_nvext_is_rejected() {
    // The policy is a request-root field; nvext rejects unknown keys, so a
    // misplaced flag cannot be silently ignored while watermarking proceeds.
    for value in [json!(false), json!(true)] {
        let chat = serde_json::from_value::<NvCreateChatCompletionRequest>(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "nvext": {"watermarking": value},
        }));
        let completion = serde_json::from_value::<NvCreateCompletionRequest>(json!({
            "model": "test-model", "prompt": "hello",
            "nvext": {"watermarking": value},
        }));
        for error in [chat.unwrap_err(), completion.unwrap_err()] {
            assert!(
                error.to_string().contains("unknown field `watermarking`"),
                "{error}"
            );
        }
    }
}
