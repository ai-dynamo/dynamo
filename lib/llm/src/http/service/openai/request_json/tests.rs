// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::super::*;
use serde_json::Value;

fn request_prefix(endpoint: &str) -> &'static str {
    match endpoint {
        "chat completions" => r#"{"model":"test","messages":[]"#,
        "completions" => r#"{"model":"test","prompt":"hello""#,
        "responses" => r#"{"model":"test","input":"hello""#,
        _ => unreachable!(),
    }
}

fn parse_value(endpoint: &'static str, body: &[u8]) -> Result<Value, ErrorResponse> {
    match endpoint {
        "chat completions" => parse_json_request::<NvCreateChatCompletionRequest>(endpoint, body)
            .map(|request| serde_json::to_value(request).unwrap()),
        "completions" => parse_json_request::<NvCreateCompletionRequest>(endpoint, body)
            .map(|request| serde_json::to_value(request).unwrap()),
        "responses" => parse_json_request::<NvCreateResponse>(endpoint, body)
            .map(|request| serde_json::to_value(request).unwrap()),
        _ => unreachable!(),
    }
}

#[test]
fn http_sampling_numbers_accept_numeric_spellings_and_null() {
    for endpoint in ["chat completions", "completions", "responses"] {
        let fields: &[&str] = if endpoint == "responses" {
            &["temperature", "top_p"]
        } else {
            &[
                "temperature",
                "top_p",
                "frequency_penalty",
                "presence_penalty",
                "min_p",
                "repetition_penalty",
            ]
        };
        for field in fields {
            for literal in ["0", "1", "0.0", "0.7", "0.001", "-0.0", "1e0", "null"] {
                let body = format!("{},\"{field}\":{literal}}}", request_prefix(endpoint));
                let value = parse_value(endpoint, body.as_bytes())
                    .unwrap_or_else(|error| panic!("{endpoint} {field} {literal}: {error:?}"));
                let actual = value
                    .get(field)
                    .and_then(Value::as_f64)
                    .map(|value| value as f32);
                let expected = serde_json::from_str::<Option<f32>>(literal).unwrap();
                assert_eq!(actual, expected, "{endpoint} {field} {literal}");
                if literal == "-0.0" {
                    assert!(actual.unwrap().is_sign_negative());
                }
            }
        }
    }
}

#[test]
fn http_sampling_numbers_reject_non_numeric_original_json() {
    for endpoint in ["chat completions", "completions", "responses"] {
        let fields: &[&str] = if endpoint == "responses" {
            &["temperature", "top_p"]
        } else {
            &[
                "temperature",
                "top_p",
                "frequency_penalty",
                "presence_penalty",
                "min_p",
                "repetition_penalty",
            ]
        };
        for field in fields {
            for literal in [
                r#""0.7""#,
                "true",
                "false",
                "[]",
                "{}",
                r#"{"$serde_json::private::Number":"0.7"}"#,
            ] {
                let body = format!("{},\"{field}\":{literal}}}", request_prefix(endpoint));
                assert!(
                    parse_value(endpoint, body.as_bytes()).is_err(),
                    "{endpoint} {field} {literal}"
                );
            }
        }
    }
}

#[test]
fn http_sampling_numbers_preserve_precise_nested_schema_json() {
    let schema = r#"{"type":"object","properties":{"count":{"maximum":9007199254740993},"huge":{"minimum":340282366920938463463374607431768211473},"fraction":{"multipleOf":0.123456789012345678901234567890123456789},"exp":{"maximum":1e400},"temperature":{"const":{"min_p":"opaque"}}}}"#;
    let expected: Value = serde_json::from_str(schema).unwrap();
    for endpoint in ["chat completions", "responses"] {
        let tool = if endpoint == "responses" {
            format!(r#"{{"type":"function","name":"probe","parameters":{schema}}}"#)
        } else {
            format!(r#"{{"type":"function","function":{{"name":"probe","parameters":{schema}}}}}"#)
        };
        let body = format!(
            "{},\"temperature\":0.7,\"tools\":[{tool}]}}",
            request_prefix(endpoint)
        );
        let value = parse_value(endpoint, body.as_bytes()).unwrap();
        let actual = if endpoint == "responses" {
            &value["tools"][0]["parameters"]
        } else {
            &value["tools"][0]["function"]["parameters"]
        };
        assert_eq!(actual, &expected, "{endpoint}");
    }
}

#[test]
fn http_sampling_numbers_keep_duplicate_and_trailing_input_validation() {
    for endpoint in ["chat completions", "completions", "responses"] {
        for tail in [
            r#", "temperature":0.0,"temperature":0.7}"#,
            r#", "temperature":0.0,"\u0074emperature":1e0}"#,
            r#", "temperature":0.0,"model":"duplicate"}"#,
            r#", "temperature":0.0} {}"#,
        ] {
            let body = format!("{}{tail}", request_prefix(endpoint));
            assert!(
                parse_value(endpoint, body.as_bytes()).is_err(),
                "{endpoint}: {tail}"
            );
        }
        let body = format!(r#"{},"\u0074emperature":0.7}}"#, request_prefix(endpoint));
        assert_eq!(
            parse_value(endpoint, body.as_bytes()).unwrap()["temperature"]
                .as_f64()
                .unwrap() as f32,
            0.7
        );
    }
}

#[test]
fn http_sampling_numbers_cover_allowed_tools_and_template_conversion() {
    let body = br#"{"model":"test","messages":[],"temperature":1e0,"tools":[{"type":"function","function":{"name":"echo","parameters":{"type":"object","properties":{}}}}],"tool_choice":{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":"function","function":{"name":"echo"}}]}}}"#;
    let (mut request, allowlist) = parse_chat_completion_request(body).unwrap();
    assert!(allowlist.is_some());
    assert_eq!(request.inner.temperature, Some(1.0));
    let template = RequestTemplate {
        model: "template".into(),
        temperature: 0.25,
        max_completion_tokens: 16,
    };
    apply_chat_completions_request_template(&mut request.inner, Some(&template));
    assert_eq!(request.inner.temperature, Some(1.0));
    let response: NvCreateResponse = parse_json_request(
        "responses",
        br#"{"model":"test","input":"hello","temperature":1e0,"top_p":0.7}"#,
    )
    .unwrap();
    let unified: UnifiedRequest = response.try_into().unwrap();
    let chat = unified.into_inner();
    assert_eq!(chat.inner.temperature, Some(1.0));
    assert_eq!(chat.inner.top_p, Some(0.7));
}

#[test]
fn http_sampling_numbers_cover_existing_recovery_paths() {
    for body in [
        br#"{"model":"test","messages":[{"role":"assistant","content":"x","reasoning":"alias","reasoning_content":"main"}],"temperature":1e0}"#.as_slice(),
        b"{\"model\":\"test\",\"messages\":[{\"role\":\"user\",\"content\":\"line\nnext\"}],\"temperature\":0.7}",
        b"{\"model\":\"test\",\"messages\":[{\"role\":\"user\",\"content\":\"raw\xff\"}],\"temperature\":0.7}",
        b"{\"model\":\"test\",\"messages\":[{\"role\":\"assistant\",\"content\":\"raw\xff\n\",\"reasoning\":\"alias\",\"reasoning_content\":\"main\"}],\"temperature\":1e0}",
    ] {
        let request: NvCreateChatCompletionRequest = parse_json_request("chat completions", body).unwrap();
        assert!(matches!(request.inner.temperature, Some(value) if value == 0.7 || value == 1.0));
    }
}

#[test]
fn http_sampling_numbers_recovery_preserves_schema_and_rejects_original_objects() {
    let schema = r#"{"maximum":340282366920938463463374607431768211473,"multipleOf":0.123456789012345678901234567890123456789,"minimum":1e400}"#;
    let body = format!(
        r#"{{"model":"test","messages":[{{"role":"assistant","content":"x","reasoning":"alias","reasoning_content":"main"}}],"temperature":1e0,"tools":[{{"type":"function","function":{{"name":"probe","parameters":{schema}}}}}]}}"#
    );
    let value = parse_value("chat completions", body.as_bytes()).unwrap();
    assert_eq!(
        value["tools"][0]["function"]["parameters"],
        serde_json::from_str::<Value>(schema).unwrap()
    );
    for literal in [
        r#""0.7""#,
        "true",
        "[]",
        "{}",
        r#"{"$serde_json::private::Number":"0.7"}"#,
    ] {
        let body = format!(
            r#"{{"model":"test","messages":[{{"role":"assistant","content":"x","reasoning":"alias","reasoning_content":"main"}}],"temperature":{literal}}}"#
        );
        assert!(
            parse_value("chat completions", body.as_bytes()).is_err(),
            "{literal}"
        );
    }
    let duplicate_model = br#"{"model":"test","model":"duplicate","messages":[{"role":"assistant","content":"x","reasoning":"alias","reasoning_content":"main"}],"temperature":0.7}"#;
    assert!(parse_value("chat completions", duplicate_model).is_err());
    for (reasoning, content, expected) in [
        ("null", r#""main""#, "main"),
        (r#""alias""#, "null", "alias"),
    ] {
        let body = format!(
            r#"{{"model":"test","messages":[{{"role":"assistant","content":"x","reasoning":{reasoning},"reasoning_content":{content}}}],"temperature":0.7}}"#
        );
        let value = parse_value("chat completions", body.as_bytes()).unwrap();
        assert_eq!(value["messages"][0]["reasoning_content"], expected);
    }
}

#[test]
fn http_sampling_numbers_leave_unowned_fields_untouched() {
    let _: NvCreateResponse = parse_json_request(
        "responses",
        br#"{"model":"test","input":"hi","temperature":0.7,"min_p":{"opaque":true}}"#,
    )
    .unwrap();
    let _: CountInputTokensRequest = parse_json_request(
        "responses input_tokens",
        br#"{"model":"test","input":"hi","temperature":"ignored"}"#,
    )
    .unwrap();
}
