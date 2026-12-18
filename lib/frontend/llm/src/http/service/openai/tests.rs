// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[test]
fn responses_affinity_preserves_canonical_parent_for_the_selected_session() {
    for (session_header, body, explicit, canonical_parent, expected, expected_parent) in [
        (
            None,
            Some("body"),
            false,
            Some("parent"),
            "body",
            Some("parent"),
        ),
        (
            Some("x-session-id"),
            None,
            false,
            Some("parent"),
            "child",
            Some("parent"),
        ),
        (
            Some("x-session-id"),
            Some("body"),
            false,
            Some("child"),
            "child",
            None,
        ),
        (
            Some("x-session-id"),
            Some("body"),
            false,
            None,
            "child",
            Some("native-parent"),
        ),
        (
            Some("x-session-id"),
            Some("body"),
            true,
            Some("parent"),
            "body",
            Some("parent"),
        ),
        (
            Some("x-dynamo-session-id"),
            Some("body"),
            true,
            Some("parent"),
            "body",
            Some("parent"),
        ),
    ] {
        let mut headers = HeaderMap::new();
        if let Some(name) = session_header {
            headers.insert(name, "child".parse().unwrap());
            headers.insert("x-parent-session-id", "native-parent".parse().unwrap());
        }
        if let Some(parent) = canonical_parent {
            headers.insert("x-dynamo-parent-session-id", parent.parse().unwrap());
        }
        headers.insert("x-dynamo-session-final", "true".parse().unwrap());
        let context = responses_context_from_headers(
            NvCreateResponse::default(),
            "r".into(),
            &headers,
            body.map(str::to_owned),
            explicit,
        )
        .unwrap();
        let affinity = context
            .get::<SessionAffinityId>(SESSION_AFFINITY_CONTEXT_KEY)
            .unwrap();
        assert_eq!(affinity.as_str(), expected);
        let agent = context
            .get::<AgentContext>(AGENT_CONTEXT_CONTEXT_KEY)
            .unwrap();
        assert_eq!(agent.session_id, expected);
        assert_eq!(agent.parent_session_id.as_deref(), expected_parent);
        assert_eq!(agent.session_final, Some(true));
    }
}

#[test]
fn cache_and_correlation_hints_do_not_establish_session_affinity() {
    let mut headers = HeaderMap::new();
    headers.insert("x-correlation-id", "gateway-request-id".parse().unwrap());
    headers.insert("x-dynamo-parent-session-id", "parent".parse().unwrap());
    headers.insert("x-dynamo-session-final", "true".parse().unwrap());
    for conversation in [None, Some("conversation")] {
        let body = serde_json::json!({
            "prompt_cache_key": "x".repeat(257),
            "conversation_params": {"conversation_id": conversation}
        });
        let affinity =
            dynamo_frontend_protocols::openai::responses::request_compat::body_affinity(&body)
                .map(str::to_owned);
        let request = responses_context_from_headers(
            NvCreateResponse::default(),
            "r".into(),
            &headers,
            affinity,
            conversation.is_some(),
        )
        .unwrap();
        assert_eq!(
            request
                .get::<SessionAffinityId>(SESSION_AFFINITY_CONTEXT_KEY)
                .ok()
                .as_deref()
                .map(SessionAffinityId::as_str),
            conversation
        );
        let agent = request.get::<AgentContext>(AGENT_CONTEXT_CONTEXT_KEY).ok();
        assert_eq!(
            agent.as_deref().map(|agent| agent.session_id.as_str()),
            conversation,
        );
        if let Some(agent) = agent {
            assert_eq!(agent.parent_session_id.as_deref(), Some("parent"));
            assert_eq!(agent.session_final, Some(true));
        }
    }
}

use super::*;
use dynamo_discovery::ModelManagerError;
use dynamo_frontend_protocols::nvext::NvExt;
use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;
use dynamo_frontend_protocols::openai::common_ext::CommonExt;
use dynamo_frontend_protocols::openai::completions::NvCreateCompletionRequest;
use dynamo_frontend_protocols::openai::pooling::{PoolingData, PoolingUsage};
use dynamo_frontend_protocols::openai::responses::NvCreateResponse;
use dynamo_frontend_protocols::openai::validate::{MAX_LOGPROBS, MAX_TOP_LOGPROBS};
use dynamo_frontend_protocols::worker::{SamplingOptionsProvider, StopConditionsProvider};
use dynamo_protocols::types::responses::{CreateResponse, Input, PromptConfig};
use dynamo_protocols::types::{
    ChatCompletionRequestMessage, ChatCompletionRequestUserMessage,
    ChatCompletionRequestUserMessageContent, CreateChatCompletionRequest, CreateCompletionRequest,
    Prompt,
};

const BACKUP_ERROR_MESSAGE: &str = "Failed to generate completions";

#[test]
fn wire_normalized_invalid_request_is_found_through_error_context() {
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

    let original = DynamoError::builder()
        .error_type(ErrorType::Backend(BackendError::InvalidArgument))
        .message("invalid request")
        .build();
    let wire = serde_json::to_value(original).unwrap();
    let normalized: DynamoError = serde_json::from_value(wire).unwrap();
    assert_eq!(
        normalized.error_type(),
        ErrorType::Backend(BackendError::InvalidArgument)
    );

    let error = anyhow::Error::new(normalized).context("request validation failed");
    assert_eq!(
        find_invalid_argument_in_chain(error.as_ref()).map(DynamoError::message),
        Some("invalid request")
    );

    let private_error = anyhow::Error::new(
        DynamoError::builder()
            .error_type(ErrorType::InvalidRequest)
            .message("private diagnostic")
            .build(),
    );
    assert!(find_invalid_argument_in_chain(private_error.as_ref()).is_none());
}

fn binary_pooling_response() -> NvCreatePoolingResponse {
    NvCreatePoolingResponse {
        id: "pool-request".to_string(),
        object: "list".to_string(),
        created: 123,
        model: "test-model".to_string(),
        data: vec![
            PoolingData {
                index: 0,
                object: "pooling".to_string(),
                data: PoolingOutput::Base64(
                    base64::engine::general_purpose::STANDARD.encode([1, 2, 3, 4]),
                ),
                shape: Some(vec![2]),
            },
            PoolingData {
                index: 1,
                object: "pooling".to_string(),
                data: PoolingOutput::Base64(
                    base64::engine::general_purpose::STANDARD.encode([5, 6, 7, 8]),
                ),
                shape: Some(vec![1, 2]),
            },
        ],
        usage: PoolingUsage {
            prompt_tokens: 7,
            total_tokens: 7,
            completion_tokens: 0,
        },
    }
}

#[tokio::test]
async fn pooling_bytes_response_has_vllm_metadata_and_chunked_body() {
    let response = build_pooling_binary_response(
        binary_pooling_response(),
        true,
        PoolingEmbedDType::Float16,
        PoolingEndianness::Big,
    )
    .unwrap();

    assert_eq!(
        response.headers()[axum::http::header::CONTENT_TYPE],
        "application/octet-stream"
    );
    let metadata: serde_json::Value =
        serde_json::from_str(response.headers()["metadata"].to_str().unwrap()).unwrap();
    assert_eq!(
        metadata,
        serde_json::json!({
            "id": "pool-request",
            "created": 123,
            "model": "test-model",
            "data": [
                {
                    "index": 0,
                    "embed_dtype": "float16",
                    "endianness": "big",
                    "start": 0,
                    "end": 4,
                    "shape": [2]
                },
                {
                    "index": 1,
                    "embed_dtype": "float16",
                    "endianness": "big",
                    "start": 4,
                    "end": 8,
                    "shape": [1, 2]
                }
            ],
            "usage": {"prompt_tokens": 7, "total_tokens": 7}
        })
    );

    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(&body[..], &[1, 2, 3, 4, 5, 6, 7, 8]);
}

#[tokio::test]
async fn pooling_bytes_only_response_omits_metadata() {
    let mut source = binary_pooling_response();
    for item in &mut source.data {
        item.shape = None;
    }
    let response = build_pooling_binary_response(
        source,
        false,
        PoolingEmbedDType::Float32,
        PoolingEndianness::Native,
    )
    .unwrap();

    assert!(response.headers().get("metadata").is_none());
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(&body[..], &[1, 2, 3, 4, 5, 6, 7, 8]);
}

#[test]
fn pooling_bytes_metadata_requires_tensor_shape() {
    let mut response = binary_pooling_response();
    response.data[0].shape = None;

    let error = build_pooling_binary_response(
        response,
        true,
        PoolingEmbedDType::Float32,
        PoolingEndianness::Native,
    )
    .unwrap_err();
    assert!(error.to_string().contains("missing its tensor shape"));
}

#[test]
fn pooling_bytes_metadata_validates_tensor_size() {
    let mut response = binary_pooling_response();
    response.data[0].shape = Some(vec![3]);

    let error = build_pooling_binary_response(
        response,
        true,
        PoolingEmbedDType::Float16,
        PoolingEndianness::Native,
    )
    .unwrap_err();
    assert!(error.to_string().contains("requires 6"));
}

#[test]
fn test_chat_completions_template_preserves_explicit_zero_temperature() {
    let template = RequestTemplate {
        model: "template-model".to_string(),
        temperature: 0.7,
        max_completion_tokens: 128,
    };
    let mut request = CreateChatCompletionRequest {
        temperature: Some(0.0),
        ..Default::default()
    };

    apply_chat_completions_request_template(&mut request, Some(&template));

    assert_eq!(request.temperature, Some(0.0));
    assert_eq!(request.model, "template-model");
    assert_eq!(request.max_completion_tokens, Some(128));

    request.temperature = None;
    apply_chat_completions_request_template(&mut request, Some(&template));
    assert_eq!(request.temperature, Some(0.7));
}

#[test]
#[allow(deprecated)]
fn test_chat_completions_template_preserves_client_max_tokens() {
    let template = RequestTemplate {
        model: "template-model".to_string(),
        temperature: 0.7,
        max_completion_tokens: 128,
    };
    let mut request = CreateChatCompletionRequest {
        max_tokens: Some(16),
        ..Default::default()
    };

    apply_chat_completions_request_template(&mut request, Some(&template));

    // `max_completion_tokens` wins over `max_tokens` downstream, so filling it
    // from the template would discard the limit the client asked for.
    assert_eq!(request.max_tokens, Some(16));
    assert_eq!(request.max_completion_tokens, None);

    request.max_tokens = None;
    apply_chat_completions_request_template(&mut request, Some(&template));
    assert_eq!(request.max_completion_tokens, Some(128));
}

#[test]
fn test_ensure_json_content_type_rejects_missing_or_non_json() {
    let headers = HeaderMap::new();
    let err = ensure_json_content_type(&headers).expect_err("missing content type should fail");
    assert_eq!(err.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);

    let mut headers = HeaderMap::new();
    headers.insert(
        axum::http::header::CONTENT_TYPE,
        "text/plain".parse().unwrap(),
    );
    let err = ensure_json_content_type(&headers).expect_err("non-json content type should fail");
    assert_eq!(err.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);
}

#[test]
fn test_parse_completion_stream_options_null_flags() {
    for (options, expected) in [
        (serde_json::json!(null), None),
        (serde_json::json!({}), Some((false, false))),
        (
            serde_json::json!({"continuous_usage_stats": null}),
            Some((false, false)),
        ),
        (
            serde_json::json!({"continuous_usage_stats": true}),
            Some((false, true)),
        ),
        (
            serde_json::json!({"include_usage": null}),
            Some((false, false)),
        ),
        (
            serde_json::json!({"include_usage": true, "continuous_usage_stats": null}),
            Some((true, false)),
        ),
        (
            serde_json::json!({"include_usage": null, "continuous_usage_stats": true}),
            Some((false, true)),
        ),
    ] {
        let mut payload = serde_json::json!({
            "model": "test-model", "stream": true, "stream_options": options,
            "messages": [{"role": "user", "content": "hello"}],
        });
        let chat: NvCreateChatCompletionRequest =
            parse_json_request("chat completions", &serde_json::to_vec(&payload).unwrap()).unwrap();
        payload.as_object_mut().unwrap().remove("messages");
        payload["prompt"] = serde_json::json!("hello");
        let completion: NvCreateCompletionRequest =
            parse_json_request("completions", &serde_json::to_vec(&payload).unwrap()).unwrap();
        dynamo_frontend_protocols::ValidateRequest::validate(&chat).unwrap();
        dynamo_frontend_protocols::ValidateRequest::validate(&completion).unwrap();
        for parsed in [chat.inner.stream_options, completion.inner.stream_options] {
            assert_eq!(
                parsed.map(|opts| (opts.include_usage, opts.continuous_usage_stats)),
                expected
            );
        }
    }
}

#[test]
fn test_parse_completion_stream_options_rejects_invalid_types() {
    for options in [
        serde_json::json!(false),
        serde_json::json!({"include_usage": "true", "continuous_usage_stats": null}),
        serde_json::json!({"include_usage": null, "continuous_usage_stats": 0}),
    ] {
        let body = serde_json::to_vec(&serde_json::json!({
            "model": "test-model", "messages": [{"role": "user", "content": "hello"}],
            "prompt": "hello", "stream_options": options,
        }))
        .unwrap();
        assert_eq!(
            parse_json_request::<NvCreateChatCompletionRequest>("chat completions", &body)
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            parse_json_request::<NvCreateCompletionRequest>("completions", &body)
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
    }
    let body = br#"{"model":"test-model","messages":42,"stream_options":{"include_usage":null}}"#;
    assert_eq!(
        parse_json_request::<NvCreateChatCompletionRequest>("chat completions", body)
            .unwrap_err()
            .0,
        StatusCode::BAD_REQUEST
    );
}

#[test]
fn test_parse_completion_stream_options_preserves_duplicate_field_errors() {
    let chat_body = br#"{
            "model":"first-model",
            "model":"second-model",
            "messages":[{"role":"user","content":"hello"}],
            "stream_options":{"include_usage":null}
        }"#;
    let chat_error =
        parse_json_request::<NvCreateChatCompletionRequest>("chat completions", chat_body)
            .unwrap_err();
    assert_eq!(chat_error.0, StatusCode::BAD_REQUEST);
    assert!(chat_error.1.message.contains("duplicate field `model`"));
}

#[test]
fn test_parse_chat_completion_request_escapes_control_chars_in_strings() {
    let body = b"{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"log \x1b[33mPK\x03\x04\"}]}";

    let request: NvCreateChatCompletionRequest =
        parse_json_request("chat completions", body).expect("request should parse");

    let message = request
        .inner
        .messages
        .first()
        .expect("message should exist");
    let ChatCompletionRequestMessage::User(user_message) = message else {
        panic!("expected user message");
    };
    let ChatCompletionRequestUserMessageContent::Text(content) = &user_message.content else {
        panic!("expected text content");
    };
    assert_eq!(content, "log \u{1b}[33mPK\u{3}\u{4}");
}

#[test]
fn test_parse_chat_completion_request_drops_duplicate_reasoning() {
    let body = br#"{"model":"m","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"a","reasoning":"r1","reasoning_content":"r2"},{"role":"user","content":"again"}]}"#;
    let request: NvCreateChatCompletionRequest =
        parse_json_request("chat completions", body).expect("request should parse");
    assert_eq!(request.inner.messages.len(), 3);
    let value = serde_json::to_value(&request.inner.messages[1]).unwrap();
    assert_eq!(value["reasoning_content"], "r2");
}

#[test]
fn test_parse_chat_completion_request_keeps_reasoning_when_reasoning_content_is_null() {
    let body = br#"{"model":"m","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"a","reasoning":"real thinking","reasoning_content":null}]}"#;
    let request: NvCreateChatCompletionRequest =
        parse_json_request("chat completions", body).expect("request should parse");
    let value = serde_json::to_value(&request.inner.messages[1]).unwrap();
    assert_eq!(value["reasoning_content"], "real thinking");
}

#[test]
fn test_parse_chat_completion_request_keeps_reasoning_content_when_reasoning_is_null() {
    let body = br#"{"model":"m","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"a","reasoning":null,"reasoning_content":"real thinking"}]}"#;
    let request: NvCreateChatCompletionRequest =
        parse_json_request("chat completions", body).expect("request should parse");
    let value = serde_json::to_value(&request.inner.messages[1]).unwrap();
    assert_eq!(value["reasoning_content"], "real thinking");
}

#[test]
fn test_parse_chat_completion_request_keeps_non_null_reasoning_with_control_chars() {
    let body = b"{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"line1\nline2\"},{\"role\":\"assistant\",\"content\":\"a\",\"reasoning\":\"real\",\"reasoning_content\":null}]}";
    let request: NvCreateChatCompletionRequest =
        parse_json_request("chat completions", body).expect("request should parse");
    let value = serde_json::to_value(&request.inner.messages[1]).unwrap();
    assert_eq!(value["reasoning_content"], "real");
}

#[test]
fn test_parse_chat_completion_request_still_rejects_other_duplicate_fields() {
    let pair = r#"{"role":"assistant","content":"a","reasoning":"r","reasoning_content":"r"}"#;
    for body in [
        format!(r#"{{"model":"m","messages":[{pair}],"model":"n"}}"#),
        format!(r#"{{"model":"m","messages":[{pair}],"messages":[{{"role":"user","content":"x"}}]}}"#),
        r#"{"model":"m","messages":[{"role":"assistant","content":"a","reasoning_content":"x","reasoning_content":"y"}]}"#.to_string(),
    ] {
        assert!(
            parse_json_request::<NvCreateChatCompletionRequest>("chat completions", body.as_bytes())
                .is_err(),
            "{body}"
        );
    }
}

#[test]
fn test_parse_chat_completion_request_drops_duplicate_reasoning_with_control_chars() {
    let body = b"{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"line1\nline2\"},{\"role\":\"assistant\",\"content\":\"a\",\"reasoning\":\"r1\",\"reasoning_content\":\"r2\"}]}";
    let request: NvCreateChatCompletionRequest =
        parse_json_request("chat completions", body).expect("request should parse");
    assert_eq!(request.inner.messages.len(), 2);
    let value = serde_json::to_value(&request.inner.messages[1]).unwrap();
    assert_eq!(value["reasoning_content"], "r2");
}

#[test]
fn test_parse_chat_completion_request_drops_duplicate_reasoning_with_invalid_utf8() {
    let mut body = br#"{"model":"m","messages":[{"role":"user","content":"bad "#.to_vec();
    body.push(0xff);
    body.extend_from_slice(
        br#" byte"},{"role":"assistant","content":"a","reasoning":"r1","reasoning_content":"r2"}]}"#,
    );
    let request: NvCreateChatCompletionRequest =
        parse_json_request("chat completions", &body).expect("request should parse");
    assert_eq!(request.inner.messages.len(), 2);
    let value = serde_json::to_value(&request.inner.messages[1]).unwrap();
    assert_eq!(value["reasoning_content"], "r2");
}

#[test]
fn test_parse_chat_completion_request_replaces_invalid_utf8_in_strings() {
    let body = b"{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"raw \xff data\"}]}";

    let request: NvCreateChatCompletionRequest =
        parse_json_request("chat completions", body).expect("request should parse");

    let message = request
        .inner
        .messages
        .first()
        .expect("message should exist");
    let ChatCompletionRequestMessage::User(user_message) = message else {
        panic!("expected user message");
    };
    let ChatCompletionRequestUserMessageContent::Text(content) = &user_message.content else {
        panic!("expected text content");
    };
    assert_eq!(content, "raw \u{fffd} data");
}

#[test]
fn test_parse_chat_completion_request_escapes_control_char_after_backslash() {
    let body = b"{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"slash \\\nnext\"}]}";

    let request: NvCreateChatCompletionRequest =
        parse_json_request("chat completions", body).expect("request should parse");

    let message = request
        .inner
        .messages
        .first()
        .expect("message should exist");
    let ChatCompletionRequestMessage::User(user_message) = message else {
        panic!("expected user message");
    };
    let ChatCompletionRequestUserMessageContent::Text(content) = &user_message.content else {
        panic!("expected text content");
    };
    assert_eq!(content, "slash \\\nnext");
}

#[test]
fn test_parse_chat_completion_request_keeps_schema_errors() {
    let body = br#"{"model":"test-model","messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"working"}]}]}"#;

    let err = match parse_json_request::<NvCreateChatCompletionRequest>("chat completions", body) {
        Ok(_) => panic!("schema should still fail"),
        Err(err) => err,
    };

    assert_eq!(err.0, StatusCode::BAD_REQUEST);
    assert!(
        err.1
            .message
            .contains("ChatCompletionRequestAssistantMessageContent"),
        "unexpected error: {}",
        err.1.message
    );
}

#[test]
fn test_parse_chat_completion_request_accepts_empty_image_url_with_uuid() {
    let body = br#"{"model":"test-model","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":""},"uuid":"image-42"}]}]}"#;

    let request: NvCreateChatCompletionRequest =
        parse_json_request("chat completions", body).expect("request should parse");
    let request = serde_json::to_value(request).expect("request should serialize");
    assert_eq!(request["messages"][0]["content"][0]["uuid"], "image-42");
    assert_eq!(
        request["messages"][0]["content"][0]["image_url"],
        serde_json::Value::Null
    );
}

#[test]
fn test_parse_chat_completion_request_accepts_media_url_with_uuid() {
    for (part_type, media_url, uuid) in [
        ("video_url", "https://example.com/video.mp4", "video-42"),
        ("audio_url", "https://example.com/audio.wav", "audio-42"),
    ] {
        let body = format!(
            r#"{{"model":"test-model","messages":[{{"role":"user","content":[{{"type":"{part_type}","{part_type}":{{"url":"{media_url}"}},"uuid":"{uuid}"}}]}}]}}"#
        );

        let request: NvCreateChatCompletionRequest =
            parse_json_request("chat completions", body.as_bytes()).expect("request should parse");
        let request = serde_json::to_value(request).expect("request should serialize");
        assert_eq!(request["messages"][0]["content"][0]["uuid"], uuid);
        assert_eq!(
            request["messages"][0]["content"][0][part_type]["url"],
            media_url
        );
    }
}

#[test]
fn test_parse_chat_completion_request_accepts_empty_uuid_url_after_tolerant_parse() {
    let body = b"{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"raw \xff \x1b data\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"\"},\"uuid\":\"image-42\"}]}]}";

    let request: NvCreateChatCompletionRequest =
        parse_json_request("chat completions", body).expect("request should parse");
    let request = serde_json::to_value(request).expect("request should serialize");
    assert_eq!(
        request["messages"][0]["content"][0]["text"],
        "raw \u{fffd} \u{1b} data"
    );
    assert_eq!(
        request["messages"][0]["content"][1]["image_url"],
        serde_json::Value::Null
    );
    assert_eq!(request["messages"][0]["content"][1]["uuid"], "image-42");
}

#[test]
fn test_parse_completion_request_escapes_control_chars_in_prompt() {
    let body = b"{\"model\":\"test-model\",\"prompt\":\"log \x1b[33mPK\x03\x04\",\"max_tokens\":1}";

    let request: NvCreateCompletionRequest =
        parse_json_request("completions", body).expect("request should parse");

    let Prompt::String(prompt) = &request.inner.prompt else {
        panic!("expected string prompt");
    };
    assert_eq!(prompt, "log \u{1b}[33mPK\u{3}\u{4}");
}

#[test]
fn test_parse_completion_request_replaces_invalid_utf8_in_prompt() {
    let body = b"{\"model\":\"test-model\",\"prompt\":\"raw \xff data\",\"max_tokens\":1}";

    let request: NvCreateCompletionRequest =
        parse_json_request("completions", body).expect("request should parse");

    let Prompt::String(prompt) = &request.inner.prompt else {
        panic!("expected string prompt");
    };
    assert_eq!(prompt, "raw \u{fffd} data");
}

fn http_error_from_engine(code: u16) -> Result<(), anyhow::Error> {
    Err(HttpError {
        code,
        message: "custom error message".to_string(),
    })?
}

fn other_error_from_engine() -> Result<(), anyhow::Error> {
    Err(ModelManagerError::ModelNotFound("foo".to_string()))?
}

fn make_base_request() -> NvCreateResponse {
    NvCreateResponse {
        inner: CreateResponse {
            input: Input::Text("hello".into()),
            model: Some("test-model".into()),
            ..Default::default()
        },
        nvext: None,
        chat_template_args: None,
        thinking_token_budget: None,
    }
}

#[test]
fn responses_force_nonempty_request_requires_fallback_keep_alive() {
    let parsing_options = ParsingOptions::new(Some("qwen3_coder".into()), Some("qwen3".into()));
    let mut chat_template_args = HashMap::new();

    assert!(!request_stream_can_defer_all_output(&parsing_options, None));

    chat_template_args.insert(
        "force_nonempty_content".to_string(),
        serde_json::Value::Bool(false),
    );
    assert!(!request_stream_can_defer_all_output(
        &parsing_options,
        Some(&chat_template_args)
    ));

    chat_template_args.insert(
        "force_nonempty_content".to_string(),
        serde_json::Value::Bool(true),
    );
    assert!(request_stream_can_defer_all_output(
        &parsing_options,
        Some(&chat_template_args)
    ));

    let muse_tool_parser_only = ParsingOptions::new(Some("muse_glimmer".into()), None);
    assert!(request_stream_can_defer_all_output(
        &muse_tool_parser_only,
        Some(&chat_template_args)
    ));

    // `reasoning_effort: "none"` reaches here as `thinking_mode: "disabled"`;
    // M3 may still run its parser, so the fallback stays on.
    let minimax_m3 = ParsingOptions::new(None, Some("minimax_m3".into()));
    chat_template_args.insert(
        "thinking_mode".to_string(),
        serde_json::Value::String("disabled".to_string()),
    );
    assert!(request_stream_can_defer_all_output(
        &minimax_m3,
        Some(&chat_template_args)
    ));
}

#[test]
fn test_responses_max_output_tokens_reaches_chat_budget_field() {
    let mut response_request = make_base_request();
    response_request.inner.max_output_tokens = Some(256);

    let unified_request: UnifiedRequest = response_request.try_into().unwrap();
    let chat_request = unified_request.into_inner();
    let stop_conditions = chat_request.extract_stop_conditions().unwrap();

    assert_eq!(chat_request.inner.max_completion_tokens, Some(256));
    assert_eq!(stop_conditions.max_tokens, Some(256));
}

#[test]
fn test_copy_context_metadata_preserves_agent_context() {
    let mut source = Context::new(());
    source.insert(
        AGENT_CONTEXT_CONTEXT_KEY,
        AgentContext {
            session_id: "session-123".to_string(),
            parent_session_id: Some("parent-456".to_string()),
            session_final: Some(true),
            agent_headers: std::collections::BTreeMap::from([(
                "x-claude-code-compaction".into(),
                vec!["automatic".into()],
            )])
            .into(),
            input_trigger: None,
        },
    );

    let mut target = Context::new(());
    copy_context_metadata(&source, &mut target);

    let agent_context = target
        .get::<AgentContext>(AGENT_CONTEXT_CONTEXT_KEY)
        .expect("agent context copied");
    assert_eq!(agent_context.session_id, "session-123");
    assert_eq!(
        agent_context.parent_session_id.as_deref(),
        Some("parent-456")
    );
    assert_eq!(agent_context.session_final, Some(true));
    assert_eq!(
        agent_context.agent_headers["x-claude-code-compaction"],
        ["automatic"]
    );
}

#[test]
fn test_context_from_headers_preserves_codex_compaction() {
    let mut headers = HeaderMap::new();
    headers.insert("thread-id", "codex-thread".parse().unwrap());
    headers.insert(
        "x-codex-turn-metadata",
        r#"{"request_kind":"compaction","compaction":{"trigger":"manual","reason":"user_requested","implementation":"local","phase":"summary_turn","strategy":"memento"}}"#
            .parse()
            .unwrap(),
    );

    let context = context_from_headers((), "request-1".to_string(), &headers).unwrap();
    let agent_context = context
        .get::<AgentContext>(AGENT_CONTEXT_CONTEXT_KEY)
        .expect("agent context attached");
    assert_eq!(agent_context.session_id, "codex-thread");
    assert_eq!(
        agent_context.agent_headers["x-codex-turn-metadata"],
        [headers["x-codex-turn-metadata"].to_str().unwrap()]
    );
}

#[test]
fn test_preprocessed_context_from_headers_attaches_agent_context_to_request() {
    let request = || {
        dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest::builder()
            .model("test-model".to_string())
            .token_ids(vec![1])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap()
    };

    let mut headers = HeaderMap::new();
    headers.insert("x-dynamo-session-id", "session-123".parse().unwrap());
    headers.insert("x-dynamo-parent-session-id", "parent-456".parse().unwrap());
    headers.insert("x-dynamo-session-final", "true".parse().unwrap());
    let context =
        preprocessed_context_from_headers(request(), "request-123".into(), &headers).unwrap();

    assert_eq!(context.id(), "request-123");

    // The router reads the request field; the context key must carry the same identity.
    let on_request = context
        .content()
        .agent_context
        .clone()
        .expect("request agent_context");
    assert_eq!(on_request.session_id, "session-123");
    assert_eq!(on_request.parent_session_id.as_deref(), Some("parent-456"));
    assert_eq!(on_request.session_final, Some(true));
    let in_context = context
        .get::<AgentContext>(AGENT_CONTEXT_CONTEXT_KEY)
        .expect("context agent_context");
    assert_eq!(in_context.session_id, on_request.session_id);
    assert_eq!(on_request.input_trigger, Some(InputTrigger::Other));
    assert_eq!(in_context.input_trigger, on_request.input_trigger);
    assert!(
        Arc::ptr_eq(&in_context.agent_headers, &on_request.agent_headers),
        "headers are parsed once and the captured map is shared"
    );
    assert!(
        context
            .get::<SessionAffinityId>(SESSION_AFFINITY_CONTEXT_KEY)
            .is_ok(),
        "session affinity still keyed from the same headers"
    );

    let context =
        preprocessed_context_from_headers(request(), "request-456".into(), &HeaderMap::new())
            .unwrap();
    assert_eq!(context.id(), "request-456");
    assert!(context.content().agent_context.is_none());
}

#[test]
fn test_context_from_headers_classifies_only_agent_requests() {
    let calls = std::cell::Cell::new(0);
    let classify = |_: &()| {
        calls.set(calls.get() + 1);
        InputTrigger::ToolResult
    };

    context_from_headers_with_input_trigger(
        (),
        "request-1".to_string(),
        &HeaderMap::new(),
        classify,
    )
    .unwrap();
    assert_eq!(calls.get(), 0);

    let mut headers = HeaderMap::new();
    headers.insert("x-dynamo-session-id", "session-123".parse().unwrap());
    let source =
        context_from_headers_with_input_trigger((), "request-2".to_string(), &headers, classify)
            .unwrap();
    assert_eq!(calls.get(), 1);
    assert_eq!(
        source
            .get::<AgentContext>(AGENT_CONTEXT_CONTEXT_KEY)
            .unwrap()
            .input_trigger,
        Some(InputTrigger::ToolResult)
    );

    // Routes without a classifier still send a trigger.
    let unclassified = context_from_headers((), "request-3".to_string(), &headers).unwrap();
    assert_eq!(
        unclassified
            .get::<AgentContext>(AGENT_CONTEXT_CONTEXT_KEY)
            .unwrap()
            .input_trigger,
        Some(InputTrigger::Other)
    );
}

#[test]
fn test_upstream_elapsed_follows_the_nvext_switch_and_survives_a_context_copy() {
    use std::time::Duration;

    let mut headers = HeaderMap::new();
    headers.insert("x-dynamo-elapsed-since-arrival-ms", "1500".parse().unwrap());
    headers.insert("x-dynamo-session-id", "session-123".parse().unwrap());

    let mut disabled = context_from_headers((), "request-1".to_string(), &headers).unwrap();
    attach_upstream_elapsed(&mut disabled, &headers, false);
    assert!(
        disabled
            .get::<Duration>(UPSTREAM_ELAPSED_CONTEXT_KEY)
            .is_err()
    );

    let mut source = context_from_headers((), "request-2".to_string(), &headers).unwrap();
    attach_upstream_elapsed(&mut source, &headers, true);
    let runtime_lora = resolve_runtime_lora_model(
        "base|custom:///adapter",
        &RuntimeLoraConfig { enabled: true },
        |name| name == "base",
        |name| Some(name.to_string()),
        || Ok("base".to_string()),
    )
    .unwrap()
    .unwrap();
    source.insert(RUNTIME_LORA_CONTEXT_KEY, runtime_lora.clone());
    let mut target = Context::new(());
    copy_context_metadata(&source, &mut target);
    for context in [&source, &target] {
        assert_eq!(
            *context
                .get::<Duration>(UPSTREAM_ELAPSED_CONTEXT_KEY)
                .unwrap(),
            Duration::from_millis(1500)
        );
        assert_eq!(
            context
                .get::<RuntimeLoraSelection>(RUNTIME_LORA_CONTEXT_KEY)
                .unwrap()
                .adapter_key,
            runtime_lora.adapter_key,
        );
        let affinity = context
            .get::<SessionAffinityId>(SESSION_AFFINITY_CONTEXT_KEY)
            .unwrap();
        assert_eq!(affinity.as_str(), "session-123");
    }
}

#[test]
fn test_http_error_response_from_anyhow() {
    let err = http_error_from_engine(400).unwrap_err();
    let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);
    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(response.1.message, "Bad Request");
    assert!(!response.1.message.contains("custom error message"));
}

#[test]
fn guided_decoding_conflict_maps_to_bounded_bad_request() {
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "guided_json": {
            "type": "object",
            "description": "x".repeat(1_200_000),
        },
        "guided_regex": "a+",
    }))
    .expect("request should deserialize");

    let error = request.extract_sampling_options().unwrap_err();
    let response = ErrorMessage::from_anyhow(error, BACKUP_ERROR_MESSAGE);

    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(
        response.1.message,
        "Only one guided-decoding constraint can be set; received: json, regex"
    );
}

#[test]
fn empty_pooling_cache_salt_is_rejected() {
    assert!(validate_pooling_cache_salt(None).is_ok());
    assert!(validate_pooling_cache_salt(Some("salt")).is_ok());

    let response = validate_pooling_cache_salt(Some("")).unwrap_err();
    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(
        response.1.message,
        "Parameter 'cache_salt' must be a non-empty string if provided."
    );
}

#[test]
fn semantic_422_body_is_not_reclassified() {
    let body = serde_json::to_vec(&ErrorMessage {
        message: "safe semantic message".to_string(),
        error_type: "Unprocessable Entity".to_string(),
        code: 422,
        details: None,
        context_length: None,
        metric_error_type: None,
    })
    .unwrap();

    let (message, already_recorded) = unprocessable_error_message(&body);
    assert_eq!(message, "safe semantic message");
    assert!(already_recorded);

    let (message, already_recorded) = unprocessable_error_message(b"raw validator rejection");
    assert_eq!(message, "raw validator rejection");
    assert!(!already_recorded);
}

#[tokio::test]
#[serial_test::serial(failure_metrics)]
async fn json_error_middleware_preserves_handler_422_and_normalizes_extractors() {
    use tower::ServiceExt;

    let router = Router::new()
        .route(
            "/http",
            axum::routing::get(|| async {
                ErrorMessage::from_backend_http_error(HttpError {
                    code: 422,
                    message: "private token=secret".to_string(),
                })
            }),
        )
        .route(
            "/extractor",
            axum::routing::post(|Json(_): Json<Vec<u32>>| async {}),
        )
        .route(
            "/raw",
            axum::routing::get(|| async {
                (StatusCode::UNPROCESSABLE_ENTITY, "raw validator rejection")
            }),
        )
        .layer(middleware::from_fn(smart_json_error_middleware));

    for (path, expected) in [("/http", 422), ("/extractor", 400), ("/raw", 400)] {
        let mut request = Request::builder().uri(path);
        let body = if path == "/extractor" {
            request = request
                .method("POST")
                .header("content-type", "application/json");
            Body::from("{\"valid\":true}")
        } else {
            Body::empty()
        };
        let response = router
            .clone()
            .oneshot(request.body(body).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), expected, "{path}");
        let bytes = axum::body::to_bytes(response.into_body(), get_body_limit())
            .await
            .unwrap();
        let body: ErrorMessage = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body.code, expected, "{path}");
        assert!(
            !String::from_utf8_lossy(&bytes).contains("secret"),
            "{path}"
        );
    }
}

#[test]
fn test_check_ready_rejects_draining_service() {
    let service = service_v2::HttpService::builder().build().unwrap();
    let state = service.state_clone();

    assert!(check_ready(&state).is_ok());

    state.start_draining();
    let response = check_ready(&state).unwrap_err();
    assert_eq!(response.0, StatusCode::SERVICE_UNAVAILABLE);
}

fn media_rejection_state(enabled: bool, status_code: u16) -> Arc<service_v2::State> {
    service_v2::HttpService::builder()
        .media_rejection(
            dynamo_model_card::frontend_config::MediaRejectionConfig::new(enabled, status_code)
                .unwrap(),
        )
        .build()
        .unwrap()
        .state_clone()
}

fn chat_request_from_json(value: serde_json::Value) -> NvCreateChatCompletionRequest {
    serde_json::from_value(value).expect("valid chat request")
}

fn chat_request_with_history_image() -> NvCreateChatCompletionRequest {
    chat_request_from_json(serde_json::json!({
        "model": "test-model",
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "now continue"}
        ]
    }))
}

#[test]
fn test_reject_media_refuses_history_image_with_configured_status() {
    let state = media_rejection_state(true, 429);

    let (status, Json(body)) =
        reject_media_if_configured(&state, &chat_request_with_history_image()).unwrap_err();

    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(body.code, 429);
    assert_eq!(
        body.message,
        "Model does not accept image input; received unsupported content type 'image_url'."
    );
    assert_eq!(
        extract_error_type_from_response(&(status, Json(body))),
        ErrorType::UnsupportedModality
    );
}

#[test]
fn test_reject_media_default_status_is_unsupported_media_type() {
    let state = media_rejection_state(
        true,
        dynamo_model_card::frontend_config::DEFAULT_REJECT_MEDIA_STATUS_CODE,
    );

    let (status, Json(body)) =
        reject_media_if_configured(&state, &chat_request_with_history_image()).unwrap_err();

    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(body.error_type, "Unsupported Media Type");
}

#[test]
fn test_reject_media_refuses_media_in_tool_message() {
    let state = media_rejection_state(true, 415);
    let request = chat_request_from_json(serde_json::json!({
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "take a screenshot"},
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "screenshot", "arguments": "{}"}
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
            ]}
        ]
    }));

    let refusal = media_refusal(&state, &request).expect("tool image is refused");
    assert!(refusal.message.contains("'image_url'"));
}

#[test]
fn test_reject_media_allows_text_only_and_disabled() {
    let text_only = chat_request_from_json(serde_json::json!({
        "model": "test-model",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "bye"}
        ]
    }));
    assert!(reject_media_if_configured(&media_rejection_state(true, 429), &text_only).is_ok());

    let disabled = media_rejection_state(false, 429);
    assert!(reject_media_if_configured(&disabled, &chat_request_with_history_image()).is_ok());
}

#[test]
fn test_error_response_from_anyhow_out_of_range() {
    // Backend-supplied messages outside the 4xx range must NOT be
    // forwarded to the client — they may include internal paths. 503 keeps
    // its status, matching the streaming path
    // (`test_check_for_backend_error_with_503_preserves_status`); the rest
    // answer 500.
    for (code, expected_status) in [
        (399u16, 500u16),
        (500, 500),
        (501, 500),
        (503, 503),
        (507, 500),
    ] {
        let err = http_error_from_engine(code).unwrap_err();
        let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);
        assert_eq!(response.0.as_u16(), expected_status, "status for {code}");
        assert_eq!(response.1.code, expected_status, "body code for {code}");
        assert_eq!(response.1.message, "Internal server error");
        assert!(
            !response.1.message.contains("custom error message"),
            "client response must not include the backend-supplied HttpError message"
        );
    }
}

#[test]
fn unclassified_backend_error_hides_unmarked_message() {
    let backend_payload = std::io::Error::other("backend payload");
    let response = backend_error_response(
        BackendErrorInfo {
            message: "unsupported image format".to_string(),
            status: StatusCode::UNSUPPORTED_MEDIA_TYPE,
            has_explicit_status: true,
            semantic: Some(dynamo_runtime::error::DynamoError::from(
                &backend_payload as &(dyn std::error::Error + 'static),
            )),
            sanitized: None,
            metric_error_type: None,
        },
        true,
    );

    assert_eq!(response.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(response.1.message, "Unsupported Media Type");
    assert!(!response.1.message.contains("unsupported image format"));
}

#[test]
fn classified_internal_error_ignores_backend_http_status() {
    let response = backend_error_response(
        BackendErrorInfo {
            message: "backend unavailable".to_string(),
            status: StatusCode::SERVICE_UNAVAILABLE,
            has_explicit_status: true,
            semantic: Some(
                dynamo_runtime::error::DynamoError::builder()
                    .class(dynamo_runtime::error::ErrorClass::Internal)
                    .build(),
            ),
            sanitized: None,
            metric_error_type: None,
        },
        true,
    );

    assert_eq!(response.0, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(response.1.message, "Internal server error");
}

#[test]
fn test_from_http_error_sanitizes_499_message() {
    // Backend may construct HttpError { code: 499, message: "..." }; that
    // message can carry context IDs / queue paths and must not leak.
    let err = HttpError {
        code: 499,
        message: "session abc-123 cancelled at /srv/queue.py:42".to_string(),
    };
    let response = ErrorMessage::from_http_error(ErrorClass::Internal, err);
    assert_eq!(response.0.as_u16(), 499);
    assert_eq!(response.1.code, 499);
    assert_eq!(response.1.message, "Request cancelled");
    assert!(!response.1.message.contains("abc-123"));
    assert!(!response.1.message.contains("/srv/queue.py"));
}

#[test]
fn test_from_http_error_preserves_529_overload_status() {
    // A deliberate load shed must stay distinguishable from an internal
    // error. The body is still sanitized: it may carry internal paths.
    let err = HttpError {
        code: 529,
        message: "site overloaded at /srv/pool.py:12".to_string(),
    };
    let response = ErrorMessage::from_http_error(ErrorClass::Internal, err);
    assert_eq!(response.0.as_u16(), 529);
    assert_eq!(response.1.code, 529);
    assert_eq!(response.1.error_type, "Overloaded");
    let metric = extract_error_type_from_response(&response);
    assert_eq!(metric, ErrorType::Overload);
    assert!(
        !response.1.message.contains("/srv/pool.py"),
        "client response must not include the backend-supplied path"
    );
    assert!(
        !response.1.message.contains("site overloaded"),
        "client response must not include the backend-supplied HttpError message"
    );
}

#[test]
fn test_from_http_error_rejects_out_of_range_code() {
    // Codes outside the HTTP status space fall back to a sanitized 500.
    let err = HttpError {
        code: 1000,
        message: "bogus status from /srv/backend.py:7".to_string(),
    };
    let response = ErrorMessage::from_http_error(ErrorClass::Internal, err);
    assert_eq!(response.0, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(response.1.code, 500);
    assert_eq!(response.1.message, "Internal server error");
    assert!(!response.1.message.contains("/srv/backend.py"));
}

/// Read the tunnelled backend status out of an error response body.
fn tunnelled_backend_status(response: &ErrorResponse) -> Option<u64> {
    response.1.details.as_ref()?.get("backend_status")?.as_u64()
}

#[test]
fn test_from_http_error_coerces_unlisted_5xx_and_tunnels_status() {
    // The client sees a generic 500 while the asserted status survives in
    // `details`. 507 is a WebDAV code no Dynamo component emits; 501 is
    // what the previous blanket pass-through forwarded verbatim.
    for code in [501u16, 502, 507] {
        let response = ErrorMessage::from_http_error(
            ErrorClass::InvalidRequest,
            HttpError {
                code,
                message: format!("engine failure {code} at /srv/pool.py:12"),
            },
        );
        assert_eq!(
            response.0,
            StatusCode::INTERNAL_SERVER_ERROR,
            "status {code}"
        );
        assert_eq!(response.1.code, 500, "body code {code}");
        assert_eq!(response.1.message, "Internal server error");
        assert_eq!(
            tunnelled_backend_status(&response),
            Some(u64::from(code)),
            "asserted status must be tunnelled for {code}"
        );
        // `details` carries a number, never the backend's prose.
        let serialized = serde_json::to_string(&response.1.0).unwrap();
        assert!(
            !serialized.contains("/srv/pool.py"),
            "serialized body must not include the backend-supplied path for {code}"
        );
        assert!(
            !serialized.contains("engine failure"),
            "serialized body must not include the backend-supplied message for {code}"
        );
    }
}

#[test]
fn test_from_http_error_preserves_retryable_5xx_without_tunnel() {
    // These two survive on the status line, so nothing lands in `details`.
    for status in [StatusCode::SERVICE_UNAVAILABLE, overload_status_code()] {
        let response = ErrorMessage::from_http_error(
            ErrorClass::InvalidRequest,
            HttpError {
                code: status.as_u16(),
                message: "shedding load at /srv/pool.py:12".to_string(),
            },
        );
        assert_eq!(response.0, status);
        assert_eq!(response.1.code, status.as_u16());
        assert_eq!(response.1.message, "Internal server error");
        assert_eq!(
            tunnelled_backend_status(&response),
            None,
            "a preserved status must not also be tunnelled"
        );
    }
}

#[test]
fn test_from_http_error_forwards_4xx_verbatim() {
    // The 5xx allowlist leaves 4xx alone: the backend's own description is
    // what the caller needs (e.g. the in-tree 415 from image loading).
    let response = ErrorMessage::from_http_error(
        ErrorClass::InvalidRequest,
        HttpError {
            code: 415,
            message: "Unsupported Media Type: image/tiff".to_string(),
        },
    );
    assert_eq!(response.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(response.1.code, 415);
    assert_eq!(response.1.message, "Unsupported Media Type: image/tiff");
    assert_eq!(tunnelled_backend_status(&response), None);
}

#[test]
fn test_other_error_response_from_anyhow() {
    // Non-HttpError anyhow chains must NOT be exposed to the client; only
    // the static backup message should appear in the response.
    let err = other_error_from_engine().unwrap_err();
    let leaked_chain = format!("{err:#}");
    let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);
    assert_eq!(response.0, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(response.1.message, BACKUP_ERROR_MESSAGE);
    assert!(
        !response.1.message.contains(&leaked_chain),
        "client response must not contain the anyhow error chain"
    );
}

#[test]
fn overload_errors_preserve_the_http_529_contract() {
    use dynamo_runtime::error::{DynamoError, ErrorType};
    use dynamo_runtime::pipeline::error::PipelineError;

    for (error_type, message) in [
        (
            ErrorType::ResourceExhausted,
            "All workers are busy, please retry later",
        ),
        (
            ErrorType::WorkerOverloaded,
            "Selected worker is overloaded, please retry later",
        ),
    ] {
        let cause = PipelineError::ServiceOverloaded(message.to_string());
        let err: anyhow::Error = DynamoError::builder()
            .error_type(error_type)
            .message(message)
            .cause(cause)
            .build()
            .into();
        let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);
        assert_eq!(response.0.as_u16(), 529);
        assert_eq!(response.1.code, 529);
        assert_eq!(response.1.error_type, "Overloaded");
        assert_eq!(response.1.message, "Service temporarily overloaded");
        assert!(
            !response.1.message.contains(message),
            "client response must not include the underlying engine message"
        );
    }

    // A worker's refusal as the request plane delivers it — decoded from
    // its prologue, then the cause of a pre-stream `CannotConnect` — is the
    // same rejected overload whether it is the whole worker's or one DP
    // rank's.
    use dynamo_runtime::pipeline::network::StreamPrologueError;
    use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;

    let delivered_refusal = |error_type: ErrorType| -> anyhow::Error {
        let refusal = DynamoError::builder()
            .error_type(error_type)
            .message("Server overloaded")
            .build();
        let delivered: DynamoError =
            serde_json::from_value(serde_json::to_value(refusal).unwrap()).unwrap();
        pre_stream_failure_error(StreamPrologueError::new("Server overloaded", delivered)).into()
    };
    for error_type in [
        ErrorType::WorkerOverloaded,
        ErrorType::WorkerRankOverloaded(4),
    ] {
        let err = delivered_refusal(error_type);
        assert!(
            dynamo_error::request_was_rejected(err.as_ref()),
            "{error_type:?}"
        );
        let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);
        assert_eq!(response.0.as_u16(), 529, "{error_type:?}");
        assert_eq!(response.1.error_type, "Overloaded");
    }

    // A rank's refusal as the last failure recorded, as the routing host
    // records it, for a request migration has no untried worker left for:
    // the exhaustion error is an overload too.
    let migration = dynamo_frontend_protocols::request_state::migration::MigrationState::default();
    migration.record_failure(
        7,
        delivered_refusal(ErrorType::WorkerRankOverloaded(4))
            .chain()
            .find_map(|cause| cause.downcast_ref::<DynamoError>().cloned()),
    );
    let exhausted = migration.exhausted_error().expect("a failure was recorded");
    assert_eq!(exhausted.error_type(), ErrorType::ResourceExhausted);
    let response = ErrorMessage::from_anyhow(anyhow::anyhow!(exhausted), BACKUP_ERROR_MESSAGE);
    assert_eq!(response.0.as_u16(), 529);
    assert_eq!(response.1.error_type, "Overloaded");
}

#[test]
fn backend_overload_reports_overload_status_not_worker_status() {
    use dynamo_runtime::error::{DynamoError, ErrorType};

    // Production path: a vLLM worker rejects on its own slot limit and puts
    // 503 in the payload. The chain says ResourceExhausted, so the client
    // must see the overload status rather than a generic outage.
    let event: Annotated<NvCreateChatCompletionStreamResponse> = Annotated {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: None,
        error: Some(
            DynamoError::builder()
                .error_type(ErrorType::ResourceExhausted)
                .message(
                    r#"{"message":"Worker local total request limit reached (32/32)","code":503}"#,
                )
                .build(),
        ),
    };

    let backend_error =
        extract_backend_error_if_present(&event).expect("error event should be extracted");
    assert_eq!(backend_error.status, overload_status_code());
    assert_eq!(backend_error.status.as_u16(), 529);
    assert!(backend_error.message.contains("request limit reached"));
    // Carried, not re-derived from the status — this is what keeps the
    // rendering identical to the admission path at any configured status.
    assert!(matches!(
        backend_error.sanitized,
        Some(SanitizedError::Overloaded)
    ));
}

#[test]
fn backend_non_overload_status_is_still_preserved() {
    use dynamo_runtime::error::{DynamoError, ErrorType};

    // The override is scoped to capacity rejections; a genuine backend
    // failure must keep the status the worker chose.
    let event: Annotated<NvCreateChatCompletionStreamResponse> = Annotated {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: None,
        error: Some(
            DynamoError::builder()
                .error_type(ErrorType::Unknown)
                .message(r#"{"message":"engine crashed","code":503}"#)
                .build(),
        ),
    };

    let backend_error =
        extract_backend_error_if_present(&event).expect("error event should be extracted");
    assert_eq!(backend_error.status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(backend_error.sanitized.is_none());
}

#[test]
fn overload_causes_are_used_only_without_a_classified_outer_error() {
    for (class, expected_status, expected_type) in [
        (
            ErrorClass::Unknown,
            overload_status_code(),
            ErrorType::Overload,
        ),
        (
            ErrorClass::InvalidRequest,
            StatusCode::BAD_REQUEST,
            ErrorType::Validation,
        ),
        (
            ErrorClass::Internal,
            StatusCode::INTERNAL_SERVER_ERROR,
            ErrorType::Internal,
        ),
    ] {
        let error = DynamoError::builder()
            .class(class)
            .diagnostic("private source")
            .cause(
                DynamoError::builder()
                    .class(ErrorClass::WorkerOverloaded)
                    .build(),
            )
            .build();
        let event: Annotated<serde_json::Value> = Annotated {
            data: None,
            id: None,
            event: Some("error".into()),
            comment: None,
            error: Some(error),
        };
        let response =
            backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
        assert_eq!(response.0, expected_status);
        assert_eq!(extract_error_type_from_response(&response), expected_type);
        assert_eq!(
            stream_error_type(event.error.as_ref().unwrap()),
            expected_type
        );
        assert!(!response.1.message.contains("private"));
    }
}

#[test]
fn backend_overload_is_sanitized_at_a_non_5xx_overload_status() {
    // DYN_HTTP_OVERLOAD_STATUS_CODE accepts 200-999. Deriving the category
    // from the status alone sends a 4xx overload down the forward-verbatim
    // path, leaking the worker's internal text; a 2xx/3xx one down the
    // coerce-to-500 path, dropping the configured status. The carried
    // category avoids both, so the worker path renders exactly like the
    // admission path at every configured value.
    let response = backend_error_response(
        BackendErrorInfo {
            message: "Worker local total request limit reached (32/32)".to_string(),
            status: StatusCode::TOO_MANY_REQUESTS,
            has_explicit_status: false,
            semantic: None,
            sanitized: Some(SanitizedError::Overloaded),
            metric_error_type: Some(ErrorType::Overload),
        },
        true,
    );

    assert_eq!(response.0, overload_status_code());
    assert_eq!(response.1.code, overload_status_code().as_u16());
    assert_eq!(response.1.message, SanitizedError::Overloaded.to_string());
    assert!(!response.1.message.contains("32/32"));
}

#[test]
fn canonical_backend_cancellation_is_not_coerced_to_internal() {
    let cancelled = dynamo_runtime::error::DynamoError::builder()
        .class(dynamo_runtime::error::ErrorClass::Cancelled)
        .reason(dynamo_runtime::error::ErrorReason::new("request.cancelled").unwrap())
        .build();
    let response = backend_error_response(
        BackendErrorInfo {
            message: "backend stopped".to_string(),
            status: StatusCode::INTERNAL_SERVER_ERROR,
            has_explicit_status: false,
            semantic: Some(cancelled),
            sanitized: None,
            metric_error_type: None,
        },
        true,
    );

    assert_eq!(response.0.as_u16(), 499);
    assert_eq!(response.1.message, "Request cancelled");
}

#[test]
fn legacy_backend_cancellation_is_not_coerced_to_internal() {
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

    let cancelled = DynamoError::builder()
        .error_type(ErrorType::Backend(BackendError::Cancelled))
        .build();
    let response = backend_error_response(
        BackendErrorInfo {
            message: "backend stopped".to_string(),
            status: StatusCode::INTERNAL_SERVER_ERROR,
            has_explicit_status: false,
            semantic: Some(cancelled),
            sanitized: None,
            metric_error_type: None,
        },
        true,
    );

    assert_eq!(response.0.as_u16(), 499);
    assert_eq!(response.1.message, "Request cancelled");
}

#[test]
#[serial_test::serial(failure_metrics)]
fn explicit_backend_status_survives_semantic_wire_and_legacy_rendering() {
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorClass, ErrorType};

    let message = "private backend detail token=secret";
    for (code, class) in [
        (400, ErrorClass::InvalidRequest),
        (404, ErrorClass::NotFound),
        (429, ErrorClass::RateLimited),
        (503, ErrorClass::Unavailable),
        (504, ErrorClass::DeadlineExceeded),
        (500, ErrorClass::Internal),
    ] {
        let diagnostic = serde_json::json!({"message": message, "code": code}).to_string();
        let builder = DynamoError::builder().class(class).diagnostic(&diagnostic);
        let wire = serde_json::to_value(builder.build()).unwrap();
        let semantic: DynamoError = serde_json::from_value(wire).unwrap();
        let unary = ErrorMessage::from_anyhow(anyhow::Error::new(semantic.clone()), "failed");
        let streaming = |error| {
            let event = Annotated::<NvCreateChatCompletionStreamResponse> {
                data: None,
                id: None,
                event: Some("error".to_string()),
                comment: None,
                error: Some(error),
            };
            backend_error_response(extract_backend_error_if_present(&event).unwrap(), false)
        };
        let legacy = DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::Unknown))
            .message(diagnostic)
            .build();
        let direct = ErrorMessage::from_backend_http_error(HttpError {
            code,
            message: message.to_string(),
        });
        for (path, response) in [
            ("semantic unary", unary),
            ("semantic streaming", streaming(semantic)),
            ("legacy streaming", streaming(legacy)),
            ("direct HTTP", direct),
        ] {
            assert_eq!(response.0.as_u16(), code, "{path} {code}");
            assert_eq!(response.1.code, code, "{path} {code}");
            assert!(
                !serde_json::to_string(&response.1.0)
                    .unwrap()
                    .contains("secret"),
                "{path} {code}"
            );
        }
    }
}

#[test]
fn private_worker_envelopes_preserve_legacy_status_policy() {
    for (code, class, expected_status, expected_message) in [
        (408, ErrorClass::DeadlineExceeded, 408, "Request Timeout"),
        (
            431,
            ErrorClass::PayloadTooLarge,
            431,
            "Request Header Fields Too Large",
        ),
        (
            501,
            ErrorClass::NotImplemented,
            500,
            "Internal server error",
        ),
        (
            502,
            ErrorClass::BackendProtocol,
            500,
            "Internal server error",
        ),
        (
            503,
            ErrorClass::Unavailable,
            503,
            "Service temporarily unavailable",
        ),
        (
            504,
            ErrorClass::DeadlineExceeded,
            504,
            "Request deadline exceeded",
        ),
    ] {
        let event = Annotated::<serde_json::Value> {
            data: None,
            id: None,
            event: Some("error".into()),
            comment: None,
            error: Some(
                DynamoError::builder()
                    .class(class)
                    .diagnostic(
                        serde_json::json!({"code": code, "message": "private worker detail"})
                            .to_string(),
                    )
                    .build(),
            ),
        };
        let response =
            backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
        assert_eq!(response.0.as_u16(), expected_status, "worker status {code}");
        assert_eq!(response.1.message, expected_message, "worker status {code}");
    }
}

#[test]
fn public_message_keeps_semantic_status_over_legacy_envelope() {
    for status in [415, 422] {
        let error = DynamoError::builder()
            .class(ErrorClass::InvalidRequest)
            .diagnostic(
                serde_json::json!({"code": status, "message": "private token=secret"}).to_string(),
            )
            .public_message("Invalid input")
            .build();
        let event = Annotated::<serde_json::Value> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: None,
            error: Some(error),
        };
        let response =
            backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.message, "Invalid input");
        assert!(
            !serde_json::to_string(&response.1.0)
                .unwrap()
                .contains("secret")
        );
    }
}

#[test]
fn projected_legacy_errors_keep_status_without_promoting_incompatible_identity() {
    use dynamo_runtime::error::{BackendError, ErrorType as RuntimeErrorType};
    for (kind, expected_status, expected_message) in [
        (
            RuntimeErrorType::Backend(BackendError::Unknown),
            422,
            "invalid_lora_adapter",
        ),
        (
            RuntimeErrorType::Unavailable,
            503,
            "Service temporarily unavailable",
        ),
        (
            RuntimeErrorType::InvalidRequest,
            400,
            "invalid_lora_adapter",
        ),
    ] {
        let error = DynamoError::builder()
            .error_type(kind)
            .diagnostic(r#"{"code":422,"message":"invalid_lora_adapter"}"#)
            .cause(std::io::Error::other("opaque:///private?token=secret"))
            .build();
        let event: Annotated<serde_json::Value> = Annotated {
            data: None,
            id: None,
            event: Some("error".into()),
            comment: None,
            error: Some(dynamo_frontend_protocols::worker::lora_errors::project_error(&error)),
        };
        let response =
            backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
        assert_eq!(response.0.as_u16(), expected_status);
        assert_eq!(response.1.message, expected_message);
        assert!(
            !serde_json::to_string(&response.1.0)
                .unwrap()
                .contains("secret")
        );
    }
}

#[test]
fn runtime_engine_diagnostics_are_projected_before_logging() {
    use std::io::{Read, Seek, SeekFrom};

    let _interest_guard = crate::test_utils::tracing_interest_guard();
    let mut output = tempfile::tempfile().unwrap();
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_writer(output.try_clone().unwrap())
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let base = engine_error_response(anyhow::anyhow!("tokenizer detail"), false, "Failed");
        let runtime = engine_error_response(
            anyhow::anyhow!("private adapter diagnostic"),
            true,
            "Failed",
        );
        assert_eq!(base.0, runtime.0);
        assert_eq!(base.1.message, runtime.1.message);
        for error in [
            anyhow::Error::new(HttpError {
                code: 500,
                message: "private adapter diagnostic".into(),
            }),
            DynamoError::builder()
                .class(ErrorClass::Internal)
                .diagnostic("private adapter diagnostic")
                .build()
                .into(),
        ] {
            let response = engine_error_response(error, true, "Failed");
            assert_eq!(response.0, StatusCode::INTERNAL_SERVER_ERROR);
        }
        let cancelled = engine_error_response(
            DynamoError::builder()
                .class(ErrorClass::Cancelled)
                .diagnostic("private adapter diagnostic")
                .build()
                .into(),
            true,
            "Failed",
        );
        assert_eq!(cancelled.0.as_u16(), 499);
    });
    output.seek(SeekFrom::Start(0)).unwrap();
    let mut logs = String::new();
    output.read_to_string(&mut logs).unwrap();
    assert!(logs.contains("tokenizer detail"), "{logs}");
    assert!(!logs.contains("private adapter diagnostic"), "{logs}");
}

#[test]
fn runtime_legacy_timeout_keeps_safe_symbol_and_timeout_metric() {
    let timeout = || HttpError {
        code: 504,
        message: "runtime_lora_resolve_timeout".into(),
    };
    let generic = engine_error_response(timeout().into(), false, "Failed");
    assert_eq!(generic.0, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(generic.1.message, "Internal server error");
    let unary = engine_error_response(timeout().into(), true, "Failed");
    assert_eq!(unary.0, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(unary.1.message, "runtime_lora_resolve_timeout");
    assert_eq!(
        extract_error_type_from_response(&unary),
        ErrorType::ResponseTimeout
    );

    let mut event = Annotated::<dynamo_frontend_protocols::worker::llm_backend::BackendOutput> {
        data: None,
        id: None,
        comment: Some(vec![
            r#"{"code":504,"message":"runtime_lora_resolve_timeout"}"#.into(),
        ]),
        event: Some("error".into()),
        error: None,
    };
    lora_errors::project_backend_output(&mut event);
    let stream = backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
    assert_eq!(stream.0, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(stream.1.message, "runtime_lora_resolve_timeout");
    assert_eq!(
        extract_error_type_from_response(&stream),
        ErrorType::ResponseTimeout
    );
}

#[test]
fn public_runtime_symbols_survive_legacy_envelope_rendering() {
    use dynamo_runtime::error::{DynamoError, ErrorClass};

    for (status, class, symbol) in [
        (400, ErrorClass::InvalidRequest, "invalid_lora_model_id"),
        (404, ErrorClass::NotFound, "lora_not_found"),
        (429, ErrorClass::RateLimited, "lora_capacity_exceeded"),
        (500, ErrorClass::Internal, "lora_plugin_error"),
        (503, ErrorClass::Unavailable, "lora_resolver_unavailable"),
        (
            504,
            ErrorClass::DeadlineExceeded,
            "runtime_lora_resolve_timeout",
        ),
    ] {
        let builder = DynamoError::builder()
            .class(class)
            .diagnostic(
                serde_json::json!({
                    "code": status,
                    "message": "private token=secret provider:///path",
                })
                .to_string(),
            )
            .public_message(symbol);
        let error = serde_json::from_value(serde_json::to_value(builder.build()).unwrap()).unwrap();
        let event = Annotated::<serde_json::Value> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: None,
            error: Some(error),
        };
        let response =
            backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
        assert_eq!(response.0.as_u16(), status);
        assert_eq!(response.1.message, symbol);
        assert!(
            !serde_json::to_string(&response.1.0)
                .unwrap()
                .contains("secret")
        );
    }
}

#[test]
#[serial_test::serial(failure_metrics)]
fn legacy_runtime_symbols_require_exact_status_and_message() {
    use dynamo_runtime::error::{BackendError, ErrorType};

    for (status, message, expected) in [
        (422, "invalid_lora_adapter", "invalid_lora_adapter"),
        (
            422,
            "invalid_lora_adapter token=secret",
            "Unprocessable Entity",
        ),
        (400, "invalid_lora_adapter", "Bad Request"),
    ] {
        let direct = ErrorMessage::from_backend_http_error(HttpError {
            code: status,
            message: message.to_string(),
        });
        let event = Annotated::<serde_json::Value> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: None,
            error: Some(
                DynamoError::builder()
                    .error_type(ErrorType::Backend(BackendError::Unknown))
                    .message(serde_json::json!({"code": status, "message": message}).to_string())
                    .build(),
            ),
        };
        let legacy =
            backend_error_response(extract_backend_error_if_present(&event).unwrap(), false);
        for response in [direct, legacy] {
            assert_eq!(response.0.as_u16(), status);
            assert_eq!(response.1.message, expected);
            assert!(
                !serde_json::to_string(&response.1.0)
                    .unwrap()
                    .contains("secret")
            );
        }
    }
}

#[test]
fn backend_resolver_timeout_keeps_sanitized_gateway_status() {
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

    let message = "private timeout at /srv/provider.py token=secret";
    let unary = ErrorMessage::from_backend_http_error(HttpError {
        code: 504,
        message: message.to_string(),
    });
    let event = Annotated::<NvCreateChatCompletionStreamResponse> {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: None,
        error: Some(
            DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::Unknown))
                .message(serde_json::json!({"message": message, "code": 504}).to_string())
                .build(),
        ),
    };
    let streaming = backend_error_response(
        extract_backend_error_if_present(&event).expect("backend timeout envelope"),
        false,
    );
    for response in [unary, streaming] {
        assert_eq!(response.0, StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(response.1.code, 504);
        assert_eq!(response.1.error_type, "Gateway Timeout");
        assert_eq!(response.1.message, "Internal server error");
        assert!(response.1.details.is_none());
        assert!(
            !serde_json::to_string(&response.1.0)
                .unwrap()
                .contains("secret")
        );
    }
}

#[test]
fn legacy_python_worker_503_envelope_is_supported() {
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

    // Older Python workers encoded HTTP-like exceptions as Backend(Unknown)
    // with a JSON envelope. Keep this bounded compatibility path during
    // rolling upgrades; current producers carry ErrorClass::Unavailable
    // directly.
    let event: Annotated<NvCreateChatCompletionStreamResponse> = Annotated {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: None,
        error: Some(
            DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::Unknown))
                .message(
                    r#"{"message":"Worker local total request limit reached (32/32)","code":503}"#,
                )
                .build(),
        ),
    };

    // The legacy shape has no capacity signal, so the overload override does
    // not engage.
    assert!(!dynamo_error::request_was_rejected(
        event.error.as_ref().expect("error is set")
    ));

    let backend_error =
        extract_backend_error_if_present(&event).expect("error event should be extracted");
    assert_eq!(backend_error.status, StatusCode::SERVICE_UNAVAILABLE);

    let response = backend_error_response(backend_error, false);
    assert_eq!(response.0, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.1.message, "Internal server error");
}

#[test]
fn legacy_python_worker_client_status_envelopes_are_supported() {
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

    for (code, expected_status, expected_message) in [
        (
            415,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Unsupported Media Type",
        ),
        (429, StatusCode::TOO_MANY_REQUESTS, "Too Many Requests"),
    ] {
        let event: Annotated<NvCreateChatCompletionStreamResponse> = Annotated {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: None,
            error: Some(
                DynamoError::builder()
                    .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                    .message(format!(
                        r#"{{"message":"private backend detail","code":{code}}}"#
                    ))
                    .build(),
            ),
        };

        let backend_error =
            extract_backend_error_if_present(&event).expect("error event should be extracted");
        let response = backend_error_response(backend_error, false);
        assert_eq!(response.0, expected_status);
        assert_eq!(response.1.message, expected_message);
        assert!(!response.1.message.contains("private backend detail"));
    }
}

#[test]
fn unavailable_error_response_from_anyhow() {
    use dynamo_runtime::error::{DynamoError, ErrorType};

    // The pool-scoped and worker-scoped flavors both reach the client as 503
    // when migration cannot retry them.
    for (error_type, message) in [
        (
            ErrorType::Unavailable,
            "No workers available for endpoint test/worker/generate",
        ),
        (
            ErrorType::WorkerUnavailable,
            "Server unavailable: unknown endpoint a/generate",
        ),
    ] {
        let err: anyhow::Error = DynamoError::builder()
            .error_type(error_type)
            .message(message)
            .build()
            .into();
        let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0, StatusCode::SERVICE_UNAVAILABLE, "{error_type}");
        assert_eq!(response.1.code, StatusCode::SERVICE_UNAVAILABLE.as_u16());
        assert_eq!(response.1.message, "Service temporarily unavailable");
    }
}

#[test]
fn response_timeout_from_anyhow_preserves_terminal_outcome() {
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType as DynamoErrorType};

    for error_type in [
        DynamoErrorType::DeadlineExceeded,
        DynamoErrorType::ResponseTimeout,
        DynamoErrorType::ConnectionTimeout,
        DynamoErrorType::Backend(BackendError::ResponseTimeout),
        DynamoErrorType::Backend(BackendError::ConnectionTimeout),
    ] {
        let err = anyhow::Error::new(
            DynamoError::builder()
                .error_type(error_type)
                .message("typed timeout")
                .build(),
        )
        .context("outer request error");
        let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0, StatusCode::GATEWAY_TIMEOUT, "{error_type:?}");
        assert_eq!(response.1.code, StatusCode::GATEWAY_TIMEOUT.as_u16());
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::Internal,
            "{error_type:?}",
        );
        assert_eq!(
            terminal_outcome_for_error_response(&response),
            TerminalOutcome::TimedOut,
            "{error_type:?}",
        );
    }
}

#[test]
fn terminal_outcome_uses_semantic_error_type() {
    let mut response = (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(ErrorMessage {
            message: "request rejected because the service is overloaded".to_string(),
            error_type: "service_unavailable".to_string(),
            code: StatusCode::SERVICE_UNAVAILABLE.as_u16(),
            details: None,
            context_length: None,
            metric_error_type: Some(ErrorType::Overload),
        }),
    );

    for status in [503, 504, 529] {
        response.0 = StatusCode::from_u16(status).unwrap();
        response.1.code = status;
        assert_eq!(
            terminal_outcome_for_error_response(&response),
            TerminalOutcome::Rejected
        );
    }
}

#[test]
fn lifecycle_json_rejections_preserve_validation_category() {
    for body in [b"{".as_slice(), br#"{"model":42}"#.as_slice()] {
        let response =
            parse_json_request::<NvCreateChatCompletionRequest>("chat completions", body)
                .expect_err("invalid request must be rejected");
        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::Validation
        );
        assert_eq!(
            terminal_outcome_for_error_response(&response),
            TerminalOutcome::Rejected
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn lifecycle_disabled_spawn_preserves_http_parent() {
    use tracing::instrument::WithSubscriber;

    let _interest_guard = crate::test_utils::tracing_interest_guard();
    let subscriber = tracing_subscriber::registry();
    async {
        let http = tracing::info_span!("http-request");
        let expected = http.id().expect("HTTP span must be enabled");
        async {
            let lifecycle = LifecycleTrace::new(false).start_request();
            assert!(lifecycle.span().is_disabled());
            let task = async { tracing::Span::current().id() }
                .instrument(lifecycle.span().or_current())
                .with_current_subscriber();
            assert_eq!(tokio::spawn(task).await.unwrap(), Some(expected));
        }
        .instrument(http)
        .await;
    }
    .with_subscriber(subscriber)
    .await;
}

#[derive(Clone, Default)]
struct LifecycleOutcomeCapture(
    Arc<std::sync::Mutex<Vec<String>>>,
    Arc<std::sync::Mutex<Vec<u64>>>,
    Arc<std::sync::atomic::AtomicBool>,
);

impl<S> tracing_subscriber::Layer<S> for LifecycleOutcomeCapture
where
    S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
{
    fn on_close(&self, id: tracing::Id, ctx: tracing_subscriber::layer::Context<'_, S>) {
        if ctx.span(&id).unwrap().metadata().name() == "request.lifecycle" {
            self.2.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    fn on_record(
        &self,
        _id: &tracing::Id,
        values: &tracing::span::Record<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        struct OutcomeVisitor<'a>(&'a mut Vec<String>, &'a mut Vec<u64>);
        impl tracing::field::Visit for OutcomeVisitor<'_> {
            fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
                if field.name() == "dynamo.request.terminal.timestamp_unix_ns" {
                    self.1.push(value);
                }
            }
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "dynamo.request.terminal.outcome" {
                    self.0.push(format!("{value:?}"));
                }
            }

            fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                if field.name() == "dynamo.request.terminal.outcome" {
                    self.0.push(value.to_string());
                }
            }
        }
        values.record(&mut OutcomeVisitor(
            &mut self.0.lock().unwrap(),
            &mut self.1.lock().unwrap(),
        ));
    }
}

#[test]
fn lifecycle_unpolled_task_is_cancelled() {
    use tracing_subscriber::prelude::*;

    let capture = LifecycleOutcomeCapture::default();
    let _interest_guard = crate::test_utils::tracing_interest_guard();
    let subscriber = tracing_subscriber::registry().with(capture.clone());
    tracing::subscriber::with_default(subscriber, || {
        let request = LifecycleTrace::new(true).start_request();
        let future = classify_lifecycle_response(std::future::pending(), request.terminal());
        drop(future);
        drop(request);
    });
    assert_eq!(*capture.0.lock().unwrap(), ["cancelled"]);
}

#[tokio::test]
async fn lifecycle_detached_task_classifies_its_error() {
    use futures::FutureExt;
    use tracing::instrument::WithSubscriber;
    use tracing_subscriber::prelude::*;

    for (error_type, expected) in [
        (ErrorType::Cancelled, "cancelled"),
        (ErrorType::ResponseTimeout, "timed_out"),
        (ErrorType::Overload, "rejected"),
        (ErrorType::Internal, "failed"),
    ] {
        let capture = LifecycleOutcomeCapture::default();
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let subscriber = tracing_subscriber::registry().with(capture.clone());
        async {
            let request = LifecycleTrace::new(true).start_request();
            let (release, released) = tokio::sync::oneshot::channel();
            let (done, completed) = tokio::sync::oneshot::channel();
            let response = async move {
                released.await.unwrap();
                let mut response = ErrorMessage::internal_server_error("test error");
                response.1.metric_error_type = Some(error_type);
                Err(response)
            };
            let task = classify_lifecycle_response(response, request.terminal())
                .map(move |_| {
                    let _ = done.send(());
                })
                .with_current_subscriber();
            let join = tokio::spawn(task);
            // Mirror Axum dropping the caller without aborting its request task.
            drop(join);
            drop(request);
            release.send(()).unwrap();
            tokio::time::timeout(std::time::Duration::from_secs(5), completed)
                .await
                .expect("detached task did not finish")
                .unwrap();
        }
        .with_subscriber(subscriber)
        .await;
        assert_eq!(*capture.0.lock().unwrap(), [expected]);
    }
}

#[tokio::test]
async fn lifecycle_handler_disconnect_precedes_detached_timeout() {
    use tracing::instrument::WithSubscriber;
    use tracing_subscriber::prelude::*;

    let capture = LifecycleOutcomeCapture::default();
    let _interest_guard = crate::test_utils::tracing_interest_guard();
    let subscriber = tracing_subscriber::registry().with(capture.clone());
    async {
        let request = LifecycleTrace::new(true).start_request();
        let handler_guard = TaskLifecycleTerminal(Some(request.terminal()));
        let (release, released) = tokio::sync::oneshot::channel();
        let (started, running) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(
            classify_lifecycle_response(
                async move {
                    started.send(()).unwrap();
                    released.await.unwrap();
                    let mut error = ErrorMessage::internal_server_error("late timeout");
                    error.1.metric_error_type = Some(ErrorType::ResponseTimeout);
                    Err(error)
                },
                request.terminal(),
            )
            .with_current_subscriber(),
        );
        running.await.unwrap();
        // Axum drops the HTTP handler on disconnect without aborting the
        // spawned task. The first observed terminal event must win.
        drop(handler_guard);
        drop(request);
        assert_eq!(*capture.0.lock().unwrap(), ["cancelled"]);
        let timestamps = capture.1.lock().unwrap().clone();
        assert_eq!(timestamps.len(), 1);
        assert!(timestamps[0] > 0);
        assert!(
            !capture.2.load(std::sync::atomic::Ordering::SeqCst),
            "pending detached work retains the root span after terminal recording"
        );
        release.send(()).unwrap();
        assert!(task.await.unwrap().is_err());
        assert!(capture.2.load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!(
            *capture.1.lock().unwrap(),
            timestamps,
            "late timeout must not replace terminal time"
        );
    }
    .with_subscriber(subscriber)
    .await;
    assert_eq!(*capture.0.lock().unwrap(), ["cancelled"]);
}

#[tokio::test]
async fn lifecycle_stream_drop_preserves_delivered_error_and_panic() {
    use futures::FutureExt;
    use http_body_util::BodyExt;
    use tracing::instrument::WithSubscriber;
    use tracing_subscriber::prelude::*;

    for (class, emitted, panic, expected) in [
        (ErrorClass::DeadlineExceeded, true, false, "timed_out"),
        (ErrorClass::Internal, true, false, "failed"),
        (ErrorClass::CapacityExhausted, true, false, "rejected"),
        (ErrorClass::DeadlineExceeded, false, false, "cancelled"),
        (ErrorClass::DeadlineExceeded, false, true, "failed"),
        (ErrorClass::DeadlineExceeded, true, true, "timed_out"),
    ] {
        let capture = LifecycleOutcomeCapture::default();
        let _interest_guard = crate::test_utils::tracing_interest_guard();
        let subscriber = tracing_subscriber::registry().with(capture.clone());
        async {
            let request = LifecycleTrace::new(true).start_request();
            let signal = StreamErrorSignal::default();
            signal.set_semantic(
                metric_error_type_for_class(class),
                &DynamoError::builder().class(class).build(),
            );
            let guard = StreamingLifecycleTerminal {
                terminal: request.terminal(),
                error_signal: signal.clone(),
            };
            let stream = async_stream::stream! {
                let _guard = guard;
                if emitted {
                    signal.mark_terminal_event_emitted();
                }
                if panic {
                    panic!("streaming regression probe");
                }
                yield Ok::<_, std::convert::Infallible>(Event::default().data("probe"));
                std::future::pending::<()>().await;
            };
            let mut response = Sse::new(stream).into_response();
            let frame = std::panic::AssertUnwindSafe(response.body_mut().frame())
                .catch_unwind()
                .await;
            if panic {
                assert!(frame.is_err());
            } else {
                assert!(frame.unwrap().unwrap().is_ok());
            }
            drop(response);
            drop(request);
        }
        .with_subscriber(subscriber)
        .await;
        assert_eq!(*capture.0.lock().unwrap(), [expected]);
    }
}

#[tokio::test]
async fn lifecycle_task_hands_cancellation_to_unpolled_response_body() {
    use tracing::instrument::WithSubscriber;
    use tracing_subscriber::prelude::*;

    let capture = LifecycleOutcomeCapture::default();
    let _interest_guard = crate::test_utils::tracing_interest_guard();
    let subscriber = tracing_subscriber::registry().with(capture.clone());
    async {
        let request = LifecycleTrace::new(true).start_request();
        let stream_guard = StreamingLifecycleTerminal {
            terminal: request.terminal(),
            error_signal: StreamErrorSignal::default(),
        };
        let body = async_stream::stream! {
            let _guard = stream_guard;
            std::future::pending::<()>().await;
            yield Ok::<_, std::io::Error>(Bytes::new());
        };
        let response = classify_lifecycle_response(
            async { Ok(Response::new(Body::from_stream(body))) },
            request.terminal(),
        )
        .await
        .unwrap();
        assert!(capture.0.lock().unwrap().is_empty());
        drop(response);
        drop(request);
    }
    .with_subscriber(subscriber)
    .await;
    assert_eq!(*capture.0.lock().unwrap(), ["cancelled"]);
}

#[test]
fn caller_deadline_maps_to_http_429_without_overload_accounting() {
    use dynamo_runtime::error::{DynamoError, ErrorType as DynamoErrorType};

    let error: anyhow::Error = DynamoError::builder()
        .error_type(DynamoErrorType::DeadlineExceeded)
        .reason(dynamo_runtime::error::ErrorReason::new("router.queue_deadline_exceeded").unwrap())
        .message("internal deadline detail")
        .build()
        .into();
    assert!(!dynamo_error::request_was_rejected(error.as_ref()));

    let response = ErrorMessage::from_anyhow(error, BACKUP_ERROR_MESSAGE);
    assert_eq!(response.0, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.1.message, "request deadline exceeded");
    assert_eq!(response.1.metric_error_type, Some(ErrorType::Cancelled));
}

#[test]
fn queue_rejection_maps_to_structured_http_529() {
    use dynamo_admission::host::{QueueLimitKind, QueueRejection};

    let rejection = QueueRejection {
        policy_class: "latency".to_string(),
        limit_kind: QueueLimitKind::CachedTokens,
        current: 2048,
        limit: 1024,
    };
    let response = ErrorMessage::from_anyhow(anyhow::Error::new(rejection), BACKUP_ERROR_MESSAGE);

    assert_eq!(response.0.as_u16(), 529);
    assert_eq!(response.1.code, 529);
    assert_eq!(response.1.error_type, "Overloaded");
    assert_eq!(
        response.1.details.as_deref(),
        Some(&serde_json::json!({
            "policy_class": "latency",
            "limit_kind": "cached_tokens",
            "current": 2048,
            "limit": 1024,
        }))
    );
}

#[test]
fn runtime_error_projection_preserves_cancellation_and_queue_context() {
    use dynamo_admission::host::{QueueLimitKind, QueueRejection};
    let disconnected = DynamoError::builder()
        .class(ErrorClass::Disconnected)
        .diagnostic("opaque:///private?token=secret")
        .build();
    let cancelled = DynamoError::builder()
        .class(ErrorClass::Cancelled)
        .cause(disconnected)
        .build();
    let response = engine_error_response(cancelled.into(), true, "failed");
    assert_eq!(response.0.as_u16(), 499);
    assert_eq!(
        extract_error_type_from_response(&response),
        ErrorType::Cancelled
    );
    let rejection = QueueRejection {
        policy_class: "latency".into(),
        limit_kind: QueueLimitKind::CachedTokens,
        current: 2048,
        limit: 1024,
    };
    let error = anyhow::Error::new(rejection).context("opaque:///private?token=secret");
    let response = engine_error_response(error, true, "failed");
    assert_eq!(response.0, overload_status_code());
    assert_eq!(
        response.1.details.as_deref(),
        Some(&serde_json::json!({
            "policy_class":"latency", "limit_kind":"cached_tokens", "current":2048, "limit":1024,
        }))
    );
    assert!(
        !serde_json::to_string(&response.1.0)
            .unwrap()
            .contains("secret")
    );
    let deadline = DynamoError::builder()
        .class(ErrorClass::DeadlineExceeded)
        .reason(dynamo_runtime::error::ErrorReason::new("router.queue_deadline_exceeded").unwrap())
        .diagnostic("opaque:///private?token=secret")
        .build();
    let response = engine_error_response(deadline.into(), true, "failed");
    assert_eq!(response.0, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        extract_error_type_from_response(&response),
        ErrorType::Cancelled
    );
}

#[test]
fn runtime_legacy_projection_matches_normal_http_classification() {
    let mut statuses = vec![
        400, 404, 409, 413, 415, 422, 429, 499, 500, 501, 502, 503, 504, 529,
    ];
    statuses.push(overload_status_code().as_u16());
    for code in statuses {
        let normal: Annotated<serde_json::Value> = Annotated {
            data: None,
            id: None,
            event: Some("error".into()),
            error: None,
            comment: Some(vec![
                serde_json::json!({"code":code,"message":"opaque:///private?token=secret"})
                    .to_string(),
            ]),
        };
        let before =
            backend_error_response(extract_backend_error_if_present(&normal).unwrap(), false);
        let mut projected =
            normal.transfer::<dynamo_frontend_protocols::worker::llm_backend::BackendOutput>(None);
        dynamo_frontend_protocols::worker::lora_errors::project_backend_output(&mut projected);
        let after =
            backend_error_response(extract_backend_error_if_present(&projected).unwrap(), false);
        assert_eq!(after.0, before.0, "status {code}");
        assert_eq!(after.1.error_type, before.1.error_type, "type {code}");
        assert_eq!(
            extract_error_type_from_response(&after),
            extract_error_type_from_response(&before),
            "metric {code}"
        );
        assert!(
            !serde_json::to_string(&after.1.0)
                .unwrap()
                .contains("secret")
        );
    }
}

#[test]
fn tcp_message_size_error_returns_413_with_public_message() {
    use dynamo_runtime::pipeline::network::egress::tcp_client::{
        MAX_MESSAGE_SIZE_USER_MESSAGE, max_message_size_error,
    };

    let err = max_message_size_error(std::io::Error::other("7315 bytes (max: 4096 bytes)"));
    let response = ErrorMessage::from_anyhow(err.into(), BACKUP_ERROR_MESSAGE);

    assert_eq!(response.0, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(response.1.code, StatusCode::PAYLOAD_TOO_LARGE.as_u16());
    assert_eq!(response.1.message, MAX_MESSAGE_SIZE_USER_MESSAGE);
    assert!(!response.1.message.contains("7315"));
}

#[test]
fn test_nested_invalid_argument_response_from_anyhow() {
    use dynamo_runtime::error::{DynamoError, ErrorType};

    #[derive(Debug)]
    struct WrappedError {
        source: DynamoError,
    }

    impl std::fmt::Display for WrappedError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "outer routing failure")
        }
    }

    impl std::error::Error for WrappedError {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            Some(&self.source)
        }
    }

    let source = DynamoError::builder()
        .error_type(ErrorType::InvalidArgument)
        .message(
            "Request payload is too large for this deployment. Reduce the input size or metadata size and retry.",
        )
        .build();
    let err: anyhow::Error = WrappedError { source }.into();

    let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);

    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(response.1.code, StatusCode::BAD_REQUEST.as_u16());
    assert_eq!(response.1.message, "Invalid request");
    assert!(!response.1.message.contains("NATS"));
    assert!(!response.1.message.contains("payload_bytes"));
}

#[test]
fn frontend_invalid_argument_exposes_client_safe_details() {
    const DIAGNOSTIC: &str = "request.messages must not be empty";
    let response =
        ErrorMessage::from_anyhow(invalid_argument(DIAGNOSTIC).into(), BACKUP_ERROR_MESSAGE);

    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(response.1.message, DIAGNOSTIC);
    assert!(response.1.details.is_none());
    let body = serde_json::to_string(&response.1.0).expect("error response serializes");
    assert!(body.contains(DIAGNOSTIC));
}

#[test]
fn frontend_public_message_hides_private_diagnostic() {
    let error = dynamo_runtime::error::DynamoError::builder()
        .error_type(ErrorClass::InvalidRequest)
        .diagnostic("PRIVATE_DIAGNOSTIC_SENTINEL=/srv/frontend.rs:42")
        .public_message("request.messages must not be empty")
        .build();
    let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);

    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(response.1.message, "request.messages must not be empty");
    let body = serde_json::to_string(&response.1.0).expect("error response serializes");
    assert!(!body.contains("PRIVATE_DIAGNOSTIC_SENTINEL"));
    assert!(!body.contains("/srv/frontend.rs"));
}

#[test]
fn frontend_context_length_rejection_renders_limit_and_actual() {
    let error = dynamo_runtime::error::DynamoError::builder()
        .error_type(dynamo_runtime::error::ErrorType::InvalidArgument)
        .diagnostic("PRIVATE_DIAGNOSTIC_SENTINEL=/srv/preprocessor.rs:42")
        .public_details(dynamo_runtime::error::PublicDetails::ContextLength {
            limit: 8192,
            actual: Some(9000),
            prompt_tokens: Some(4000),
        })
        .build();
    let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);

    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(
        response.1.message,
        "This model's maximum context length is 8192 tokens. However, your request would \
         use 4000 prompt tokens plus 5000 requested output tokens (9000 tokens total). \
         Please reduce the length of the messages or the requested output."
    );
    assert!(
        response
            .1
            .message
            .contains("maximum context length is 8192 tokens"),
        "message must carry LiteLLM's context-overflow substring, got: {}",
        response.1.message
    );
    assert!(
        response.1.message.contains("9000 tokens"),
        "message must carry the actual token count, got: {}",
        response.1.message
    );
    assert!(
        response.1.message.contains("requested output"),
        "a combined input and output budget must not blame the messages alone, got: {}",
        response.1.message
    );
    assert!(!response.1.message.contains("PRIVATE_DIAGNOSTIC_SENTINEL"));
    assert_eq!(
        response.1.context_length_details(),
        Some(ContextLengthDetails {
            limit: 8192,
            actual: Some(9000),
            prompt_tokens: Some(4000),
        })
    );
    let details: dynamo_runtime::error::PublicDetails =
        serde_json::from_value(*response.1.details.clone().expect("details are preserved"))
            .expect("context details deserialize");
    assert_eq!(
        details,
        dynamo_runtime::error::PublicDetails::ContextLength {
            limit: 8192,
            actual: Some(9000),
            prompt_tokens: Some(4000),
        }
    );
}

/// The native Generate endpoints render through the same helper, so a
/// context overflow there must not fall back to "Invalid request".
#[test]
fn frontend_context_length_rejection_reaches_generate_format_policy() {
    let error = dynamo_runtime::error::DynamoError::builder()
        .error_type(dynamo_runtime::error::ErrorType::InvalidArgument)
        .public_details(dynamo_runtime::error::PublicDetails::ContextLength {
            limit: 8192,
            actual: Some(9000),
            prompt_tokens: Some(4000),
        })
        .build();

    let message = dynamo_generate_format::WorkerError::canonical_invalid_request_message(&error)
        .expect("context overflow is an invalid-request error");

    assert!(
        message.contains("maximum context length is 8192 tokens"),
        "native Generate endpoints must classify overflows, got: {message}"
    );
    assert!(message.contains("9000 tokens"), "got: {message}");
}

#[test]
fn frontend_context_length_prompt_at_limit_reports_no_room_for_output() {
    let error = dynamo_runtime::error::DynamoError::builder()
        .error_type(dynamo_runtime::error::ErrorType::InvalidArgument)
        .public_details(dynamo_runtime::error::PublicDetails::ContextLength {
            limit: 64,
            actual: Some(64),
            prompt_tokens: Some(64),
        })
        .build();
    let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);

    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(
        response.1.message,
        "This model's maximum context length is 64 tokens. However, your messages resulted \
         in 64 tokens, which leaves no room for output. Please reduce the length of the \
         messages."
    );
}

/// For a combined budget, `actual` includes the requested output, so the
/// count attributed to the messages must be the prompt count.
#[test]
fn frontend_context_length_prompt_overflow_reports_prompt_tokens() {
    let error = dynamo_runtime::error::DynamoError::builder()
        .error_type(dynamo_runtime::error::ErrorType::InvalidArgument)
        .public_details(dynamo_runtime::error::PublicDetails::ContextLength {
            limit: 8192,
            actual: Some(8200),
            prompt_tokens: Some(8193),
        })
        .build();
    let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);

    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert!(
        response
            .1
            .message
            .contains("your messages resulted in 8193 tokens"),
        "a prompt-only overflow must report prompt tokens, got: {}",
        response.1.message
    );
    assert!(!response.1.message.contains("8200 tokens"));
}

#[test]
fn frontend_context_length_without_actual_falls_back_to_class_message() {
    let error = dynamo_runtime::error::DynamoError::builder()
        .error_type(dynamo_runtime::error::ErrorType::InvalidArgument)
        .public_details(dynamo_runtime::error::PublicDetails::ContextLength {
            limit: 8192,
            actual: None,
            prompt_tokens: None,
        })
        .build();
    let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);

    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(response.1.message, "Invalid request");
    assert!(!response.1.message.contains("None tokens"));
}

#[test]
fn unsupported_video_public_message_reaches_the_http_body() {
    let error = dynamo_runtime::error::DynamoError::builder()
        .class(dynamo_runtime::error::ErrorClass::UnsupportedMedia)
        .diagnostic(r#"{"message":"Unsupported video media","code":415}"#)
        .public_message("Unsupported video media")
        .build();
    let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);

    assert_eq!(response.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(response.1.code, 415);
    assert_eq!(response.1.message, "Unsupported video media");
}

#[test]
fn unsupported_media_without_public_message_uses_catalog_text() {
    let error = dynamo_runtime::error::DynamoError::builder()
        .class(dynamo_runtime::error::ErrorClass::UnsupportedMedia)
        .diagnostic("private fetch https://example.com/?sig=secret")
        .build();
    let response = ErrorMessage::from_anyhow(error.into(), BACKUP_ERROR_MESSAGE);

    assert_eq!(response.0, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(response.1.message, "Unsupported media type");
    assert!(!response.1.message.contains("secret"));
}

#[test]
fn backend_http_status_derives_the_recorded_semantic_class() {
    assert_eq!(
        backend_http_error_class(StatusCode::BAD_REQUEST, None),
        ErrorClass::InvalidRequest
    );
    assert_eq!(
        backend_http_error_class(StatusCode::TOO_MANY_REQUESTS, None),
        ErrorClass::RateLimited
    );
    assert_eq!(
        backend_http_error_class(overload_status_code(), None),
        ErrorClass::CapacityExhausted
    );
    assert_eq!(
        backend_http_error_class(StatusCode::SERVICE_UNAVAILABLE, None),
        ErrorClass::Unavailable
    );
}

#[test]
fn test_backend_invalid_argument_surfaces_as_400() {
    // `Backend(InvalidArgument)` is what `py_err_to_dynamo` produces
    // for Python `ValueError` / `TypeError` raised inside an engine's
    // `generate()` — must map to 400, not 500.
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

    let err: anyhow::Error = DynamoError::builder()
        .error_type(ErrorType::Backend(BackendError::InvalidArgument))
        .message("Dynamo's SGLang backend does not currently support logprobs >= 1")
        .build()
        .into();

    let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);

    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(response.1.code, StatusCode::BAD_REQUEST.as_u16());
    assert_eq!(response.1.message, "Invalid request");
}
#[test]
#[serial_test::serial(failure_metrics)]
fn canonical_errors_use_shared_status_and_hide_diagnostics() {
    use dynamo_runtime::error::{DynamoError, ErrorClass};

    let cases = [
        (
            ErrorClass::InvalidRequest,
            StatusCode::BAD_REQUEST,
            "Invalid request",
            ErrorType::Validation,
        ),
        (
            ErrorClass::PermissionDenied,
            StatusCode::FORBIDDEN,
            "Permission denied",
            ErrorType::Validation,
        ),
        (
            ErrorClass::RateLimited,
            StatusCode::TOO_MANY_REQUESTS,
            "Rate limit exceeded",
            ErrorType::Overload,
        ),
        (
            ErrorClass::CapacityExhausted,
            overload_status_code(),
            "Service temporarily overloaded",
            ErrorType::Overload,
        ),
        (
            ErrorClass::BackendProtocol,
            StatusCode::BAD_GATEWAY,
            "Bad gateway",
            ErrorType::Internal,
        ),
        (
            ErrorClass::DeadlineExceeded,
            StatusCode::GATEWAY_TIMEOUT,
            "Request deadline exceeded",
            ErrorType::Internal,
        ),
        (
            ErrorClass::Internal,
            StatusCode::INTERNAL_SERVER_ERROR,
            "Internal server error",
            ErrorType::Internal,
        ),
    ];

    for (class, expected_status, expected_message, expected_metric) in cases {
        let err: anyhow::Error = DynamoError::builder()
            .class(class)
            .diagnostic("PRIVATE_DIAGNOSTIC_SENTINEL")
            .build()
            .into();

        let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);

        assert_eq!(response.0, expected_status, "{class}");
        assert_eq!(response.1.code, expected_status.as_u16(), "{class}");
        assert_eq!(response.1.message, expected_message, "{class}");
        assert_eq!(
            response.1.error_type,
            if class == ErrorClass::CapacityExhausted {
                "Overloaded"
            } else {
                expected_status.canonical_reason().unwrap()
            },
            "{class}"
        );
        assert_eq!(
            response.1.metric_error_type,
            Some(expected_metric),
            "{class}"
        );
        let body = serde_json::to_string(&response.1.0).unwrap();
        assert!(!body.contains("PRIVATE_DIAGNOSTIC_SENTINEL"));
    }
}

/// Legacy Python workers may place a JSON-looking HTTP envelope in diagnostic text.
/// The semantic class remains authoritative: the renderer does not parse that text
/// for either the client message or status.
#[test]
fn test_pre_stream_refusal_does_not_parse_python_error_envelope() {
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};
    use dynamo_runtime::pipeline::network::StreamPrologueError;
    use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;

    let refuse = |message: &str| {
        let prologue = StreamPrologueError::new(
            format!("Generate Error: {message}"),
            DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                .message(message)
                .build(),
        );
        ErrorMessage::from_anyhow(
            pre_stream_failure_error(prologue).into(),
            BACKUP_ERROR_MESSAGE,
        )
    };

    let response = refuse(
        &serde_json::json!({"message": "multimodal input is not supported", "code": 400})
            .to_string(),
    );
    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(response.1.message, "Invalid request");

    // A client-error code in diagnostic text is ignored.
    let response =
        refuse(&serde_json::json!({"message": "unsupported media type", "code": 415}).to_string());
    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(response.1.message, "Invalid request");

    // A server-error code in diagnostic text is ignored too.
    let response = refuse(&serde_json::json!({"message": "boom", "code": 500}).to_string());
    assert_eq!(response.0, StatusCode::BAD_REQUEST);
}

/// A cancellation-looking code in diagnostic text cannot override an InvalidRequest
/// class or expose the diagnostic payload.
#[test]
fn test_pre_stream_refusal_ignores_envelope_cancellation_status() {
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType as DynErrorType};
    use dynamo_runtime::pipeline::network::StreamPrologueError;
    use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;

    let envelope = serde_json::json!({
        "message": "Context id abc-123 stopped at /opt/dynamo/worker.py:42",
        "code": 499,
    })
    .to_string();
    let prologue = StreamPrologueError::new(
        format!("Generate Error: {envelope}"),
        DynamoError::builder()
            .error_type(DynErrorType::Backend(BackendError::InvalidArgument))
            .message(envelope)
            .build(),
    );

    let response = ErrorMessage::from_anyhow(
        pre_stream_failure_error(prologue).into(),
        BACKUP_ERROR_MESSAGE,
    );

    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(response.1.message, "Invalid request");
    assert!(
        !response.1.message.contains("abc-123") && !response.1.message.contains("/opt/dynamo"),
        "the worker's own cancellation text must not reach the client, got: {}",
        response.1.message
    );
    assert_eq!(
        extract_error_type_from_response(&response),
        ErrorType::Validation
    );
}

/// Failure metrics follow the semantic class, not a status-like value embedded in
/// diagnostic text.
#[test]
fn test_pre_stream_refusal_classifies_metrics_from_the_semantic_class() {
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType as DynErrorType};
    use dynamo_runtime::pipeline::network::StreamPrologueError;
    use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;

    let refuse = |message: String| {
        let prologue = StreamPrologueError::new(
            format!("Generate Error: {message}"),
            DynamoError::builder()
                .error_type(DynErrorType::Backend(BackendError::InvalidArgument))
                .message(message)
                .build(),
        );
        ErrorMessage::from_anyhow(
            pre_stream_failure_error(prologue).into(),
            BACKUP_ERROR_MESSAGE,
        )
    };

    let rate_limited =
        refuse(serde_json::json!({"message": "too many requests", "code": 429}).to_string());
    assert_eq!(rate_limited.0, StatusCode::BAD_REQUEST);
    assert_eq!(
        extract_error_type_from_response(&rate_limited),
        ErrorType::Validation
    );

    let refused = refuse("multimodal input is not supported by this backend".to_string());
    assert_eq!(refused.0, StatusCode::BAD_REQUEST);
    assert_eq!(
        extract_error_type_from_response(&refused),
        ErrorType::Validation
    );
}

/// A transport wrapper and its typed backend cause both use semantic classes.
/// EngineShutdown and the untyped CannotConnect wrapper normalize to Unavailable.
#[test]
fn test_pre_stream_connect_failure_uses_semantic_class() {
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};
    use dynamo_runtime::pipeline::network::StreamPrologueError;
    use dynamo_runtime::pipeline::network::egress::addressed_router::pre_stream_failure_error;

    // The worker died rather than refused: typed, but not a request problem.
    let engine_shutdown = StreamPrologueError::new(
        "Generate Error: engine shut down",
        DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::EngineShutdown))
            .message("engine shut down")
            .build(),
    );
    let response = ErrorMessage::from_anyhow(
        pre_stream_failure_error(engine_shutdown).into(),
        BACKUP_ERROR_MESSAGE,
    );
    assert_eq!(response.0, StatusCode::SERVICE_UNAVAILABLE);

    // An older worker has no typed cause, so the CannotConnect wrapper is authoritative.
    let untyped = StreamPrologueError::from_message("Generate Error: could not reach worker");
    let response = ErrorMessage::from_anyhow(
        pre_stream_failure_error(untyped).into(),
        BACKUP_ERROR_MESSAGE,
    );
    assert_eq!(response.0, StatusCode::SERVICE_UNAVAILABLE);
}

#[test]
fn test_video_fold_preserves_backend_invalid_argument() {
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};

    let error = DynamoError::builder()
        .error_type(ErrorType::Backend(BackendError::InvalidArgument))
        .message("unsupported video control")
        .build();
    let response = non_streaming_aggregation_error_response(error, "Failed to fold videos stream");

    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(response.1.code, StatusCode::BAD_REQUEST.as_u16());
    assert_eq!(response.1.message, "Invalid request");
}

#[test]
fn test_cancelled_error_response_from_anyhow() {
    use dynamo_runtime::error::{DynamoError, ErrorType};

    let err: anyhow::Error = DynamoError::builder()
        .error_type(ErrorType::Cancelled)
        .message("Context id abc-123 is stopped or killed")
        .build()
        .into();
    let response = ErrorMessage::from_anyhow(err, BACKUP_ERROR_MESSAGE);
    assert_eq!(
        response.0.as_u16(),
        499,
        "Cancelled errors should return HTTP 499"
    );
    assert_eq!(response.1.code, 499);
    assert_eq!(response.1.error_type, "Client Closed Request");
    // The client gets a static message; the backend detail (context id,
    // cancellation internals) must not leak into the 499 body.
    assert_eq!(response.1.message, "Request cancelled");
    assert!(!response.1.message.contains("abc-123"));
    assert!(!response.1.message.contains("stopped or killed"));
}

#[test]
fn test_cancelled_error_metrics_classification() {
    // HTTP 499 should be classified as Cancelled for metrics
    let error_type = classify_error_for_metrics(StatusCode::from_u16(499).unwrap());
    assert_eq!(
        error_type,
        ErrorType::Cancelled,
        "HTTP 499 should map to ErrorType::Cancelled in metrics"
    );
}

#[tokio::test]
async fn test_validate_unsupported_fields_rejects_rl_nvext_fields() {
    for field in ["completion_token_ids", "prompt_logprobs"] {
        for stream in [false, true] {
            let mut request = make_base_request();
            request.inner.stream = Some(stream);
            request.nvext = Some(
                NvExt::builder()
                    .extra_fields(vec![field.to_string()])
                    .build()
                    .unwrap(),
            );

            let response = validate_response_unsupported_fields(&request)
                .expect("RL nvext response field should be rejected")
                .into_response();
            assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);

            let body = axum::body::to_bytes(response.into_body(), get_body_limit())
                .await
                .unwrap();
            let error: ErrorMessage = serde_json::from_slice(&body).unwrap();
            assert_eq!(
                error.message,
                format!(
                    "{VALIDATION_PREFIX}`nvext.extra_fields=[\"{field}\"]` is not supported by the Responses API."
                )
            );
        }
    }
}

#[test]
fn test_validate_unsupported_fields_rejects_only_unsupported_nvext_fields() {
    let mut request = make_base_request();
    request.nvext = Some(
        NvExt::builder()
            .extra_fields(vec![
                "timing".to_string(),
                "completion_token_ids".to_string(),
            ])
            .build()
            .unwrap(),
    );

    assert!(validate_response_unsupported_fields(&request).is_some());
    request.nvext.as_mut().unwrap().extra_fields = Some(vec!["timing".into(), "worker_id".into()]);
    assert!(validate_response_unsupported_fields(&request).is_none());
}

#[test]
fn test_validate_responses_fields_rejects_zero_max_output_tokens() {
    let mut request = make_base_request();
    request.inner.max_output_tokens = Some(0);

    let (code, body) =
        validate_responses_fields(&request).expect_err("max_output_tokens: 0 must be rejected");
    assert_eq!(code, StatusCode::BAD_REQUEST);
    assert_eq!(
        body.message,
        format!("{VALIDATION_PREFIX}Max tokens must be greater than 0, got 0")
    );
}

#[test]
fn test_validate_responses_fields_rejects_zero_top_p() {
    let mut request = make_base_request();
    request.inner.top_p = Some(0.0);

    let (code, body) = validate_responses_fields(&request).expect_err("top_p: 0 must be rejected");
    assert_eq!(code, StatusCode::BAD_REQUEST);
    assert_eq!(
        body.message,
        format!("{VALIDATION_PREFIX}Top_p must be between 0 and 1, got 0")
    );
}

#[test]
fn test_validate_responses_fields_rejects_non_object_json_schema() {
    use dynamo_protocols::types::ResponseFormatJsonSchema;
    use dynamo_protocols::types::responses::{ResponseTextParam, TextResponseFormatConfiguration};

    let mut request = make_base_request();
    request.inner.text = Some(ResponseTextParam {
        format: TextResponseFormatConfiguration::JsonSchema(ResponseFormatJsonSchema {
            name: "city".into(),
            description: None,
            schema: serde_json::json!(42), // Invalid: not an object
            strict: None,
        }),
        verbosity: None,
    });

    let (code, body) =
        validate_responses_fields(&request).expect_err("non-object json_schema must be rejected");
    assert_eq!(code, StatusCode::BAD_REQUEST);
    assert!(body.message.contains("must be a JSON object"));
}

#[test]
fn test_validate_responses_fields_allows_configured_client_tool_search() {
    let mut request = make_base_request();
    request.inner.tool_choice =
        Some(serde_json::from_value(serde_json::json!({"type": "tool_search"})).unwrap());
    request.inner.tools = Some(
        serde_json::from_value(serde_json::json!([
            {"type":"tool_search","execution":"client"}
        ]))
        .unwrap(),
    );
    // Validate the native choice before any lossy SDK projection.
    validate_responses_fields(&request).unwrap();
    NvCreateChatCompletionRequest::try_from(request.clone()).unwrap();
    request.inner.tools = None;
    let response = responses_conversion_error_response(
        NvCreateChatCompletionRequest::try_from(request).unwrap_err(),
    );
    assert_eq!(response.0, StatusCode::BAD_REQUEST);
}

#[test]
fn test_validate_responses_fields_accepts_object_json_schema() {
    use dynamo_protocols::types::ResponseFormatJsonSchema;
    use dynamo_protocols::types::responses::{ResponseTextParam, TextResponseFormatConfiguration};

    let mut request = make_base_request();
    request.inner.text = Some(ResponseTextParam {
        format: TextResponseFormatConfiguration::JsonSchema(ResponseFormatJsonSchema {
            name: "city".into(),
            description: None,
            schema: serde_json::json!({"type": "object"}),
            strict: None,
        }),
        verbosity: None,
    });

    assert!(validate_responses_fields(&request).is_ok());
}

#[test]
fn test_validate_unsupported_fields_detects_flags() {
    #[allow(clippy::type_complexity)]
    let unsupported_cases: Vec<(&str, Box<dyn FnOnce(&mut CreateResponse)>)> = vec![
        ("background", Box::new(|r| r.background = Some(true))),
        (
            "previous_response_id",
            Box::new(|r| r.previous_response_id = Some("prev-id".into())),
        ),
        (
            "prompt",
            Box::new(|r| {
                r.prompt = Some(PromptConfig {
                    id: "template-id".into(),
                    version: None,
                    variables: None,
                })
            }),
        ),
        ("max_tool_calls", Box::new(|r| r.max_tool_calls = Some(5))),
    ];

    for (field, set_field) in unsupported_cases {
        let mut req = make_base_request();
        (set_field)(&mut req.inner);
        let result = validate_response_unsupported_fields(&req);
        assert!(result.is_some(), "Expected rejection for `{field}`");
    }
}

/// Supported top-level fields (`prompt_cache_key`, `prompt_cache_retention`,
/// `safety_identifier`, `parallel_tool_calls`, and `store`) are accepted at
/// the validation layer; the three metadata fields are echoed back on the
/// response. Codex sends `prompt_cache_key` on every request — rejecting it
/// broke `codex exec` end-to-end.
#[test]
fn test_validate_unsupported_fields_accepts_passthrough_metadata() {
    #[allow(clippy::type_complexity)]
    let passthrough_cases: Vec<(&str, Box<dyn FnOnce(&mut CreateResponse)>)> = vec![
        (
            "prompt_cache_key",
            Box::new(|r| r.prompt_cache_key = Some("ck-1".into())),
        ),
        (
            "prompt_cache_retention",
            Box::new(|r| {
                r.prompt_cache_retention =
                    Some(dynamo_protocols::types::responses::PromptCacheRetention::InMemory)
            }),
        ),
        (
            "safety_identifier",
            Box::new(|r| r.safety_identifier = Some("user-hash".into())),
        ),
        (
            "parallel_tool_calls",
            Box::new(|r| r.parallel_tool_calls = Some(true)),
        ),
        ("store", Box::new(|r| r.store = Some(true))),
    ];

    for (field, set_field) in passthrough_cases {
        let mut req = make_base_request();
        (set_field)(&mut req.inner);
        let result = validate_response_unsupported_fields(&req);
        assert!(
            result.is_none(),
            "Expected `{field}` to be accepted by validate_response_unsupported_fields"
        );
    }
}

#[test]
fn test_validate_chat_completion_required_fields_empty_messages() {
    let request = NvCreateChatCompletionRequest {
        preserve_thinking: None,
        responses_tools: None,
        chat_template_tools: None,
        inner: CreateChatCompletionRequest {
            model: "test-model".to_string(),
            messages: vec![],
            ..Default::default()
        },
        common: Default::default(),
        nvext: None,
        chat_template_args: None,
        thinking: None,
        media_io_kwargs: None,
        return_tokens_as_token_ids: None,
        thinking_token_budget: None,
        unsupported_fields: Default::default(),
    };
    let result = validate_chat_completion_required_fields(&request);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            error_response.1.message,
            format!(
                "{VALIDATION_PREFIX}The 'messages' field cannot be empty. At least one message is required."
            )
        );
    }
}

#[test]
fn test_validate_chat_completion_required_fields_with_messages() {
    let request = NvCreateChatCompletionRequest {
        preserve_thinking: None,
        responses_tools: None,
        chat_template_tools: None,
        inner: CreateChatCompletionRequest {
            model: "test-model".to_string(),
            messages: vec![ChatCompletionRequestMessage::User(
                ChatCompletionRequestUserMessage {
                    content: ChatCompletionRequestUserMessageContent::Text("Hello".to_string()),
                    name: None,
                },
            )],
            ..Default::default()
        },
        common: Default::default(),
        nvext: None,
        chat_template_args: None,
        thinking: None,
        media_io_kwargs: None,
        return_tokens_as_token_ids: None,
        thinking_token_budget: None,
        unsupported_fields: Default::default(),
    };
    let result = validate_chat_completion_required_fields(&request);
    assert!(result.is_ok());
}

#[test]
fn test_normalize_chat_reasoning_template_args_error_response() {
    let mut request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "thinking": {"type": "auto"}
    }))
    .unwrap();

    let result = normalize_chat_reasoning_template_args(&mut request);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            error_response.1.message,
            format!(
                "{VALIDATION_PREFIX}`thinking.type` must be `enabled`, `disabled`, or `adaptive`"
            )
        );
    }
}

#[test]
// Test for all Bad Requests Example for Chat Completion
// 1. Echo:  Should be a boolean : Not Done
// 2. Frequency Penalty: Should be a float between -2.0 and 2.0 : Done
// 3. logprobs: Done
// 4. Model Format: Should be a string : Not Done
// 5. Prompt or Messages Validation
// 6. Max Tokens: Should be a positive integer
// 7. Presence Penalty: Should be a float between -2.0 and 2.0 : Done
// 8. Stop : Should be a string or an array of strings : Not Done
// 9. Invalid or Out of range temperature: Done
// 10.Invalid or out of range top_p: Done
// 11. Repetition Penalty: Should be a float between 0.0 and 2.0 : Done
// 12. Logprobs: Should be a positive integer between 0 and 20 : Done
// invalid or non existing user : Only empty string is not allowed validation is there. How can we check non-extisting user ?
// Unknown fields : Done (rejected via extra_fields catch-all)
// guided_whitespace_pattern null or invalid : Not Done
// "response_format": { "type": "invalid_format" } : Not Done
fn test_bad_base_request_for_completion() {
    // Frequency Penalty: Should be a float between -2.0 and 2.0
    let request = NvCreateCompletionRequest {
        no_stop_trim: None,
        inner: CreateCompletionRequest {
            model: "test-model".to_string(),
            prompt: "Hello".into(),
            frequency_penalty: Some(-3.0),
            ..Default::default()
        },
        common: Default::default(),
        nvext: None,
        metadata: None,
        return_tokens_as_token_ids: None,
        unsupported_fields: Default::default(),
    };

    let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            error_response.1.message,
            format!("{VALIDATION_PREFIX}Frequency penalty must be between -2 and 2, got -3")
        );
    }

    // Presence Penalty: Should be a float between -2.0 and 2.0
    let request = NvCreateCompletionRequest {
        no_stop_trim: None,
        inner: CreateCompletionRequest {
            model: "test-model".to_string(),
            prompt: "Hello".into(),
            presence_penalty: Some(-3.0),
            ..Default::default()
        },
        common: Default::default(),
        nvext: None,
        metadata: None,
        return_tokens_as_token_ids: None,
        unsupported_fields: Default::default(),
    };
    let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            error_response.1.message,
            format!("{VALIDATION_PREFIX}Presence penalty must be between -2 and 2, got -3")
        );
    }

    // Temperature: Should be a float between 0.0 and 2.0
    let request = NvCreateCompletionRequest {
        no_stop_trim: None,
        inner: CreateCompletionRequest {
            model: "test-model".to_string(),
            prompt: "Hello".into(),
            temperature: Some(-3.0),
            ..Default::default()
        },
        common: Default::default(),
        nvext: None,
        metadata: None,
        return_tokens_as_token_ids: None,
        unsupported_fields: Default::default(),
    };
    let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            error_response.1.message,
            format!("{VALIDATION_PREFIX}Temperature must be between 0 and 2, got -3")
        );
    }

    // Top P: Should be a float between 0.0 and 1.0
    let request = NvCreateCompletionRequest {
        no_stop_trim: None,
        inner: CreateCompletionRequest {
            model: "test-model".to_string(),
            prompt: "Hello".into(),
            top_p: Some(-3.0),
            ..Default::default()
        },
        common: Default::default(),
        nvext: None,
        metadata: None,
        return_tokens_as_token_ids: None,
        unsupported_fields: Default::default(),
    };
    let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            error_response.1.message,
            format!("{VALIDATION_PREFIX}Top_p must be between 0 and 1, got -3")
        );
    }

    // Repetition Penalty: Should be a float between 0.0 and 2.0
    let request = NvCreateCompletionRequest {
        no_stop_trim: None,
        inner: CreateCompletionRequest {
            model: "test-model".to_string(),
            prompt: "Hello".into(),
            ..Default::default()
        },
        common: CommonExt::builder()
            .repetition_penalty(-3.0)
            .build()
            .unwrap(),
        nvext: None,
        metadata: None,
        return_tokens_as_token_ids: None,
        unsupported_fields: Default::default(),
    };
    let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            error_response.1.message,
            format!("{VALIDATION_PREFIX}Repetition penalty must be between 0 and 2, got -3")
        );
    }

    let request = NvCreateCompletionRequest {
        no_stop_trim: None,
        inner: CreateCompletionRequest {
            model: "test-model".to_string(),
            prompt: "Hello".into(),
            logprobs: Some(21),
            ..Default::default()
        },
        common: Default::default(),
        nvext: None,
        metadata: None,
        return_tokens_as_token_ids: None,
        unsupported_fields: Default::default(),
    };
    let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            error_response.1.message,
            format!("{VALIDATION_PREFIX}Logprobs must be between 0 and 20, got 21")
        );
    }
}

#[test]
fn test_metadata_field_nested() {
    use serde_json::json;

    // Test metadata field with nested object
    let request = NvCreateCompletionRequest {
        no_stop_trim: None,
        inner: CreateCompletionRequest {
            model: "test-model".to_string(),
            prompt: "Hello".into(),
            ..Default::default()
        },
        common: Default::default(),
        nvext: None,
        metadata: json!({
            "user": {"id": 1, "name": "user-1"},
            "session": {"id": "session-1", "timestamp": 1640995200}
        })
        .into(),
        return_tokens_as_token_ids: None,
        unsupported_fields: Default::default(),
    };

    let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
    assert!(result.is_ok());

    // Verify metadata is accessible
    assert!(request.metadata.is_some());
    assert_eq!(request.metadata.as_ref().unwrap()["user"]["id"], 1);
}

#[test]
fn test_bad_base_request_for_chatcompletion() {
    // Frequency Penalty: Should be a float between -2.0 and 2.0
    let request = NvCreateChatCompletionRequest {
        preserve_thinking: None,
        responses_tools: None,
        chat_template_tools: None,
        inner: CreateChatCompletionRequest {
            model: "test-model".to_string(),
            messages: vec![ChatCompletionRequestMessage::User(
                ChatCompletionRequestUserMessage {
                    content: ChatCompletionRequestUserMessageContent::Text("Hello".to_string()),
                    name: None,
                },
            )],
            frequency_penalty: Some(-3.0),
            ..Default::default()
        },
        common: Default::default(),
        nvext: None,
        chat_template_args: None,
        thinking: None,
        media_io_kwargs: None,
        return_tokens_as_token_ids: None,
        thinking_token_budget: None,
        unsupported_fields: Default::default(),
    };

    let result = validate_chat_completion_fields_generic(&request, MAX_TOP_LOGPROBS);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            error_response.1.message,
            format!("{VALIDATION_PREFIX}Frequency penalty must be between -2 and 2, got -3")
        );
    }

    // Presence Penalty: Should be a float between -2.0 and 2.0
    let request = NvCreateChatCompletionRequest {
        preserve_thinking: None,
        responses_tools: None,
        chat_template_tools: None,
        inner: CreateChatCompletionRequest {
            model: "test-model".to_string(),
            messages: vec![ChatCompletionRequestMessage::User(
                ChatCompletionRequestUserMessage {
                    content: ChatCompletionRequestUserMessageContent::Text("Hello".to_string()),
                    name: None,
                },
            )],
            presence_penalty: Some(-3.0),
            ..Default::default()
        },
        common: Default::default(),
        nvext: None,
        chat_template_args: None,
        thinking: None,
        media_io_kwargs: None,
        return_tokens_as_token_ids: None,
        thinking_token_budget: None,
        unsupported_fields: Default::default(),
    };
    let result = validate_chat_completion_fields_generic(&request, MAX_TOP_LOGPROBS);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            error_response.1.message,
            format!("{VALIDATION_PREFIX}Presence penalty must be between -2 and 2, got -3")
        );
    }

    // Temperature: Should be a float between 0.0 and 2.0
    let request = NvCreateChatCompletionRequest {
        preserve_thinking: None,
        responses_tools: None,
        chat_template_tools: None,
        inner: CreateChatCompletionRequest {
            model: "test-model".to_string(),
            messages: vec![ChatCompletionRequestMessage::User(
                ChatCompletionRequestUserMessage {
                    content: ChatCompletionRequestUserMessageContent::Text("Hello".to_string()),
                    name: None,
                },
            )],
            temperature: Some(-3.0),
            ..Default::default()
        },
        common: Default::default(),
        nvext: None,
        chat_template_args: None,
        thinking: None,
        media_io_kwargs: None,
        return_tokens_as_token_ids: None,
        thinking_token_budget: None,
        unsupported_fields: Default::default(),
    };
    let result = validate_chat_completion_fields_generic(&request, MAX_TOP_LOGPROBS);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            error_response.1.message,
            format!("{VALIDATION_PREFIX}Temperature must be between 0 and 2, got -3")
        );
    }

    // Top P: Should be a float between 0.0 and 1.0
    let request = NvCreateChatCompletionRequest {
        preserve_thinking: None,
        responses_tools: None,
        chat_template_tools: None,
        inner: CreateChatCompletionRequest {
            model: "test-model".to_string(),
            messages: vec![ChatCompletionRequestMessage::User(
                ChatCompletionRequestUserMessage {
                    content: ChatCompletionRequestUserMessageContent::Text("Hello".to_string()),
                    name: None,
                },
            )],
            top_p: Some(-3.0),
            ..Default::default()
        },
        common: Default::default(),
        nvext: None,
        chat_template_args: None,
        thinking: None,
        media_io_kwargs: None,
        return_tokens_as_token_ids: None,
        thinking_token_budget: None,
        unsupported_fields: Default::default(),
    };
    let result = validate_chat_completion_fields_generic(&request, MAX_TOP_LOGPROBS);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            error_response.1.message,
            format!("{VALIDATION_PREFIX}Top_p must be between 0 and 1, got -3")
        );
    }

    // Repetition Penalty: Should be a float between 0.0 and 2.0
    let request = NvCreateChatCompletionRequest {
        preserve_thinking: None,
        responses_tools: None,
        chat_template_tools: None,
        inner: CreateChatCompletionRequest {
            model: "test-model".to_string(),
            messages: vec![ChatCompletionRequestMessage::User(
                ChatCompletionRequestUserMessage {
                    content: ChatCompletionRequestUserMessageContent::Text("Hello".to_string()),
                    name: None,
                },
            )],
            ..Default::default()
        },
        common: CommonExt::builder()
            .repetition_penalty(-3.0)
            .build()
            .unwrap(),
        nvext: None,
        chat_template_args: None,
        thinking: None,
        media_io_kwargs: None,
        return_tokens_as_token_ids: None,
        thinking_token_budget: None,
        unsupported_fields: Default::default(),
    };
    let result = validate_chat_completion_fields_generic(&request, MAX_TOP_LOGPROBS);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            error_response.1.message,
            format!("{VALIDATION_PREFIX}Repetition penalty must be between 0 and 2, got -3")
        );
    }

    // Top Logprobs: Should be a positive integer between 0 and 20
    let request = NvCreateChatCompletionRequest {
        preserve_thinking: None,
        responses_tools: None,
        chat_template_tools: None,
        inner: CreateChatCompletionRequest {
            model: "test-model".to_string(),
            messages: vec![ChatCompletionRequestMessage::User(
                ChatCompletionRequestUserMessage {
                    content: ChatCompletionRequestUserMessageContent::Text("Hello".to_string()),
                    name: None,
                },
            )],
            top_logprobs: Some(25),
            ..Default::default()
        },
        common: Default::default(),
        nvext: None,
        chat_template_args: None,
        thinking: None,
        media_io_kwargs: None,
        return_tokens_as_token_ids: None,
        thinking_token_budget: None,
        unsupported_fields: Default::default(),
    };
    let result = validate_chat_completion_fields_generic(&request, MAX_TOP_LOGPROBS);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(
            error_response.1.message,
            format!("{VALIDATION_PREFIX}Top_logprobs must be between 0 and 20, got 25")
        );
    }
}

#[test]
fn test_chat_completions_unknown_fields_rejected() {
    // Test that known unsupported fields are rejected and all shown in error message
    let json = r#"{
            "messages": [{"role": "user", "content": "Hello"}],
            "model": "test-model",
            "add_special_tokens": true,
            "documents": ["doc1"],
            "chat_template": "custom"
        }"#;

    let request: NvCreateChatCompletionRequest = serde_json::from_str(json).unwrap();

    // Verify all unsupported fields were captured
    assert!(
        request
            .unsupported_fields
            .contains_key("add_special_tokens")
    );
    assert!(request.unsupported_fields.contains_key("documents"));
    assert!(request.unsupported_fields.contains_key("chat_template"));

    let result = validate_chat_completion_fields_generic(&request, MAX_TOP_LOGPROBS);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        let msg = &error_response.1.message;
        assert!(msg.contains("Unsupported parameter"));
        // Verify all fields appear in the error message
        assert!(msg.contains("add_special_tokens"));
        assert!(msg.contains("documents"));
        assert!(msg.contains("chat_template"));
    }
}

#[test]
fn test_completions_unsupported_fields_rejected() {
    // Test that known unsupported fields are rejected and all shown in error message
    let json = r#"{
            "model": "test-model",
            "prompt": "Hello",
            "add_special_tokens": true,
            "response_format": {"type": "json_object"}
        }"#;

    let request: NvCreateCompletionRequest = serde_json::from_str(json).unwrap();

    // Verify both unsupported fields were captured
    assert!(
        request
            .unsupported_fields
            .contains_key("add_special_tokens")
    );
    assert!(request.unsupported_fields.contains_key("response_format"));

    let result = validate_completion_fields_generic(&request, MAX_LOGPROBS);
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        let msg = &error_response.1.message;
        assert!(msg.contains("Unsupported parameter"));
        // Verify both fields appear in error message
        assert!(msg.contains("add_special_tokens"));
        assert!(msg.contains("response_format"));
    }
}

#[tokio::test]
async fn non_streaming_aggregation_late_unavailable_surfaces_as_503() {
    use dynamo_protocols::types::CreateChatCompletionStreamResponse;
    use dynamo_runtime::error::DynamoError;
    use futures::stream;

    let normal_event = Annotated {
        data: Some(NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner: CreateChatCompletionStreamResponse {
                id: "test-id".to_string(),
                choices: vec![],
                created: 0,
                model: "test-model".to_string(),
                system_fingerprint: None,
                object: "chat.completion.chunk".to_string(),
                service_tier: None,
                usage: None,
            },
            nvext: None,
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
        }),
        id: Some("msg-1".to_string()),
        event: None,
        comment: None,
        error: None,
    };
    let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: None,
        error: Some(
            DynamoError::builder()
                .class(ErrorClass::Unavailable)
                .diagnostic("worker unavailable at /srv/private/backend.rs")
                .build(),
        ),
    };

    let checked = check_for_backend_error(
        stream::iter(vec![normal_event, error_event]),
        BackendErrorCheck::UntilFirstEvent,
    )
    .await
    .expect("the first normal item must pass preflight");
    let error =
        NvCreateChatCompletionResponse::from_annotated_stream(checked, ParsingOptions::default())
            .await
            .expect_err("the late typed error must fail aggregation");
    let response =
        non_streaming_aggregation_error_response(error, "Failed to parse chat completion response");

    assert_eq!(response.0, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.1.code, StatusCode::SERVICE_UNAVAILABLE.as_u16());
    assert!(!response.1.message.contains("/srv/private"));
}

#[tokio::test]
async fn test_check_for_backend_error_with_error_event() {
    use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
    use futures::stream;

    // Create an error event
    let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: Some(vec!["Backend service unavailable".to_string()]),
        error: None,
    };

    let test_stream = stream::iter(vec![error_event]);
    let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

    // Should return an error
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::INTERNAL_SERVER_ERROR);
        // Backend-supplied 5xx text must not be forwarded to the client.
        assert_eq!(error_response.1.message, "Internal server error");
        assert!(
            !error_response
                .1
                .message
                .contains("Backend service unavailable")
        );
    }
}

#[tokio::test]
async fn test_check_for_backend_error_with_typed_invalid_argument() {
    use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};
    use futures::stream;

    let wire = serde_json::to_value(
        DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::InvalidArgument))
            .message("unsupported JSON schema keyword")
            .build(),
    )
    .unwrap();
    let normalized: DynamoError = serde_json::from_value(wire).unwrap();
    assert_eq!(
        normalized.error_type(),
        ErrorType::Backend(BackendError::InvalidArgument)
    );
    assert_eq!(normalized.class(), ErrorType::InvalidRequest);

    for error in [
        DynamoError::builder()
            .error_type(ErrorType::InvalidArgument)
            .message("unsupported JSON schema keyword")
            .build(),
        DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::InvalidArgument))
            .message("unsupported JSON schema keyword")
            .build(),
        normalized,
    ] {
        let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: None,
            error: Some(error),
        };

        let result = check_for_backend_error(
            stream::iter(vec![error_event]),
            BackendErrorCheck::UntilFirstEvent,
        )
        .await;

        let error_response = match result {
            Err(error_response) => error_response,
            Ok(_) => panic!("typed invalid argument must fail"),
        };
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(error_response.1.code, StatusCode::BAD_REQUEST.as_u16());
        assert_eq!(error_response.1.error_type, "Bad Request");
        assert_eq!(error_response.1.message, "Invalid request");
    }
}

#[tokio::test]
async fn wire_roundtripped_transport_subtypes_keep_semantic_status() {
    use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorClass, ErrorType};
    use futures::stream;

    for (error_type, expected_class, expected_status) in [
        (
            ErrorType::Backend(BackendError::Disconnected),
            ErrorClass::Unavailable,
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        (
            ErrorType::Backend(BackendError::ResponseTimeout),
            ErrorClass::DeadlineExceeded,
            StatusCode::GATEWAY_TIMEOUT,
        ),
    ] {
        let wire = serde_json::to_value(
            DynamoError::builder()
                .error_type(error_type)
                .diagnostic("PRIVATE_BACKEND_DIAGNOSTIC")
                .build(),
        )
        .unwrap();
        let error: DynamoError = serde_json::from_value(wire).unwrap();
        assert_eq!(error.error_type(), error_type);
        assert_eq!(error.class(), expected_class);

        let unary_response =
            ErrorMessage::from_anyhow(error.clone().into(), "backend request failed");
        assert_eq!(unary_response.0, expected_status);
        assert!(
            !unary_response
                .1
                .message
                .contains("PRIVATE_BACKEND_DIAGNOSTIC")
        );

        let event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: None,
            error: Some(error),
        };
        let response = match check_for_backend_error(
            stream::iter([event]),
            BackendErrorCheck::UntilFirstEvent,
        )
        .await
        {
            Err(response) => response,
            Ok(_) => panic!("typed backend failure must fail preflight"),
        };

        assert_eq!(response.0, expected_status);
        assert_eq!(response.1.code, expected_status.as_u16());
        assert!(!response.1.message.contains("PRIVATE_BACKEND_DIAGNOSTIC"));
    }
}

#[tokio::test]
async fn test_check_for_backend_error_preserves_timeout_outcome() {
    use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType as DynamoErrorType};
    use futures::stream;

    for error_type in [
        DynamoErrorType::DeadlineExceeded,
        DynamoErrorType::ResponseTimeout,
        DynamoErrorType::ConnectionTimeout,
        DynamoErrorType::Backend(BackendError::ResponseTimeout),
        DynamoErrorType::Backend(BackendError::ConnectionTimeout),
    ] {
        let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: None,
            error: Some(
                DynamoError::builder()
                    .error_type(error_type)
                    .message("typed timeout")
                    .build(),
            ),
        };

        let response = match check_for_backend_error(
            stream::iter(vec![error_event]),
            BackendErrorCheck::UntilFirstEvent,
        )
        .await
        {
            Err(response) => response,
            Ok(_) => panic!("typed timeout must fail preflight: {error_type:?}"),
        };
        assert_eq!(response.0, StatusCode::GATEWAY_TIMEOUT, "{error_type:?}");
        assert_eq!(response.1.code, StatusCode::GATEWAY_TIMEOUT.as_u16());
        assert_eq!(
            extract_error_type_from_response(&response),
            ErrorType::Internal,
            "{error_type:?}",
        );
        assert_eq!(
            terminal_outcome_for_error_response(&response),
            TerminalOutcome::TimedOut,
            "{error_type:?}",
        );
    }
}

#[test]
fn lifecycle_stream_error_classifies_borrowed_typed_errors() {
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType as DynamoErrorType};

    for (kind, expected) in [
        (DynamoErrorType::ResponseTimeout, ErrorType::ResponseTimeout),
        (
            DynamoErrorType::ConnectionTimeout,
            ErrorType::ResponseTimeout,
        ),
        (
            DynamoErrorType::Backend(BackendError::ResponseTimeout),
            ErrorType::ResponseTimeout,
        ),
        (
            DynamoErrorType::Backend(BackendError::ConnectionTimeout),
            ErrorType::ResponseTimeout,
        ),
        (DynamoErrorType::Cancelled, ErrorType::Cancelled),
        (
            DynamoErrorType::Backend(BackendError::Cancelled),
            ErrorType::Cancelled,
        ),
        (DynamoErrorType::ResourceExhausted, ErrorType::Overload),
        (DynamoErrorType::WorkerOverloaded, ErrorType::Overload),
        (
            DynamoErrorType::WorkerRankOverloaded(4),
            ErrorType::Overload,
        ),
        (DynamoErrorType::Unavailable, ErrorType::Unavailable),
        (DynamoErrorType::WorkerUnavailable, ErrorType::Unavailable),
        (DynamoErrorType::InvalidArgument, ErrorType::Validation),
        (
            DynamoErrorType::Backend(BackendError::InvalidArgument),
            ErrorType::Validation,
        ),
        (DynamoErrorType::Internal, ErrorType::Internal),
    ] {
        let error = DynamoError::builder()
            .error_type(kind)
            .message("typed failure")
            .build();
        assert_eq!(stream_error_type(&error), expected, "{kind:?}");
    }
}

#[tokio::test]
async fn test_completion_backend_invalid_argument_surfaces_as_400() {
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};
    use futures::stream;

    let error_event = Annotated::<NvCreateCompletionResponse> {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: None,
        error: Some(
            DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                .message("Dynamo's SGLang backend does not currently support logprobs >= 1")
                .build(),
        ),
    };

    let error_response = match check_for_backend_error(
        stream::iter(vec![error_event]),
        BackendErrorCheck::UntilFirstEvent,
    )
    .await
    {
        Ok(_) => panic!("typed completion error must fail"),
        Err(error_response) => error_response,
    };

    assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
    assert_eq!(error_response.1.code, StatusCode::BAD_REQUEST.as_u16());
    assert_eq!(error_response.1.error_type, "Bad Request");
    assert_eq!(error_response.1.message, "Invalid request");
}

#[tokio::test]
async fn test_batch_completion_checks_every_stream_for_backend_errors() {
    use dynamo_runtime::error::{BackendError, DynamoError, ErrorType};
    use futures::stream;

    let normal_event = Annotated::<NvCreateCompletionResponse> {
        data: Some(make_completion_chunk("ok", None, None)),
        id: None,
        event: None,
        comment: None,
        error: None,
    };
    let error_event = Annotated::<NvCreateCompletionResponse> {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: None,
        error: Some(
            DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                .message("invalid second prompt")
                .build(),
        ),
    };

    let result = check_completion_batch_streams(
        vec![
            stream::iter(vec![normal_event]),
            stream::iter(vec![error_event]),
        ],
        BackendErrorCheck::UntilFirstEvent,
    )
    .await;

    let backend_error = match result {
        Ok(_) => panic!("an error in any batch prompt must fail the request"),
        Err(backend_error) => backend_error,
    };
    let error_response = backend_error_response(backend_error, false);
    assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
    assert_eq!(error_response.1.code, StatusCode::BAD_REQUEST.as_u16());
    assert_eq!(error_response.1.error_type, "Bad Request");
    assert_eq!(error_response.1.message, "Invalid request");
}

#[tokio::test]
async fn test_check_for_backend_error_with_503_preserves_status() {
    use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
    use futures::stream;

    // Backend 5xx status codes must round-trip so clients can distinguish
    // retryable overload (503) from generic 500; only the body is sanitized.
    let error_json = r#"{"message":"engine pool exhausted at /srv/engine.py:88","code":503}"#;
    let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: Some(vec![error_json.to_string()]),
        error: None,
    };

    let test_stream = stream::iter(vec![error_event]);
    let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(error_response.1.code, 503);
        assert_eq!(error_response.1.message, "Internal server error");
        assert!(!error_response.1.message.contains("engine pool"));
        assert!(!error_response.1.message.contains("/srv/engine.py"));
    }
}

/// The streaming path must triage a backend status exactly as the unary
/// path does. Both once called `SanitizedError::for_backend_status`, which
/// preserves every 5xx, and only the unary path moved to
/// `BackendStatusAction`. A backend 501 therefore answered 501 mid-stream
/// and 500 as an `HttpError`, so the status a client saw depended on which
/// door the same failure came through.
///
/// The status codes here mirror `test_from_http_error_*` above, which is the
/// point: the two lists must not drift apart again.
#[tokio::test]
async fn test_check_for_backend_error_matches_unary_triage() {
    use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
    use futures::stream;

    for (code, expected) in [
        (399u16, 500u16),
        (500, 500),
        (501, 500),
        (507, 500),
        (503, 503),
        (504, 504),
    ] {
        let error_json =
            format!(r#"{{"message":"engine failed at /srv/engine.py:88","code":{code}}}"#);
        let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
            data: None,
            id: None,
            event: Some("error".to_string()),
            comment: Some(vec![error_json]),
            error: None,
        };

        let result = check_for_backend_error(
            stream::iter(vec![error_event]),
            BackendErrorCheck::UntilFirstEvent,
        )
        .await;
        let Err(response) = result else {
            panic!("backend status {code} should produce an error response");
        };
        assert_eq!(response.0.as_u16(), expected, "status for backend {code}");
        assert_eq!(response.1.code, expected, "body code for backend {code}");
        // Sanitisation must survive the retriage: a coerced 5xx still hides
        // the backend's own message, which can carry filesystem paths.
        assert_eq!(response.1.message, "Internal server error");
        assert!(!response.1.message.contains("/srv/engine.py"));
    }
}

/// The configured overload status keeps its meaning on the streaming path,
/// and reports as an overload rather than by its registered reason.
#[tokio::test]
async fn test_check_for_backend_error_preserves_overload_status() {
    use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
    use futures::stream;

    let overload = overload_status_code();
    let error_json = format!(
        r#"{{"message":"shedding load at /srv/pool.py:12","code":{}}}"#,
        overload.as_u16()
    );
    let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: Some(vec![error_json]),
        error: None,
    };

    let result = check_for_backend_error(
        stream::iter(vec![error_event]),
        BackendErrorCheck::UntilFirstEvent,
    )
    .await;
    let Err(response) = result else {
        panic!("an overload status should produce an error response");
    };
    assert_eq!(response.0, overload);
    assert_eq!(response.1.code, overload.as_u16());
    assert_eq!(response.1.error_type, "Overloaded");
    assert_eq!(classify_error_for_metrics(overload), ErrorType::Overload);
    assert!(!response.1.message.contains("/srv/pool.py"));
}

/// `map_error_code_to_error_type` and `classify_error_for_metrics` must read
/// the configured overload code rather than the literal 529. Both once
/// special-cased 529 only, and both consulted `canonical_reason()` first, so
/// a registered status such as 507 never reached the overload arm: the
/// response said "Insufficient Storage" and the metric said `Internal`. 529
/// hid that, because IANA does not register it.
///
/// This asserts the wiring, not a non-default value. `overload_status_code`
/// caches in a `LazyLock`, so a test cannot change it after first use, and
/// only a process started with `DYN_HTTP_OVERLOAD_STATUS_CODE` set exercises
/// the non-default path.
#[test]
fn test_overload_classification_follows_configured_code() {
    let overload = overload_status_code();
    assert_eq!(map_error_code_to_error_type(overload), "Overloaded");
    assert_eq!(classify_error_for_metrics(overload), ErrorType::Overload);
}

#[tokio::test]
async fn test_check_for_backend_error_with_499_sanitizes_cancellation() {
    use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
    use futures::stream;

    // 499 falls inside is_client_error(); ensure cancellation text from
    // the backend (e.g. context IDs) cannot reach the client.
    let error_json = r#"{"message":"Context id abc-123 cancelled at /srv/queue.py:42","code":499}"#;
    let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: Some(vec![error_json.to_string()]),
        error: None,
    };

    let test_stream = stream::iter(vec![error_event]);
    let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0.as_u16(), 499);
        assert_eq!(error_response.1.code, 499);
        assert_eq!(error_response.1.message, "Request cancelled");
        assert!(!error_response.1.message.contains("abc-123"));
        assert!(!error_response.1.message.contains("/srv/queue.py"));
    }
}

#[tokio::test]
async fn test_check_for_backend_error_skips_leading_annotation_frames() {
    use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
    use futures::stream;

    // Streams prepend a request_id annotation before forwarding engine
    // events. An immediate backend error in the next slot must still be
    // caught so a 4xx surfaces as a 4xx instead of falling through to
    // the generic fold/parse 500.
    let annotation = Annotated::<NvCreateChatCompletionStreamResponse>::from_annotation(
        ANNOTATION_REQUEST_ID,
        &"req-123".to_string(),
    )
    .expect("annotation construction should succeed");
    let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: Some(vec![
            r#"{"message":"bad input from client","code":400}"#.to_string(),
        ]),
        error: None,
    };

    let test_stream = stream::iter(vec![annotation, error_event]);
    let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

    assert!(
        result.is_err(),
        "annotation followed by an error event must still be detected as an error"
    );
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::BAD_REQUEST);
        assert_eq!(error_response.1.code, 400);
        assert_eq!(error_response.1.message, "Bad Request");
        assert!(!error_response.1.message.contains("bad input from client"));
    }
}

#[tokio::test]
async fn test_request_id_annotations_do_not_hide_backend_error() {
    use futures::stream;

    let annotations = request_id_annotation::<serde_json::Value>(
        Some(vec![ANNOTATION_REQUEST_ID.to_string(); 32]),
        "req-123",
    )
    .into_iter()
    .collect::<Vec<_>>();
    assert_eq!(annotations.len(), 1);
    assert_eq!(annotations[0].event.as_deref(), Some(ANNOTATION_REQUEST_ID));
    assert_eq!(
        annotations[0].comment,
        Some(vec![r#""req-123""#.to_string()])
    );
    let error = Annotated {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: Some(vec![r#"{"message":"private","code":400}"#.to_string()]),
        error: None,
    };
    let events = stream::iter(annotations).chain(stream::once(async { error }));
    let response = match check_for_backend_error(events, BackendErrorCheck::UntilFirstEvent).await {
        Err(response) => response,
        Ok(_) => panic!("duplicate annotations must not hide the backend error"),
    };
    assert_eq!(response.0, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn test_check_for_backend_error_sees_failure_after_excess_annotations() {
    use futures::stream;
    use std::sync::atomic::{AtomicUsize, Ordering};

    for check in [
        BackendErrorCheck::UntilFirstEvent,
        BackendErrorCheck::Bounded(std::time::Duration::from_secs(1)),
    ] {
        let polled = Arc::new(AtomicUsize::new(0));
        let annotations = stream::iter((0..MAX_LEADING_ANNOTATIONS + 1).map(|_| {
            Annotated::<serde_json::Value>::from_annotation(ANNOTATION_REQUEST_ID, &"req-123")
                .expect("request-id annotation")
        }));
        let errors = stream::once(async {
            Annotated::<serde_json::Value>::from_error("private backend failure")
        });
        let events = annotations.chain(errors).inspect({
            let polled = polled.clone();
            move |_| {
                polled.fetch_add(1, Ordering::Relaxed);
            }
        });

        let response = match check_for_backend_error(events, check).await {
            Err(response) => response,
            Ok(_) => panic!("annotation overflow must not commit HTTP success"),
        };
        assert_eq!(response.0, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(polled.load(Ordering::Relaxed), MAX_LEADING_ANNOTATIONS + 2);
        assert!(!response.1.0.message.contains("private"));
    }
}

#[tokio::test]
async fn excess_loading_annotations_do_not_fail_success_or_lose_request_id() {
    for check in [
        BackendErrorCheck::UntilFirstEvent,
        BackendErrorCheck::Bounded(std::time::Duration::from_secs(1)),
    ] {
        let request_id =
            Annotated::<serde_json::Value>::from_annotation(ANNOTATION_REQUEST_ID, &"req-retained")
                .unwrap();
        let loading = (0..64)
            .map(|_| Annotated::from_annotation("event.dynamo.test.loading", &true).unwrap());
        let data = Annotated::from_data(serde_json::json!({"text":"ok"}));
        let events =
            futures::stream::iter(std::iter::once(request_id).chain(loading).chain([data]));
        let returned: Vec<_> = check_for_backend_error(events, check)
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(returned.len(), MAX_LEADING_ANNOTATIONS + 1);
        assert_eq!(returned[0].event.as_deref(), Some(ANNOTATION_REQUEST_ID));
        assert_eq!(returned[0].comment, Some(vec![r#""req-retained""#.into()]));
        assert_eq!(
            returned.last().unwrap().data,
            Some(serde_json::json!({"text":"ok"}))
        );
    }
}

#[test]
fn typed_validation_is_not_overload_when_status_collides() {
    const CHILD: &str = "DYNAMO_TEST_LORA_422_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "http::service::openai::tests::typed_validation_is_not_overload_when_status_collides", "--nocapture"])
            .env(CHILD, "1")
            .env("DYN_HTTP_OVERLOAD_STATUS_CODE", "422")
            .output().unwrap();
        assert!(
            output.status.success()
                && String::from_utf8_lossy(&output.stdout)
                    .contains("test result: ok. 1 passed; 0 failed; 0 ignored;"),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use dynamo_runtime::error::{DynamoError, ErrorReason};
    assert_eq!(overload_status_code().as_u16(), 422);
    let validation = DynamoError::builder()
        .class(ErrorClass::InvalidRequest)
        .reason(ErrorReason::new("request.invalid_argument").unwrap())
        .public_message("invalid_lora_adapter")
        .diagnostic(
            r#"{"message":"private-source://user:secret@host/path?token=private","code":422}"#,
        )
        .build();
    let failures = &dynamo_metrics::request::DYNAM_FAILURES_TOTAL;
    let overload_before = failures
        .with_label_values(&["capacity_exhausted", "capacity.exhausted"])
        .get();
    let event: Annotated<serde_json::Value> = Annotated {
        data: None,
        id: None,
        event: Some("error".into()),
        comment: None,
        error: Some(validation.clone()),
    };
    let info = extract_backend_error_if_present(&event).unwrap();
    assert_eq!(
        info.semantic.as_ref().unwrap().class(),
        ErrorClass::InvalidRequest
    );
    let response = backend_error_response(info, true);
    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(response.1.message, "invalid_lora_adapter");
    assert_eq!(
        extract_error_type_from_response(&response),
        ErrorType::Validation
    );
    let unary = ErrorMessage::from_anyhow(validation.into(), "Failed to generate");
    assert_eq!(unary.0, StatusCode::BAD_REQUEST);
    assert_eq!(unary.1.message, "invalid_lora_adapter");
    assert_eq!(
        extract_error_type_from_response(&unary),
        ErrorType::Validation
    );
    let local = ErrorMessage::from_http_error(
        ErrorClass::InvalidRequest,
        HttpError {
            code: 422,
            message: "invalid_lora_adapter".into(),
        },
    );
    assert_eq!(local.0.as_u16(), 422);
    assert_eq!(local.1.message, "invalid_lora_adapter");
    assert_eq!(
        extract_error_type_from_response(&local),
        ErrorType::Validation
    );
    let direct = ErrorMessage::from_backend_http_error(HttpError {
        code: 422,
        message: "invalid_lora_adapter".into(),
    });
    assert_eq!(direct.0.as_u16(), 422);
    assert_eq!(direct.1.message, "invalid_lora_adapter");
    assert_eq!(
        extract_error_type_from_response(&direct),
        ErrorType::Validation
    );
    let legacy: Annotated<serde_json::Value> = Annotated {
        data: None,
        id: None,
        event: Some("error".into()),
        error: None,
        comment: Some(vec![
            r#"{"code":422,"message":"invalid_lora_adapter"}"#.into(),
        ]),
    };
    let legacy = backend_error_response(extract_backend_error_if_present(&legacy).unwrap(), true);
    assert_eq!(legacy.0.as_u16(), 422);
    assert_eq!(legacy.1.message, "invalid_lora_adapter");
    assert_eq!(
        extract_error_type_from_response(&legacy),
        ErrorType::Validation
    );
    assert_eq!(
        failures
            .with_label_values(&["capacity_exhausted", "capacity.exhausted"])
            .get(),
        overload_before
    );
    let overloaded: Annotated<serde_json::Value> = Annotated {
        error: Some(
            DynamoError::builder()
                .class(ErrorClass::CapacityExhausted)
                .diagnostic("private worker source")
                .build(),
        ),
        ..event
    };
    let response =
        backend_error_response(extract_backend_error_if_present(&overloaded).unwrap(), true);
    assert_eq!(response.0.as_u16(), 422);
    assert_eq!(
        extract_error_type_from_response(&response),
        ErrorType::Overload
    );
    assert!(!response.1.message.contains("private"));
}

#[test]
fn not_found_routes_are_not_overload_when_status_collides() {
    const CHILD: &str = "DYNAMO_TEST_NOT_FOUND_404_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "http::service::openai::tests::not_found_routes_are_not_overload_when_status_collides", "--nocapture"])
            .env(CHILD, "1")
            .env("DYN_HTTP_OVERLOAD_STATUS_CODE", "404")
            .output().unwrap();
        assert!(
            output.status.success()
                && String::from_utf8_lossy(&output.stdout)
                    .contains("test result: ok. 1 passed; 0 failed; 0 ignored;"),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    assert_eq!(overload_status_code().as_u16(), 404);
    let unknown_model = ErrorMessage::model_not_found();
    assert_eq!(unknown_model.1.error_type, "Not Found");
    assert_eq!(
        extract_error_type_from_response(&unknown_model),
        ErrorType::NotFound
    );
    let unmatched = unmatched_route_response(&Method::GET, &Uri::from_static("/v1/nonexistent"));
    assert_eq!(unmatched.1.error_type, "Not Found");
    let disabled = disabled_endpoint_response(&Uri::from_static("/v1/chat/completions"));
    assert_eq!(disabled.1.error_type, "Not Found");
}

#[tokio::test]
async fn test_check_for_backend_error_replays_leading_annotation_frames() {
    use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
    use dynamo_protocols::types::CreateChatCompletionStreamResponse;
    use futures::stream::{self, StreamExt};

    // A leading annotation followed by a normal data event must yield
    // a stream that replays both, in their original order.
    let annotation = Annotated::<NvCreateChatCompletionStreamResponse>::from_annotation(
        ANNOTATION_REQUEST_ID,
        &"req-123".to_string(),
    )
    .expect("annotation construction should succeed");
    let normal_event = Annotated::<NvCreateChatCompletionStreamResponse> {
        data: Some(NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner: CreateChatCompletionStreamResponse {
                id: "test-id".to_string(),
                choices: vec![],
                created: 0,
                model: "test-model".to_string(),
                system_fingerprint: None,
                object: "chat.completion.chunk".to_string(),
                service_tier: None,
                usage: None,
            },
            nvext: None,
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
        }),
        id: Some("msg-1".to_string()),
        event: None,
        comment: None,
        error: None,
    };

    let test_stream = stream::iter(vec![annotation; MAX_LEADING_ANNOTATIONS])
        .chain(stream::once(async { normal_event }));
    let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

    assert!(result.is_ok());
    let mut returned: Vec<_> = result.unwrap().collect().await;
    assert_eq!(returned.len(), MAX_LEADING_ANNOTATIONS + 1);
    let first = returned.remove(0);
    assert_eq!(first.event.as_deref(), Some(ANNOTATION_REQUEST_ID));
    assert!(
        returned[..MAX_LEADING_ANNOTATIONS - 1]
            .iter()
            .all(|event| event.event.as_deref() == Some(ANNOTATION_REQUEST_ID))
    );
    assert_eq!(returned.last().unwrap().id.as_deref(), Some("msg-1"));
}

/// The timeout branch of a `Bounded` check is the one path that hands back
/// annotations it has already taken off the stream. Dropping them there
/// loses the request-id frame silently, behind an HTTP 200 that still
/// looks healthy.
#[tokio::test(start_paused = true)]
async fn test_check_for_backend_error_bounded_replays_annotations_after_window() {
    use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
    use futures::stream::StreamExt;

    let annotation = Annotated::<NvCreateChatCompletionStreamResponse>::from_annotation(
        ANNOTATION_REQUEST_ID,
        &"req-123".to_string(),
    )
    .expect("annotation construction should succeed");
    let window = std::time::Duration::from_millis(20);
    let stream = async_stream::stream! {
        yield annotation;
        // Outlast the window, so the check hands the stream over before
        // the first data event arrives.
        tokio::time::sleep(window * 10).await;
        yield Annotated::<NvCreateChatCompletionStreamResponse> {
            data: None,
            id: Some("msg-1".to_string()),
            event: None,
            comment: None,
            error: None,
        };
    };

    let started = tokio::time::Instant::now();
    let result = check_for_backend_error(stream, BackendErrorCheck::Bounded(window)).await;
    let waited = started.elapsed();

    assert!(
        waited < window * 5,
        "the check waited {waited:?}, past its {window:?} window"
    );
    let returned: Vec<_> = result
        .expect("an elapsed window is not an error")
        .collect()
        .await;
    assert_eq!(
        returned.len(),
        2,
        "buffered annotation must survive the window"
    );
    assert_eq!(returned[0].event.as_deref(), Some(ANNOTATION_REQUEST_ID));
    assert_eq!(returned[1].id.as_deref(), Some("msg-1"));
}

#[tokio::test(start_paused = true)]
async fn bounded_precommit_preserves_late_backend_error_for_sse() {
    use futures::StreamExt;

    let stream = async_stream::stream! {
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        yield Annotated::<serde_json::Value>::from_error("backend failure");
    };
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        check_for_backend_error_info(
            stream,
            BackendErrorCheck::Bounded(std::time::Duration::from_millis(5)),
        ),
    )
    .await
    .expect("bounded precommit must return before a silent backend");
    let Ok(mut stream) = result else {
        panic!("the late error must be delivered in the stream");
    };
    assert!(stream.next().await.unwrap().error.is_some());
}

fn chat_chunk(choice: serde_json::Value) -> Annotated<NvCreateChatCompletionStreamResponse> {
    let mut choice = choice;
    choice["index"] = 0.into();
    Annotated::from_data(
        serde_json::from_value(serde_json::json!({
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [choice],
        }))
        .unwrap(),
    )
}

/// The events the chat pre-commit check hands back, or `None` when it returned the error.
async fn chat_precommit(
    events: Vec<Annotated<NvCreateChatCompletionStreamResponse>>,
) -> Option<Vec<Annotated<NvCreateChatCompletionStreamResponse>>> {
    use futures::StreamExt;

    // The window never expires here: every stream below ends or fails first.
    let check = BackendErrorCheck::Bounded(std::time::Duration::from_secs(60));
    match check_chat_stream_for_backend_error_info(futures::stream::iter(events), check).await {
        Ok(stream) => Some(stream.collect().await),
        Err(_) => None,
    }
}

#[tokio::test]
async fn chat_precommit_returns_bad_gateway_for_malformed_worker_payload() {
    let mut event = Annotated::<NvCreateChatCompletionStreamResponse>::from_error(
        "invalid worker response payload",
    );
    event.error = Some(
        DynamoError::builder()
            .class(ErrorClass::BackendProtocol)
            .message("invalid worker response payload")
            .build(),
    );
    let Err(error) = check_chat_stream_for_backend_error_info(
        futures::stream::iter([event]),
        BackendErrorCheck::UntilFirstEvent,
    )
    .await
    else {
        panic!("a malformed worker frame must fail before HTTP headers are sent");
    };
    let (status, body) = backend_error_response(error, false);
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    assert_eq!(body.message, "Bad gateway");
}

/// A chat response can open with a role alone and with tokens a parser withholds. An
/// error right after those chunks keeps its HTTP status.
#[tokio::test]
async fn chat_precommit_looks_past_chunks_without_output() {
    use futures::StreamExt;

    let role_only = || chat_chunk(serde_json::json!({"delta": {"role": "assistant"}}));
    let withheld = || chat_chunk(serde_json::json!({"delta": {}}));
    let error = || Annotated::from_error("backend failure");

    assert!(
        chat_precommit(vec![role_only(), withheld(), error()])
            .await
            .is_none()
    );

    // Without a deadline the first chunk commits the response, so a backend that
    // stalls after it does not leave the client without a response.
    let stream = futures::stream::iter(vec![role_only(), error()]);
    let Ok(stream) =
        check_chat_stream_for_backend_error_info(stream, BackendErrorCheck::UntilFirstEvent).await
    else {
        panic!("the first chunk commits a check with no deadline");
    };
    assert_eq!(stream.count().await, 2);

    // Other streams commit at their first event, as before.
    let window = BackendErrorCheck::Bounded(std::time::Duration::from_secs(60));
    let stream = futures::stream::iter(vec![role_only(), error()]);
    let Ok(stream) = check_for_backend_error_info(stream, window).await else {
        panic!("the first event commits the response");
    };
    assert_eq!(stream.count().await, 2);
}

/// Output commits the response at once, and so does one chunk more than the cap, so the
/// check never holds a long run of chunks.
#[tokio::test]
async fn chat_precommit_commits_at_output_and_at_the_cap() {
    let withheld = || chat_chunk(serde_json::json!({"delta": {}}));
    let error = || Annotated::from_error("backend failure");

    for output in [
        serde_json::json!({"delta": {"content": "hi"}}),
        serde_json::json!({"delta": {}, "finish_reason": "stop"}),
    ] {
        let events = chat_precommit(vec![withheld(), chat_chunk(output), error()])
            .await
            .expect("output commits the response");
        assert_eq!(events.len(), 3);
        assert!(events[2].error.is_some());
    }

    let mut at_cap: Vec<_> = (0..MAX_LEADING_CHUNKS_WITHOUT_OUTPUT)
        .map(|_| withheld())
        .collect();
    at_cap.push(error());
    assert!(chat_precommit(at_cap).await.is_none());

    let mut past_cap: Vec<_> = (0..=MAX_LEADING_CHUNKS_WITHOUT_OUTPUT)
        .map(|_| withheld())
        .collect();
    past_cap.push(error());
    let events = chat_precommit(past_cap)
        .await
        .expect("a chunk past the cap commits the response");
    assert_eq!(events.len(), MAX_LEADING_CHUNKS_WITHOUT_OUTPUT + 2);
    assert!(events[..events.len() - 1].iter().all(|e| e.data.is_some()));
    assert!(events.last().unwrap().error.is_some());

    // The chunks looked past do not use up the room kept for annotations.
    let annotation = Annotated {
        data: None,
        id: None,
        event: Some(ANNOTATION_REQUEST_ID.to_string()),
        comment: None,
        error: None,
    };
    let mut events: Vec<_> = (0..MAX_LEADING_CHUNKS_WITHOUT_OUTPUT)
        .map(|_| withheld())
        .collect();
    events.push(annotation);
    events.push(chat_chunk(serde_json::json!({"delta": {"content": "hi"}})));
    let events = chat_precommit(events).await.expect("output commits");
    assert_eq!(events.len(), MAX_LEADING_CHUNKS_WITHOUT_OUTPUT + 2);
}

#[tokio::test]
async fn test_check_for_backend_error_with_empty_stream() {
    use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
    use futures::stream::{self, StreamExt};

    // Create an empty stream
    let test_stream = stream::iter::<Vec<Annotated<NvCreateChatCompletionStreamResponse>>>(vec![]);
    let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

    // Should return Ok with an empty stream
    assert!(result.is_ok());
    let mut returned_stream = result.unwrap();

    // Verify stream is empty
    let first = returned_stream.next().await;
    assert!(first.is_none());
}

#[tokio::test]
async fn test_check_for_backend_error_with_comment_but_no_event_type() {
    use dynamo_discovery::types::openai::chat_completions::NvCreateChatCompletionStreamResponse;
    use futures::stream;

    // Create an event with comment but no event type and no data (error indicator)
    let error_event = Annotated::<NvCreateChatCompletionStreamResponse> {
        data: None,
        id: None,
        event: None,
        comment: Some(vec!["Connection timeout".to_string()]),
        error: None,
    };

    let test_stream = stream::iter(vec![error_event]);
    let result = check_for_backend_error(test_stream, BackendErrorCheck::UntilFirstEvent).await;

    // Should return an error based on is_backend_error_event logic
    assert!(result.is_err());
    if let Err(error_response) = result {
        assert_eq!(error_response.0, StatusCode::INTERNAL_SERVER_ERROR);
        // Backend comment text falls under the 5xx default — must be
        // sanitized so it cannot leak internals to the client.
        assert_eq!(error_response.1.message, "Internal server error");
        assert!(!error_response.1.message.contains("Connection timeout"));
    }
}

#[test]
fn test_classify_error_for_metrics_bad_request_is_validation() {
    assert_eq!(
        classify_error_for_metrics(StatusCode::BAD_REQUEST),
        ErrorType::Validation
    );
}

#[test]
fn test_classify_error_for_metrics_status_codes() {
    assert_eq!(
        classify_error_for_metrics(StatusCode::NOT_FOUND),
        ErrorType::NotFound
    );
    assert_eq!(
        classify_error_for_metrics(StatusCode::NOT_IMPLEMENTED),
        ErrorType::NotImplemented
    );
    assert_eq!(
        classify_error_for_metrics(StatusCode::TOO_MANY_REQUESTS),
        ErrorType::Overload
    );
    assert_eq!(
        classify_error_for_metrics(StatusCode::SERVICE_UNAVAILABLE),
        ErrorType::Unavailable
    );
    assert_eq!(
        classify_error_for_metrics(overload_status_code()),
        ErrorType::Overload
    );
    assert_eq!(
        classify_error_for_metrics(StatusCode::INTERNAL_SERVER_ERROR),
        ErrorType::Internal
    );
}

#[test]
fn test_classify_error_for_metrics_client_errors() {
    // Other 4xx errors should be classified as validation
    assert_eq!(
        classify_error_for_metrics(StatusCode::UNAUTHORIZED),
        ErrorType::Validation
    );
    assert_eq!(
        classify_error_for_metrics(StatusCode::FORBIDDEN),
        ErrorType::Validation
    );
}

#[test]
fn runtime_lora_unknown_base_does_not_echo_source_prefix() {
    let error = resolve_runtime_lora_model(
        "opaque-secret-reference|provider-reference",
        &dynamo_lora::runtime::RuntimeLoraConfig { enabled: true },
        |_| false,
        |_| None,
        || Err(RuntimeLoraError::BaseModelRequired),
    )
    .expect_err("unknown base must fail");
    assert!(!error.to_string().contains("opaque-secret-reference"));
    assert!(!format!("{error:?}").contains("opaque-secret-reference"));
    let response = runtime_lora_error_response(error);
    assert_eq!(response.0, StatusCode::NOT_FOUND);
    let body = serde_json::to_value(response.1.0).unwrap();
    assert_eq!(
        body,
        serde_json::to_value(ErrorMessage::model_not_found().1.0).unwrap()
    );
    assert!(!body.to_string().contains("opaque-secret-reference"));
}

#[test]
fn runtime_lora_rejects_custom_chat_processors_without_affecting_completions() {
    use dynamo_discovery::ModelManager;
    use dynamo_discovery::engines::{StreamingEngineAdapter, make_echo_engine};
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use dynamo_model_card::model_type::{ModelInput, ModelType};
    use dynamo_router_protocol::worker_type::WorkerType;

    for custom_processor in [false, true] {
        let manager = ModelManager::new();
        let mut card = ModelDeploymentCard::default();
        card.model_input = ModelInput::Tokens;
        card.model_type = ModelType::Chat | ModelType::Completions;
        card.worker_type = Some(WorkerType::Aggregated);
        card.runtime_config
            .taints
            .insert("dynamo.runtime-lora/v2".into());
        for (key, value) in [
            ("supports_runtime_lora_resolution", serde_json::json!(true)),
            ("runtime_lora_protocol_versions", serde_json::json!([2])),
            ("runtime_lora_schemes", serde_json::json!(["custom"])),
        ] {
            card.runtime_config.set_engine_specific(key, value).unwrap();
        }
        let mut workers = WorkerSet::new("workers".into(), "checksum".into(), card.clone());
        workers.set_chat_engine(Arc::new(StreamingEngineAdapter::new(make_echo_engine())));
        workers.set_completions_engine(Arc::new(StreamingEngineAdapter::new(make_echo_engine())));
        workers.set_chat_engine_parses_output(custom_processor);
        let (_instances, instance_rx) = tokio::sync::watch::channel(vec![1]);
        let (_configs, config_rx) =
            tokio::sync::watch::channel(std::collections::HashMap::from([(
                1,
                card.runtime_config,
            )]));
        workers.set_instance_watcher(instance_rx);
        workers.set_test_runtime_config_watcher(config_rx);
        assert!(manager.add_worker_set("base", "workers", workers));
        let config = RuntimeLoraConfig { enabled: true };
        let catalog = manager.catalog_snapshot();
        let chat_surface = catalog::has_chat_surface;
        let result =
            runtime_lora_selection(&catalog, &config, "base|custom:///adapter", chat_surface);
        if custom_processor {
            let error = result.unwrap_err();
            assert_eq!(error.0, StatusCode::BAD_REQUEST);
            assert_eq!(error.1.0.message, "runtime_lora_unsupported");
        } else {
            assert!(result.unwrap().is_some());
        }
        assert!(
            runtime_lora_selection(&catalog, &config, "base", chat_surface)
                .unwrap()
                .is_none()
        );
        assert!(
            runtime_lora_selection(
                &catalog,
                &config,
                "base|custom:///adapter",
                WorkerSet::has_completions_engine,
            )
            .unwrap()
            .is_some()
        );
    }
}

#[test]
fn runtime_lora_unsupported_base_maps_to_bad_request() {
    let response = runtime_lora_error_response(RuntimeLoraError::BaseModelUnsupported(
        "known-base".to_string(),
    ));

    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(response.1.0.message, "runtime_lora_unsupported");
}

#[test]
fn runtime_lora_selection_recovers_after_capability_loss() {
    use dynamo_discovery::ModelManager;
    use dynamo_discovery::engines::{StreamingEngineAdapter, make_echo_engine};
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use dynamo_model_card::model_type::{ModelInput, ModelType};
    use dynamo_router_protocol::worker_type::WorkerType;

    let manager = ModelManager::new();
    let mut card = ModelDeploymentCard::default();
    card.model_input = ModelInput::Tokens;
    card.model_type = ModelType::Chat | ModelType::Completions;
    card.worker_type = Some(WorkerType::Aggregated);
    card.runtime_config
        .taints
        .insert("dynamo.runtime-lora/v2".into());
    for (key, value) in [
        ("supports_runtime_lora_resolution", serde_json::json!(true)),
        ("runtime_lora_protocol_versions", serde_json::json!([2])),
        ("runtime_lora_schemes", serde_json::json!(["custom"])),
    ] {
        card.runtime_config.set_engine_specific(key, value).unwrap();
    }
    let mut worker_set = WorkerSet::new("workers".into(), "checksum".into(), card.clone());
    worker_set.set_chat_engine(Arc::new(StreamingEngineAdapter::new(make_echo_engine())));
    worker_set.set_completions_engine(Arc::new(StreamingEngineAdapter::new(make_echo_engine())));
    let (instances, instance_rx) = tokio::sync::watch::channel(vec![1]);
    let (configs, config_rx) = tokio::sync::watch::channel(std::collections::HashMap::new());
    worker_set.set_instance_watcher(instance_rx);
    worker_set.set_test_runtime_config_watcher(config_rx);
    assert!(manager.add_worker_set("base", "workers", worker_set));
    assert!(manager.register_alias("base-alias", "base"));
    let config = RuntimeLoraConfig { enabled: true };
    let catalog = manager.catalog_snapshot();
    let requests = [
        "base|opaque-private-reference",
        "base-alias|opaque-private-reference",
        "opaque-private-reference",
    ];

    for (worker_ids, advertised) in [
        (vec![1], false),
        (vec![1], true),
        (Vec::new(), true),
        (vec![1], true),
    ] {
        let available = !worker_ids.is_empty() && advertised;
        instances.send_replace(worker_ids);
        configs.send_replace(if advertised {
            std::collections::HashMap::from([(1, card.runtime_config.clone())])
        } else {
            std::collections::HashMap::new()
        });
        for surface in [
            WorkerSet::has_chat_engine as fn(&WorkerSet) -> bool,
            WorkerSet::has_completions_engine,
        ] {
            assert!(
                runtime_lora_selection(&catalog, &config, "base", surface)
                    .unwrap()
                    .is_none()
            );
            for requested in requests {
                let selection = runtime_lora_selection(&catalog, &config, requested, surface)
                    .unwrap()
                    .unwrap();
                assert_eq!(selection.base_model_name, "base");
                assert_eq!(selection.source_uri.as_str(), "opaque-private-reference");
                let result = catalog::completions_selection(&catalog, &selection.base_model_name);
                if available {
                    assert!(result.is_ok());
                } else {
                    let response = model_engine_error_response(&result.err().unwrap(), true);
                    assert_eq!(response.0, StatusCode::SERVICE_UNAVAILABLE);
                    assert_eq!(response.1.message, "runtime_lora_capability_unavailable");
                    assert_eq!(
                        extract_error_type_from_response(&response),
                        ErrorType::Unavailable
                    );
                    assert!(
                        !serde_json::to_string(&response.1.0)
                            .unwrap()
                            .contains("opaque-private-reference")
                    );
                }
            }
        }
    }
    for requested in requests {
        let response = runtime_lora_selection(
            &catalog,
            &config,
            requested,
            WorkerSet::has_embeddings_engine,
        )
        .unwrap_err();
        assert_eq!(response.0, StatusCode::BAD_REQUEST);
        assert_eq!(response.1.0.message, "runtime_lora_unsupported");
    }
}

#[test]
fn test_extract_error_type_from_response_validation() {
    let response = ErrorMessage::from_http_error(
        ErrorClass::InvalidRequest,
        HttpError {
            code: 400,
            message: "Validation: bad input".to_string(),
        },
    );
    assert_eq!(
        extract_error_type_from_response(&response),
        ErrorType::Validation
    );
}

#[test]
fn test_extract_error_type_from_response_not_found() {
    let response = ErrorMessage::model_not_found();
    assert_eq!(
        extract_error_type_from_response(&response),
        ErrorType::NotFound
    );
}

#[test]
fn test_extract_error_type_from_response_unavailable() {
    let response =
        ErrorMessage::from_model_error(&ModelManagerError::ModelUnavailable("x".to_string()));
    assert_eq!(
        extract_error_type_from_response(&response),
        ErrorType::Unavailable
    );
}

#[test]
fn test_from_model_error_maps_correctly() {
    let not_found = ModelManagerError::ModelNotFound("x".to_string());
    assert_eq!(
        ErrorMessage::from_model_error(&not_found).0,
        StatusCode::NOT_FOUND
    );

    let unavailable = ModelManagerError::ModelUnavailable("x".to_string());
    assert_eq!(
        ErrorMessage::from_model_error(&unavailable).0,
        StatusCode::SERVICE_UNAVAILABLE
    );

    assert_eq!(
        ErrorMessage::from_model_error(&ModelManagerError::NoModelRegistered).0,
        StatusCode::NOT_FOUND
    );
    let name_required = ErrorMessage::from_model_error(&ModelManagerError::ModelNameRequired);
    assert_eq!(name_required.0, StatusCode::BAD_REQUEST);
    assert!(
        name_required.1.message.contains("Model name required"),
        "{}",
        name_required.1.message
    );
}

/// The not-ready 503 must be customer-facing: clear and actionable, but free
/// of internal worker-role / topology taxonomy. Whichever role is missing
/// (prefill or decode), the client sees the same text — so the message must
/// never name a specific role, namespace, or "worker set".
#[test]
fn test_model_not_ready_message_hides_internals() {
    let msg = model_not_ready_message("my-model").to_lowercase();
    for leak in [
        "prefill",
        "decode",
        "encode",
        "worker",
        "namespace",
        "needs",
    ] {
        assert!(
            !msg.contains(leak),
            "not-ready message leaks internal term `{leak}`: {msg}"
        );
    }
    // Still names the model and signals retryability.
    assert!(model_not_ready_message("my-model").contains("my-model"));
    assert!(msg.contains("retry"));
}

/// The dispatch-time backstop (`from_model_error` on `ModelUnavailable`) and
/// the up-front readiness gate must speak with one voice: identical 503 body
/// for the same "registered but not servable" condition, regardless of which
/// role (prefill vs decode) is the missing one.
#[test]
fn test_unavailable_paths_share_one_message() {
    let backstop = ErrorMessage::from_model_error(&ModelManagerError::ModelUnavailable(
        "my-model".to_string(),
    ));
    assert_eq!(backstop.0, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(backstop.1.message, model_not_ready_message("my-model"));

    // The gate constructs its body from the same canonical helper, so the
    // two paths cannot drift apart.
    let gate = ErrorMessage::service_unavailable_with_body(model_not_ready_message("my-model"));
    assert_eq!(gate.1.message, backstop.1.message);
}

#[test]
fn test_extract_error_type_from_response_internal() {
    let response = ErrorMessage::internal_server_error("Something went wrong");
    assert_eq!(
        extract_error_type_from_response(&response),
        ErrorType::Internal
    );
}

/// `internal_server_error` and `internal_server_error_with_details` set
/// `error_type`/`metric_error_type` directly, the same as
/// `_service_unavailable` does for 503. If they instead derived those
/// from `map_error_code_to_error_type(StatusCode::INTERNAL_SERVER_ERROR)`,
/// an operator who set `DYN_HTTP_OVERLOAD_STATUS_CODE=500` would see every
/// genuine internal error reported and counted as "Overloaded", though it
/// has nothing to do with load shedding.
#[test]
fn test_internal_server_error_ignores_configured_overload() {
    let plain = ErrorMessage::internal_server_error("boom");
    assert_eq!(plain.1.error_type, "Internal Server Error");
    assert_eq!(plain.1.metric_error_type, Some(ErrorType::Internal));

    let with_details = ErrorMessage::internal_server_error_with_details("boom", "cause");
    assert_eq!(with_details.1.error_type, "Internal Server Error");
    assert_eq!(with_details.1.metric_error_type, Some(ErrorType::Internal));

    let sanitized = ErrorMessage::sanitized_with_details(SanitizedError::Internal, "cause");
    assert_eq!(sanitized.1.error_type, "Internal Server Error");
    assert_eq!(sanitized.1.metric_error_type, Some(ErrorType::Internal));
}

#[test]
fn test_extract_error_type_from_response_not_implemented() {
    let response = ErrorMessage::not_implemented_error("Feature not available");
    assert_eq!(
        extract_error_type_from_response(&response),
        ErrorType::NotImplemented
    );
}

#[test]
fn unsupported_content_responses_conversion_errors_keep_legacy_metric() {
    let response = responses_conversion_error_response(
        ResponsesConversionError::UnsupportedContent("feature not available".to_string()).into(),
    );

    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(response.1.error_type, "Bad Request");
    assert_eq!(
        extract_error_type_from_response(&response),
        ErrorType::NotImplemented
    );
}

#[test]
fn untyped_responses_conversion_errors_remain_internal() {
    let response = responses_conversion_error_response(anyhow::anyhow!(
        "internal response conversion details"
    ));

    assert_eq!(response.0, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(response.1.message, "Failed to convert responses request");
    assert_eq!(
        extract_error_type_from_response(&response),
        ErrorType::Internal
    );
}

#[test]
fn invalid_responses_conversion_errors_are_client_errors() {
    let response = responses_conversion_error_response(
        ResponsesConversionError::InvalidArgument("ambiguous tools".to_string()).into(),
    );

    assert_eq!(response.0, StatusCode::BAD_REQUEST);
    assert_eq!(
        extract_error_type_from_response(&response),
        ErrorType::Validation
    );
}

// ── streaming dispatch tests ──────────────────────────────────────

use std::collections::{HashMap, HashSet};

use dynamo_protocols::types::{
    ChatChoiceStream, ChatCompletionMessageToolCallChunk, ChatCompletionStreamResponseDelta,
    ChatCompletionStreamResponseDeltaFunctionCall, CreateChatCompletionStreamResponse,
    FinishReason, FunctionCallStream, FunctionType, Role,
};
use dynamo_runtime::protocols::annotated::Annotated;

/// Extract the JSON data payload from an SSE Event's Debug output.
///
/// `axum::response::sse::Event` doesn't expose its fields publicly and doesn't
/// implement `Display` (the wire format is only produced during response
/// serialization). The `Debug` representation includes the event name and data
/// string, so we parse it here.
///
/// WARNING: Coupled to axum's internal Debug format for `Event`. If an axum
/// upgrade changes the Debug output, these tests will break. Preferred over
/// spinning up an actual SSE stream for unit test simplicity.
fn extract_sse_data_json(event: &axum::response::sse::Event) -> serde_json::Value {
    // The Event Debug format is:
    //   Event { buffer: b"event: <name>\ndata: <json>\n", flags: ... }
    // We extract the JSON after "data: " and unescape the byte-string encoding.
    let debug = format!("{:?}", event);

    let data_marker = "data: ";
    let after_data = debug
        .find(data_marker)
        .map(|p| p + data_marker.len())
        .expect("no 'data: ' in Event debug output");

    let rest = &debug[after_data..];
    let json_start = rest.find('{').expect("no JSON object after data:");

    let mut depth = 0i32;
    let mut json_end = 0;
    for (i, b) in rest[json_start..].bytes().enumerate() {
        match b {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    json_end = json_start + i + 1;
                    break;
                }
            }
            _ => {}
        }
    }

    let raw = &rest[json_start..json_end];

    // Unescape byte-string Debug format:
    // \\\\\" -> PLACEHOLDER (nested escaped quotes in JSON string values)
    // \\\"   -> "           (structural quotes)
    // Then restore: PLACEHOLDER -> \"
    let s = raw
        .replace("\\\\\\\"", "\x00NESTED\x00")
        .replace("\\\"", "\"")
        .replace("\x00NESTED\x00", "\\\"");

    // Handle \\xHH byte sequences (non-ASCII in Debug byte-string format)
    let mut result = Vec::new();
    let sbytes = s.as_bytes();
    let mut idx = 0;
    while idx < sbytes.len() {
        if idx + 3 < sbytes.len()
            && sbytes[idx] == b'\\'
            && sbytes[idx + 1] == b'x'
            && let Ok(v) = u8::from_str_radix(
                std::str::from_utf8(&sbytes[idx + 2..idx + 4]).unwrap_or(""),
                16,
            )
        {
            result.push(v);
            idx += 4;
            continue;
        }
        result.push(sbytes[idx]);
        idx += 1;
    }

    let final_str = String::from_utf8_lossy(&result);
    serde_json::from_str(&final_str).unwrap_or_else(|e| {
        panic!(
            "failed to parse JSON from Event: {e}\nraw: {raw}\nunescaped: {s}\nfinal: {final_str}"
        )
    })
}

/// Assert that an SSE Event has the expected event type name.
/// Uses "event: <name>\n" pattern to avoid substring false-matches.
fn assert_event_type(event: &axum::response::sse::Event, expected: &str) {
    let debug = format!("{:?}", event);
    let pattern = format!("event: {expected}\\n");
    assert!(
        debug.contains(&pattern),
        "expected event type '{expected}' not found in: {debug}"
    );
}

/// Build a minimal Annotated<Response> with the given choices.
fn make_stream_response(
    choices: Vec<ChatChoiceStream>,
) -> Annotated<NvCreateChatCompletionStreamResponse> {
    let response = NvCreateChatCompletionStreamResponse {
        message_boundary: None,
        inner: CreateChatCompletionStreamResponse {
            id: "test-id".to_string(),
            choices,
            created: 0,
            model: "test-model".to_string(),
            system_fingerprint: None,
            object: "chat.completion.chunk".to_string(),
            usage: None,
            service_tier: None,
        },
        nvext: None,
        prompt_logprobs: None,
        llm_metrics: None,
        tool_call_completion: Vec::new(),
        model_eos: Vec::new(),
    };
    Annotated {
        id: Some("test-id".to_string()),
        data: Some(response),
        event: None,
        comment: None,
        error: None,
    }
}

fn collect_tool_dispatch_events(
    response: &Annotated<NvCreateChatCompletionStreamResponse>,
    assemblies: &mut ToolCallAssemblies,
) -> Vec<Result<Event, axum::Error>> {
    let mut events = Vec::new();
    streaming_tool_dispatch_events(response, assemblies, &mut events);
    events
}

/// Build a tool-call delta chunk at an explicit inner tool-call index.
fn tool_call_chunk(
    tool_call_index: u32,
    id: Option<&str>,
    name: Option<&str>,
    arguments: Option<&str>,
) -> ChatCompletionMessageToolCallChunk {
    ChatCompletionMessageToolCallChunk {
        index: tool_call_index,
        id: id.map(|s| s.to_string()),
        r#type: Some(FunctionType::Function),
        function: Some(FunctionCallStream {
            name: name.map(|s| s.to_string()),
            arguments: arguments.map(|s| s.to_string()),
        }),
        custom: None,
    }
}

fn make_choice_with_tool_calls(
    index: u32,
    tool_calls: Vec<ChatCompletionMessageToolCallChunk>,
    finish: Option<FinishReason>,
) -> ChatChoiceStream {
    #[allow(deprecated)]
    ChatChoiceStream {
        token_ids: None,
        index,
        delta: ChatCompletionStreamResponseDelta {
            content: None,
            function_call: None,
            tool_calls: if tool_calls.is_empty() {
                None
            } else {
                Some(tool_calls)
            },
            role: None,
            refusal: None,
            reasoning_content: None,
        },
        finish_reason: finish,
        logprobs: None,
    }
}

fn make_finish_choice(index: u32, finish: FinishReason) -> ChatChoiceStream {
    make_choice_with_tool_calls(index, vec![], Some(finish))
}

fn drive_to_tool_calls_finish(
    choices: Vec<ChatChoiceStream>,
    finish_choice_index: u32,
) -> Vec<Result<Event, axum::Error>> {
    let mut assemblies = ToolCallAssemblies::new();
    let mut events = collect_tool_dispatch_events(&make_stream_response(choices), &mut assemblies);
    let terminator = make_stream_response(vec![make_finish_choice(
        finish_choice_index,
        FinishReason::ToolCalls,
    )]);
    events.extend(collect_tool_dispatch_events(&terminator, &mut assemblies));
    events
}

fn collect_reasoning_dispatch_events(
    response: &Annotated<NvCreateChatCompletionStreamResponse>,
    buffers: &mut HashMap<u32, String>,
) -> Vec<Result<Event, axum::Error>> {
    let mut events = Vec::new();
    accumulate_reasoning_dispatch(response, buffers, &mut events);
    events
}

fn make_choice_with_reasoning(
    index: u32,
    reasoning: Option<&str>,
    finish: Option<FinishReason>,
) -> ChatChoiceStream {
    #[allow(deprecated)]
    ChatChoiceStream {
        token_ids: None,
        index,
        delta: ChatCompletionStreamResponseDelta {
            content: None,
            function_call: None,
            tool_calls: None,
            role: None,
            refusal: None,
            reasoning_content: reasoning.map(|s| s.to_string()),
        },
        finish_reason: finish,
        logprobs: None,
    }
}

/// `tool_call_index` is explicit so that two calls in one choice, and a
/// call filtered out by `parallel_tool_calls=false`, are both expressible.
fn make_choice_with_tool_call(
    index: u32,
    tool_call_index: u32,
    id: Option<&str>,
    name: Option<&str>,
    arguments: Option<&str>,
) -> ChatChoiceStream {
    make_choice_with_tool_calls(
        index,
        vec![tool_call_chunk(tool_call_index, id, name, arguments)],
        None,
    )
}

// ── streaming_tool_dispatch_events tests ──

#[test]
fn test_tool_dispatch_emits_event_for_complete_tool_call() {
    let response = make_stream_response(vec![make_choice_with_tool_call(
        0,
        0,
        Some("call_123"),
        Some("get_weather"),
        Some(r#"{"city":"Paris"}"#),
    )]);

    let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
    assert_eq!(events.len(), 1);

    let event = events[0].as_ref().unwrap();
    assert_event_type(event, "tool_call_dispatch");
    let json = extract_sse_data_json(event);
    assert_eq!(json["choice_index"], 0);
    assert_eq!(json["tool_call"]["id"], "call_123");
    assert_eq!(json["tool_call"]["function"]["name"], "get_weather");
    assert_eq!(
        json["tool_call"]["function"]["arguments"],
        r#"{"city":"Paris"}"#
    );
}

#[test]
fn test_tool_dispatch_skips_incomplete_tool_call_no_id() {
    let response = make_stream_response(vec![make_choice_with_tool_call(
        0,
        0,
        None, // no id
        Some("get_weather"),
        Some(r#"{"city":"Paris"}"#),
    )]);

    let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
    assert!(events.is_empty(), "should not dispatch without id");
}

#[test]
fn test_tool_dispatch_skips_incomplete_tool_call_no_name() {
    let response = make_stream_response(vec![make_choice_with_tool_call(
        0,
        0,
        Some("call_123"),
        None, // no name
        Some(r#"{"city":"Paris"}"#),
    )]);

    let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
    assert!(events.is_empty(), "should not dispatch without name");
}

#[test]
fn test_tool_dispatch_skips_incomplete_tool_call_no_arguments() {
    let response = make_stream_response(vec![make_choice_with_tool_call(
        0,
        0,
        Some("call_123"),
        Some("get_weather"),
        None, // no arguments
    )]);

    let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
    assert!(events.is_empty(), "should not dispatch without arguments");
}

#[test]
fn test_tool_dispatch_multiple_tool_calls() {
    let tc1 = ChatCompletionMessageToolCallChunk {
        custom: None,
        index: 0,
        id: Some("call_1".to_string()),
        r#type: Some(FunctionType::Function),
        function: Some(FunctionCallStream {
            name: Some("get_weather".to_string()),
            arguments: Some(r#"{"city":"Paris"}"#.to_string()),
        }),
    };
    let tc2 = ChatCompletionMessageToolCallChunk {
        custom: None,
        index: 1,
        id: Some("call_2".to_string()),
        r#type: Some(FunctionType::Function),
        function: Some(FunctionCallStream {
            name: Some("get_time".to_string()),
            arguments: Some(r#"{"tz":"UTC"}"#.to_string()),
        }),
    };
    #[allow(deprecated)]
    let choice = ChatChoiceStream {
        token_ids: None,
        index: 0,
        delta: ChatCompletionStreamResponseDelta {
            content: None,
            function_call: None,
            tool_calls: Some(vec![tc1, tc2]),
            role: None,
            refusal: None,
            reasoning_content: None,
        },
        finish_reason: None,
        logprobs: None,
    };

    let response = make_stream_response(vec![choice]);
    let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
    assert_eq!(events.len(), 2, "should dispatch both tool calls");

    // Verify each dispatched event has the correct tool call data
    let json0 = extract_sse_data_json(events[0].as_ref().unwrap());
    assert_eq!(json0["tool_call"]["id"], "call_1");
    assert_eq!(json0["tool_call"]["function"]["name"], "get_weather");

    let json1 = extract_sse_data_json(events[1].as_ref().unwrap());
    assert_eq!(json1["tool_call"]["id"], "call_2");
    assert_eq!(json1["tool_call"]["function"]["name"], "get_time");
}

#[test]
fn test_tool_dispatch_no_data() {
    let response: Annotated<NvCreateChatCompletionStreamResponse> = Annotated {
        id: Some("test".to_string()),
        data: None,
        event: None,
        comment: None,
        error: None,
    };
    let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
    assert!(events.is_empty());
}

#[test]
fn test_tool_dispatch_empty_choices() {
    let response = make_stream_response(vec![]);
    let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
    assert!(events.is_empty());
}

#[test]
fn test_tool_dispatch_mixed_complete_and_incomplete() {
    // One complete tool call and one incomplete (missing arguments = streaming delta).
    // Only the complete one should dispatch.
    let complete = ChatCompletionMessageToolCallChunk {
        custom: None,
        index: 0,
        id: Some("call_complete".to_string()),
        r#type: Some(FunctionType::Function),
        function: Some(FunctionCallStream {
            name: Some("get_weather".to_string()),
            arguments: Some(r#"{"city":"Paris"}"#.to_string()),
        }),
    };
    let incomplete = ChatCompletionMessageToolCallChunk {
        custom: None,
        index: 1,
        id: Some("call_partial".to_string()),
        r#type: Some(FunctionType::Function),
        function: Some(FunctionCallStream {
            name: Some("search".to_string()),
            arguments: None, // still streaming
        }),
    };
    #[allow(deprecated)]
    let choice = ChatChoiceStream {
        token_ids: None,
        index: 0,
        delta: ChatCompletionStreamResponseDelta {
            content: None,
            function_call: None,
            tool_calls: Some(vec![complete, incomplete]),
            role: None,
            refusal: None,
            reasoning_content: None,
        },
        finish_reason: None,
        logprobs: None,
    };

    let response = make_stream_response(vec![choice]);
    let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
    assert_eq!(
        events.len(),
        1,
        "only the complete tool call should dispatch"
    );

    let json = extract_sse_data_json(events[0].as_ref().unwrap());
    assert_eq!(json["tool_call"]["id"], "call_complete");
}

#[test]
fn test_tool_dispatch_function_none() {
    // Tool call chunk with function: None — should not dispatch and should not panic.
    let tool_call = ChatCompletionMessageToolCallChunk {
        custom: None,
        index: 0,
        id: Some("call_999".to_string()),
        r#type: Some(FunctionType::Function),
        function: None,
    };
    #[allow(deprecated)]
    let choice = ChatChoiceStream {
        token_ids: None,
        index: 0,
        delta: ChatCompletionStreamResponseDelta {
            content: None,
            function_call: None,
            tool_calls: Some(vec![tool_call]),
            role: None,
            refusal: None,
            reasoning_content: None,
        },
        finish_reason: None,
        logprobs: None,
    };

    let response = make_stream_response(vec![choice]);
    let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
    assert!(events.is_empty(), "function: None should not dispatch");
}

#[test]
fn test_tool_dispatch_empty_arguments_dispatch_at_terminal_pass() {
    // `Some("")` is ambiguous mid-stream, so the parameterless-tool
    // compatibility resolves at `finish_reason: "tool_calls"`.
    let events = drive_to_tool_calls_finish(
        vec![make_choice_with_tool_call(
            0,
            0,
            Some("call_empty"),
            Some("no_params_tool"),
            Some(""),
        )],
        0,
    );
    assert_eq!(
        events.len(),
        1,
        "empty arguments dispatch exactly once, at the terminal pass"
    );

    let json = extract_sse_data_json(events[0].as_ref().unwrap());
    assert_eq!(json["tool_call"]["id"], "call_empty");
    assert_eq!(json["tool_call"]["function"]["name"], "no_params_tool");
    assert_eq!(json["tool_call"]["function"]["arguments"], "");
}

#[test]
fn test_tool_dispatch_n_greater_than_1_includes_choice_index() {
    // Regression test for #12676: with n > 1, identical tool-call ids from different
    // choices must each dispatch with their own choice_index.
    let choice_0 = make_choice_with_tool_call(
        0,
        0,
        Some("call_1"),
        Some("get_weather"),
        Some(r#"{"city":"Paris"}"#),
    );
    let choice_1 = make_choice_with_tool_call(
        1,
        0,
        Some("call_1"),
        Some("get_time"),
        Some(r#"{"tz":"UTC"}"#),
    );

    let response = make_stream_response(vec![choice_0, choice_1]);
    let events = collect_tool_dispatch_events(&response, &mut ToolCallAssemblies::new());
    assert_eq!(events.len(), 2, "should dispatch from both choices");

    let json0 = extract_sse_data_json(events[0].as_ref().unwrap());
    assert_eq!(json0["choice_index"], 0);
    assert_eq!(json0["tool_call"]["id"], "call_1");

    let json1 = extract_sse_data_json(events[1].as_ref().unwrap());
    assert_eq!(json1["choice_index"], 1);
    assert_eq!(json1["tool_call"]["id"], "call_1");
}

#[test]
fn test_tool_dispatch_dedup_skips_already_dispatched_id() {
    // Simulate a backend that sends the same complete tool call in two consecutive chunks.
    // The per-key `Emitted` tombstone prevents the second dispatch.
    let response = make_stream_response(vec![make_choice_with_tool_call(
        0,
        0,
        Some("call_dup"),
        Some("get_weather"),
        Some(r#"{"city":"Paris"}"#),
    )]);

    let mut assemblies = ToolCallAssemblies::new();

    // First call — should dispatch
    let events = collect_tool_dispatch_events(&response, &mut assemblies);
    assert_eq!(events.len(), 1);

    // Second call with same response — should be deduped
    let events = collect_tool_dispatch_events(&response, &mut assemblies);
    assert!(events.is_empty(), "duplicate id should not dispatch twice");
}

/// Read the assembled arguments for a key directly, so quoted-brace
/// payloads never go through `extract_sse_data_json`'s brace-only,
/// string-unaware scan.
fn assembled_arguments(assemblies: &ToolCallAssemblies, key: (u32, u32)) -> Option<String> {
    assemblies
        .get(&key)
        .and_then(|e| e.accumulated.function.as_ref())
        .and_then(|f| f.arguments.clone())
}

/// Feed a sequence of deltas for choice 0 / inner index 0, where each entry
/// is `(id, name, arguments)`, and return the events plus the final state.
fn feed_fragments(
    fragments: &[(Option<&str>, Option<&str>, Option<&str>)],
) -> (Vec<Result<Event, axum::Error>>, ToolCallAssemblies) {
    let mut assemblies = ToolCallAssemblies::new();
    let mut events = Vec::new();
    for (id, name, args) in fragments {
        let response =
            make_stream_response(vec![make_choice_with_tool_call(0, 0, *id, *name, *args)]);
        events.extend(collect_tool_dispatch_events(&response, &mut assemblies));
    }
    (events, assemblies)
}

#[test]
fn test_13972_identity_opener_then_argument_fragments() {
    let (events, assemblies) = feed_fragments(&[
        (Some("call_1"), Some("create_file"), None),
        (None, None, Some(r#"{"path":"/a/very"#)),
        (None, None, Some(r#"/long/file"}"#)),
    ]);
    assert_eq!(
        events.len(),
        1,
        "exactly one dispatch, on the fragment that closes the JSON"
    );

    let json = extract_sse_data_json(events[0].as_ref().unwrap());
    assert_eq!(json["choice_index"], 0);
    assert_eq!(json["tool_call"]["index"], 0);
    assert_eq!(json["tool_call"]["id"], "call_1");
    assert_eq!(json["tool_call"]["type"], "function");
    assert_eq!(json["tool_call"]["function"]["name"], "create_file");
    assert_eq!(
        assembled_arguments(&assemblies, (0, 0)).as_deref(),
        Some(r#"{"path":"/a/very/long/file"}"#)
    );
}

#[test]
fn test_13972_truncated_prefix_never_dispatches() {
    let (events, _) = feed_fragments(&[(
        Some("call_1"),
        Some("create_file"),
        Some(r#"{"path":"/a/very"#),
    )]);
    assert!(
        events.is_empty(),
        "a truncated argument prefix must not dispatch"
    );
}

#[test]
fn test_13972_empty_opener_then_fragments_does_not_dispatch_early() {
    let (events, assemblies) = feed_fragments(&[
        (Some("call_1"), Some("search"), Some("")),
        (None, None, Some(r#"{"q":"#)),
    ]);
    assert!(
        events.is_empty(),
        "the empty opener must not dispatch, and the prefix is incomplete"
    );
    assert_eq!(
        assembled_arguments(&assemblies, (0, 0)).as_deref(),
        Some(r#"{"q":"#)
    );
}

#[test]
fn test_13972_identity_after_arguments_still_assembles() {
    let (events, _) = feed_fragments(&[
        (None, None, Some(r#"{"a":1}"#)),
        (Some("call_1"), None, None),
        (None, Some("calculator"), None),
    ]);
    assert_eq!(
        events.len(),
        1,
        "arguments may precede identity; dispatch waits for both"
    );
    let json = extract_sse_data_json(events[0].as_ref().unwrap());
    assert_eq!(json["tool_call"]["id"], "call_1");
    assert_eq!(json["tool_call"]["function"]["name"], "calculator");
    assert_eq!(json["tool_call"]["function"]["arguments"], r#"{"a":1}"#);
}

#[test]
fn test_13972_invalid_whitespace_before_identity_never_dispatches() {
    let (events, assemblies) = feed_fragments(&[
        (None, None, Some("{}")),
        (None, None, Some("\u{c}")),
        (Some("call_1"), Some("calculator"), None),
    ]);
    assert!(events.is_empty());
    assert_eq!(assemblies[&(0, 0)].state, AssemblyState::Invalid);
}

// A magnitude `f64` cannot hold is still valid JSON syntax. Confirmation
// is a syntax check, so such a call dispatches; deserializing into
// `serde_json::Value` would reject it as `number out of range` and drop a
// call the model legitimately made.
#[test]
fn test_13972_out_of_range_exponent_dispatches() {
    let (early, _) = feed_fragments(&[(Some("call_1"), Some("f"), Some(r#"{"a":1e400}"#))]);
    assert_eq!(
        early.len(),
        1,
        "an out-of-range exponent is syntactically valid and must dispatch early"
    );
    let json = extract_sse_data_json(early[0].as_ref().unwrap());
    assert_eq!(
        json["tool_call"]["function"]["arguments"], r#"{"a":1e400}"#,
        "the argument string is forwarded verbatim, not renormalized"
    );

    // The terminal pass confirms independently when the scanner never
    // reached a candidate boundary, so it needs the same syntax-only rule.
    let terminal = drive_to_tool_calls_finish(
        vec![make_choice_with_tool_call(
            0,
            0,
            Some("call_2"),
            Some("f"),
            Some("-1e400"),
        )],
        0,
    );
    assert_eq!(
        terminal.len(),
        1,
        "a top-level out-of-range scalar resolves at the terminal pass"
    );
}

#[test]
fn test_13972_conflicting_identity_fails_closed() {
    let (events, _) = feed_fragments(&[
        (Some("call_1"), Some("calculator"), Some(r#"{"a":"#)),
        (Some("call_2"), None, None),
        (None, None, Some("1}")),
    ]);
    assert!(
        events.is_empty(),
        "a conflicting id must fail closed, not dispatch on either identity"
    );
}

// Quoted braces, escaped quotes, and a split backslash must not create a
// false boundary. Asserted on typed state.
#[test]
fn test_13972_quoted_and_escaped_braces_do_not_close_early() {
    let (events, assemblies) = feed_fragments(&[
        (Some("call_1"), Some("write"), Some(r#"{"body":"a } b \"#)),
        (None, None, Some(r#""quoted\" }"#)),
        (None, None, Some(r#""}"#)),
    ]);
    assert_eq!(events.len(), 1, "only the real closing brace completes");
    assert_eq!(
        assembled_arguments(&assemblies, (0, 0)).as_deref(),
        Some(r#"{"body":"a } b \"quoted\" }"}"#)
    );
}

#[test]
fn test_13972_nested_and_array_roots_complete() {
    let (nested, _) = feed_fragments(&[
        (Some("call_1"), Some("f"), Some(r#"{"a":{"b":[1,2]"#)),
        (None, None, Some("}}")),
    ]);
    assert_eq!(nested.len(), 1, "nested mixed containers complete");

    let (array, _) = feed_fragments(&[
        (Some("call_2"), Some("g"), Some("[1, {\"a\": 2}")),
        (None, None, Some("]")),
    ]);
    assert_eq!(array.len(), 1, "a top-level array is self-delimiting");
}

#[test]
fn test_13972_trailing_junk_never_dispatches() {
    let (events, _) = feed_fragments(&[(Some("call_1"), Some("f"), Some("{}junk"))]);
    assert!(
        events.is_empty(),
        "the whole fragment is consumed before a candidate is declared"
    );
}

// `}{\"x\":1}` read as complete under #6845's depth-clamping scanner; it
// must be a permanent non-dispatch.
#[test]
fn test_13972_mismatched_containers_never_dispatch() {
    let (early, _) = feed_fragments(&[(Some("call_1"), Some("f"), Some(r#"}{"x":1}"#))]);
    assert!(early.is_empty(), "a leading close must not dispatch");

    // Not even the terminal pass rescues it.
    let terminal = drive_to_tool_calls_finish(
        vec![make_choice_with_tool_call(
            0,
            0,
            Some("call_1"),
            Some("f"),
            Some(r#"}{"x":1}"#),
        )],
        0,
    );
    assert!(
        terminal.is_empty(),
        "a structurally invalid call stays a non-dispatch through the terminal pass"
    );
}

#[test]
fn test_13972_leading_junk_never_dispatches() {
    let (events, _) = feed_fragments(&[(Some("call_1"), Some("f"), Some(r#"junk{"a":1}"#))]);
    assert!(events.is_empty(), "leading junk must not dispatch");
}

#[test]
fn test_13972_canonical_empty_object_dispatches_early() {
    let (events, _) = feed_fragments(&[(Some("call_1"), Some("no_params"), Some("{}"))]);
    assert_eq!(
        events.len(),
        1,
        "an empty JSON object is a complete root value"
    );
}

#[test]
fn test_13972_interleaved_inner_indexes_complete_out_of_order() {
    let mut assemblies = ToolCallAssemblies::new();
    let mut events = Vec::new();

    let opener = make_stream_response(vec![make_choice_with_tool_calls(
        0,
        vec![
            tool_call_chunk(0, Some("call_0"), Some("slow"), Some(r#"{"a":"#)),
            tool_call_chunk(1, Some("call_1"), Some("fast"), Some(r#"{"b":"#)),
        ],
        None,
    )]);
    events.extend(collect_tool_dispatch_events(&opener, &mut assemblies));
    assert!(events.is_empty(), "neither call is complete yet");

    let close_1 = make_stream_response(vec![make_choice_with_tool_calls(
        0,
        vec![tool_call_chunk(1, None, None, Some("2}"))],
        None,
    )]);
    events.extend(collect_tool_dispatch_events(&close_1, &mut assemblies));
    assert_eq!(events.len(), 1);
    assert_eq!(
        extract_sse_data_json(events[0].as_ref().unwrap())["tool_call"]["id"],
        "call_1"
    );

    let close_0 = make_stream_response(vec![make_choice_with_tool_calls(
        0,
        vec![tool_call_chunk(0, None, None, Some("1}"))],
        None,
    )]);
    events.extend(collect_tool_dispatch_events(&close_0, &mut assemblies));
    assert_eq!(events.len(), 2);
    let second = extract_sse_data_json(events[1].as_ref().unwrap());
    assert_eq!(second["tool_call"]["id"], "call_0");
    assert_eq!(second["tool_call"]["index"], 0);
    assert_eq!(second["tool_call"]["function"]["arguments"], r#"{"a":1}"#);
}

#[test]
fn test_13972_same_id_and_inner_index_across_choices_do_not_collide() {
    let mut assemblies = ToolCallAssemblies::new();
    let mut events = Vec::new();

    let opener = make_stream_response(vec![
        make_choice_with_tool_call(0, 0, Some("call_1"), Some("f"), Some(r#"{"choice":"#)),
        make_choice_with_tool_call(1, 0, Some("call_1"), Some("f"), Some(r#"{"choice":"#)),
    ]);
    events.extend(collect_tool_dispatch_events(&opener, &mut assemblies));
    assert!(events.is_empty());

    let closer = make_stream_response(vec![
        make_choice_with_tool_call(0, 0, None, None, Some("0}")),
        make_choice_with_tool_call(1, 0, None, None, Some("1}")),
    ]);
    events.extend(collect_tool_dispatch_events(&closer, &mut assemblies));
    assert_eq!(events.len(), 2, "each choice dispatches independently");

    let json0 = extract_sse_data_json(events[0].as_ref().unwrap());
    assert_eq!(json0["choice_index"], 0);
    assert_eq!(
        json0["tool_call"]["function"]["arguments"],
        r#"{"choice":0}"#
    );
    let json1 = extract_sse_data_json(events[1].as_ref().unwrap());
    assert_eq!(json1["choice_index"], 1);
    assert_eq!(
        json1["tool_call"]["function"]["arguments"],
        r#"{"choice":1}"#
    );
}

#[test]
fn test_13972_terminal_pass_outcomes() {
    // Valid JSON that only closes on the terminating chunk is not lost.
    let mut assemblies = ToolCallAssemblies::new();
    let open = make_stream_response(vec![make_choice_with_tool_call(
        0,
        0,
        Some("call_1"),
        Some("f"),
        Some(r#"{"a":"#),
    )]);
    assert!(collect_tool_dispatch_events(&open, &mut assemblies).is_empty());
    let close = make_stream_response(vec![make_choice_with_tool_calls(
        0,
        vec![tool_call_chunk(0, None, None, Some("1}"))],
        Some(FinishReason::ToolCalls),
    )]);
    assert_eq!(
        collect_tool_dispatch_events(&close, &mut assemblies).len(),
        1,
        "closing on the terminal chunk dispatches exactly once"
    );

    // Absent arguments dispatch under the parameterless compatibility rule.
    let absent = drive_to_tool_calls_finish(
        vec![make_choice_with_tool_call(
            0,
            0,
            Some("call_1"),
            Some("no_params"),
            None,
        )],
        0,
    );
    assert_eq!(absent.len(), 1, "absent arguments dispatch at the terminal");

    // A producer may report a tool-call turn as `Stop`; a parameterless
    // call never closes a JSON root, so it depends on the terminal pass.
    let mut assemblies = ToolCallAssemblies::new();
    let open = make_stream_response(vec![make_choice_with_tool_call(
        0,
        0,
        Some("call_1"),
        Some("no_params"),
        None,
    )]);
    assert!(collect_tool_dispatch_events(&open, &mut assemblies).is_empty());
    let stop = make_stream_response(vec![make_finish_choice(0, FinishReason::Stop)]);
    assert_eq!(
        collect_tool_dispatch_events(&stop, &mut assemblies).len(),
        1,
        "a parameterless call dispatches on a `Stop` finish"
    );

    // `Stop` stays fail-closed for arguments that never became valid JSON.
    let mut assemblies = ToolCallAssemblies::new();
    let open = make_stream_response(vec![make_choice_with_tool_call(
        0,
        0,
        Some("call_1"),
        Some("f"),
        Some(r#"{"a":"#),
    )]);
    assert!(collect_tool_dispatch_events(&open, &mut assemblies).is_empty());
    let stop = make_stream_response(vec![make_finish_choice(0, FinishReason::Stop)]);
    assert!(
        collect_tool_dispatch_events(&stop, &mut assemblies).is_empty(),
        "truncated arguments must not dispatch on a `Stop` finish either"
    );

    let invalid = drive_to_tool_calls_finish(
        vec![make_choice_with_tool_call(
            0,
            0,
            Some("call_1"),
            Some("f"),
            Some(r#"{"a":"#),
        )],
        0,
    );
    assert!(
        invalid.is_empty(),
        "truncated arguments must not dispatch at the terminal pass"
    );

    // `finish_reason: "length"` clears without emitting.
    let mut assemblies = ToolCallAssemblies::new();
    let open = make_stream_response(vec![make_choice_with_tool_call(
        0,
        0,
        Some("call_1"),
        Some("f"),
        Some(r#"{"a":"#),
    )]);
    assert!(collect_tool_dispatch_events(&open, &mut assemblies).is_empty());
    let truncated = make_stream_response(vec![make_finish_choice(0, FinishReason::Length)]);
    assert!(
        collect_tool_dispatch_events(&truncated, &mut assemblies).is_empty(),
        "a truncated stream must not dispatch"
    );
}

// Ordering is a property of the handler loop rather than of assembly, so it
// is covered over real SSE frames in `tests/streaming_tool_dispatch_http.rs`.

fn scan_all(fragments: &[&str]) -> ScanOutcome {
    let mut scanner = JsonStructureScanner::default();
    let mut last = ScanOutcome::Incomplete;
    for fragment in fragments {
        last = scanner.consume(fragment);
    }
    last
}

#[test]
fn test_json_scanner_boundaries() {
    assert_eq!(scan_all(&[r#"{"a":1}"#]), ScanOutcome::RootClosed);
    assert_eq!(scan_all(&["[", "1,2", "]"]), ScanOutcome::RootClosed);
    assert_eq!(scan_all(&[r#"{"a":"}"#, r#"" }"#]), ScanOutcome::RootClosed);
    // Backslash split across fragments: the `"` that follows is escaped.
    assert_eq!(
        scan_all(&[r#"{"a":"x\"#, r#""y"}"#]),
        ScanOutcome::RootClosed
    );
    assert_eq!(scan_all(&[r#"{"a":1"#]), ScanOutcome::Incomplete);
    assert_eq!(scan_all(&["{}junk"]), ScanOutcome::Malformed);
    assert_eq!(scan_all(&[r#"}{"x":1}"#]), ScanOutcome::Malformed);
    assert_eq!(scan_all(&["{}", "{}"]), ScanOutcome::Malformed);
    // Trailing whitespace after the root is allowed.
    assert_eq!(scan_all(&["{}", "  \n"]), ScanOutcome::RootClosed);
    // A top-level scalar is never an early candidate.
    assert_eq!(scan_all(&["1"]), ScanOutcome::Incomplete);
    assert_eq!(scan_all(&["1", "2"]), ScanOutcome::Incomplete);
}

// ── accumulate_reasoning_dispatch tests ──

#[test]
fn test_reasoning_dispatch_accumulates_and_emits_once() {
    let mut buffers: HashMap<u32, String> = HashMap::new();

    // Chunk 1: reasoning token "Let me"
    let r1 = make_stream_response(vec![make_choice_with_reasoning(0, Some("Let me"), None)]);
    let events = collect_reasoning_dispatch_events(&r1, &mut buffers);
    assert!(
        events.is_empty(),
        "should not emit yet — still accumulating"
    );
    assert_eq!(buffers.get(&0).map(|s| s.as_str()), Some("Let me"));

    // Chunk 2: reasoning token " think"
    let r2 = make_stream_response(vec![make_choice_with_reasoning(0, Some(" think"), None)]);
    let events = collect_reasoning_dispatch_events(&r2, &mut buffers);
    assert!(
        events.is_empty(),
        "should not emit yet — still accumulating"
    );
    assert_eq!(buffers.get(&0).map(|s| s.as_str()), Some("Let me think"));

    // Chunk 3: reasoning ends (None), meaning normal content follows
    let r3 = make_stream_response(vec![make_choice_with_reasoning(0, None, None)]);
    let events = collect_reasoning_dispatch_events(&r3, &mut buffers);
    assert_eq!(events.len(), 1, "should emit single reasoning_dispatch");

    let event = events[0].as_ref().unwrap();
    assert_event_type(event, "reasoning_dispatch");
    let json = extract_sse_data_json(event);
    assert_eq!(json["reasoning_content"], "Let me think");
    assert_eq!(json["index"], 0);

    // Buffer for choice 0 should be cleared (removed or empty)
    assert!(
        buffers.get(&0).is_none_or(|s| s.is_empty()),
        "buffer should be cleared after emit"
    );
}

#[test]
fn test_reasoning_dispatch_flushes_on_finish_reason() {
    let mut buffers: HashMap<u32, String> = HashMap::new();

    // Chunk 1: reasoning token
    let r1 = make_stream_response(vec![make_choice_with_reasoning(
        0,
        Some("Thinking..."),
        None,
    )]);
    collect_reasoning_dispatch_events(&r1, &mut buffers);

    // Chunk 2: finish_reason=length while still in reasoning (max_tokens hit)
    let r2 = make_stream_response(vec![make_choice_with_reasoning(
        0,
        Some(" more"),
        Some(FinishReason::Length),
    )]);
    let events = collect_reasoning_dispatch_events(&r2, &mut buffers);
    assert_eq!(events.len(), 1, "should flush on finish_reason");

    let json = extract_sse_data_json(events[0].as_ref().unwrap());
    assert_eq!(json["reasoning_content"], "Thinking... more");
}

#[test]
fn test_reasoning_dispatch_flushes_on_stop() {
    let mut buffers: HashMap<u32, String> = HashMap::new();

    // Chunk 1: reasoning token
    let r1 = make_stream_response(vec![make_choice_with_reasoning(
        0,
        Some("Analysis complete"),
        None,
    )]);
    collect_reasoning_dispatch_events(&r1, &mut buffers);

    // Chunk 2: finish_reason=stop while still in reasoning
    let r2 = make_stream_response(vec![make_choice_with_reasoning(
        0,
        Some("."),
        Some(FinishReason::Stop),
    )]);
    let events = collect_reasoning_dispatch_events(&r2, &mut buffers);
    assert_eq!(events.len(), 1, "should flush on FinishReason::Stop");

    let json = extract_sse_data_json(events[0].as_ref().unwrap());
    assert_eq!(json["reasoning_content"], "Analysis complete.");
}

#[test]
fn test_reasoning_dispatch_no_reasoning_no_event() {
    let mut buffers: HashMap<u32, String> = HashMap::new();

    // Chunk with no reasoning content at all
    let r = make_stream_response(vec![make_choice_with_reasoning(0, None, None)]);
    let events = collect_reasoning_dispatch_events(&r, &mut buffers);
    assert!(events.is_empty(), "no reasoning content = no event");
}

#[test]
fn test_reasoning_dispatch_empty_string_not_accumulated() {
    let mut buffers: HashMap<u32, String> = HashMap::new();

    // Chunk with empty string reasoning (treated as no-reasoning)
    let r = make_stream_response(vec![make_choice_with_reasoning(0, Some(""), None)]);
    let events = collect_reasoning_dispatch_events(&r, &mut buffers);
    assert!(events.is_empty());
    assert!(
        buffers.get(&0).is_none_or(|s| s.is_empty()),
        "empty string should not accumulate"
    );
}

#[test]
fn test_reasoning_dispatch_no_data() {
    let mut buffers: HashMap<u32, String> = HashMap::new();
    let response: Annotated<NvCreateChatCompletionStreamResponse> = Annotated {
        id: Some("test".to_string()),
        data: None,
        event: None,
        comment: None,
        error: None,
    };
    let events = collect_reasoning_dispatch_events(&response, &mut buffers);
    assert!(events.is_empty());
}

#[test]
fn test_reasoning_dispatch_empty_choices() {
    let mut buffers: HashMap<u32, String> = HashMap::new();
    let response = make_stream_response(vec![]);
    let events = collect_reasoning_dispatch_events(&response, &mut buffers);
    assert!(events.is_empty());
}

#[test]
fn test_reasoning_dispatch_multi_choice_independent_buffers() {
    let mut buffers: HashMap<u32, String> = HashMap::new();

    // Both choices emit reasoning in same chunk
    let r1 = make_stream_response(vec![
        make_choice_with_reasoning(0, Some("Thinking A"), None),
        make_choice_with_reasoning(1, Some("Thinking B"), None),
    ]);
    let events = collect_reasoning_dispatch_events(&r1, &mut buffers);
    assert!(events.is_empty(), "both still accumulating");
    assert_eq!(buffers.get(&0).map(|s| s.as_str()), Some("Thinking A"));
    assert_eq!(buffers.get(&1).map(|s| s.as_str()), Some("Thinking B"));

    // Choice 0 stops reasoning, choice 1 continues
    let r2 = make_stream_response(vec![
        make_choice_with_reasoning(0, None, None),
        make_choice_with_reasoning(1, Some(" more"), None),
    ]);
    let events = collect_reasoning_dispatch_events(&r2, &mut buffers);
    assert_eq!(events.len(), 1, "only choice 0 should emit");
    let json = extract_sse_data_json(events[0].as_ref().unwrap());
    assert_eq!(json["reasoning_content"], "Thinking A");
    assert_eq!(json["index"], 0);

    // Choice 1 stops reasoning
    let r3 = make_stream_response(vec![make_choice_with_reasoning(1, None, None)]);
    let events = collect_reasoning_dispatch_events(&r3, &mut buffers);
    assert_eq!(events.len(), 1, "choice 1 should emit");
    let json = extract_sse_data_json(events[0].as_ref().unwrap());
    assert_eq!(json["reasoning_content"], "Thinking B more");
    assert_eq!(json["index"], 1);
}

#[test]
fn test_reasoning_dispatch_multiple_blocks() {
    // Reasoning -> emit -> more reasoning -> emit again.
    // Verifies that after the buffer is cleared, a new reasoning block
    // accumulates independently.
    let mut buffers: HashMap<u32, String> = HashMap::new();

    // First reasoning block
    let r1 = make_stream_response(vec![make_choice_with_reasoning(0, Some("First"), None)]);
    collect_reasoning_dispatch_events(&r1, &mut buffers);

    let r2 = make_stream_response(vec![make_choice_with_reasoning(0, None, None)]);
    let events = collect_reasoning_dispatch_events(&r2, &mut buffers);
    assert_eq!(events.len(), 1);
    let json = extract_sse_data_json(events[0].as_ref().unwrap());
    assert_eq!(json["reasoning_content"], "First");

    // Second reasoning block — buffer was cleared, should accumulate fresh
    let r3 = make_stream_response(vec![make_choice_with_reasoning(0, Some("Second"), None)]);
    collect_reasoning_dispatch_events(&r3, &mut buffers);

    let r4 = make_stream_response(vec![make_choice_with_reasoning(0, None, None)]);
    let events = collect_reasoning_dispatch_events(&r4, &mut buffers);
    assert_eq!(events.len(), 1);
    let json = extract_sse_data_json(events[0].as_ref().unwrap());
    assert_eq!(
        json["reasoning_content"], "Second",
        "second emit should only contain second block's content"
    );
}

#[test]
fn test_reasoning_dispatch_unicode() {
    // Verify that CJK characters and emoji survive the JSON roundtrip.
    let mut buffers: HashMap<u32, String> = HashMap::new();

    let r1 = make_stream_response(vec![make_choice_with_reasoning(
        0,
        Some("让我想想 🤔"),
        None,
    )]);
    collect_reasoning_dispatch_events(&r1, &mut buffers);

    let r2 = make_stream_response(vec![make_choice_with_reasoning(
        0,
        Some(" 分析完成 ✅"),
        None,
    )]);
    collect_reasoning_dispatch_events(&r2, &mut buffers);

    let r3 = make_stream_response(vec![make_choice_with_reasoning(0, None, None)]);
    let events = collect_reasoning_dispatch_events(&r3, &mut buffers);
    assert_eq!(events.len(), 1);

    let json = extract_sse_data_json(events[0].as_ref().unwrap());
    assert_eq!(json["reasoning_content"], "让我想想 🤔 分析完成 ✅");
}

/// Build a single-choice `NvCreateChatCompletionStreamResponse`.
#[allow(clippy::too_many_arguments)]
fn make_delta(
    content: Option<&str>,
    reasoning: Option<&str>,
    tool_calls: Option<Vec<ChatCompletionMessageToolCallChunk>>,
    finish: Option<FinishReason>,
    usage: Option<dynamo_protocols::types::CompletionUsage>,
    role: Option<Role>,
    refusal: Option<&str>,
    function_call: Option<ChatCompletionStreamResponseDeltaFunctionCall>,
) -> NvCreateChatCompletionStreamResponse {
    use dynamo_protocols::types::ChatCompletionMessageContent;
    #[allow(deprecated)]
    let choice = ChatChoiceStream {
        token_ids: None,
        index: 0,
        delta: ChatCompletionStreamResponseDelta {
            content: content.map(|s| ChatCompletionMessageContent::Text(s.to_string())),
            function_call,
            tool_calls,
            role,
            refusal: refusal.map(|s| s.to_string()),
            reasoning_content: reasoning.map(|s| s.to_string()),
        },
        finish_reason: finish,
        logprobs: None,
    };
    NvCreateChatCompletionStreamResponse {
        message_boundary: None,
        inner: CreateChatCompletionStreamResponse {
            id: "test".to_string(),
            choices: vec![choice],
            created: 0,
            model: "m".to_string(),
            system_fingerprint: None,
            object: "chat.completion.chunk".to_string(),
            usage,
            service_tier: None,
        },
        nvext: None,
        prompt_logprobs: None,
        llm_metrics: None,
        tool_call_completion: Vec::new(),
        model_eos: Vec::new(),
    }
}

/// The TTFT marker must not fire on stream scaffolding. The role-only case is
/// the one that matters: `is_empty_stream_response` reports it as non-empty
/// (it is forwarded to the client), so a marker gated on "forwardable" would
/// land before the model produced a token.
#[test]
fn test_carries_generated_token() {
    assert!(
        !carries_generated_token(&make_delta(
            None,
            None,
            None,
            None,
            None,
            Some(Role::Assistant),
            None,
            None
        )),
        "role-only opening delta carries no token",
    );
    assert!(
        !carries_generated_token(&make_delta(None, None, None, None, None, None, None, None)),
        "all-None delta carries no token",
    );
    assert!(
        !carries_generated_token(&make_delta(
            Some(""),
            None,
            None,
            None,
            None,
            None,
            None,
            None
        )),
        "empty text from multi-byte token assembly carries no token",
    );
    assert!(
        carries_generated_token(&make_delta(
            Some("hi"),
            None,
            None,
            None,
            None,
            Some(Role::Assistant),
            None,
            None
        )),
        "content alongside the role is a token",
    );
    assert!(
        carries_generated_token(&make_delta(
            None,
            Some("thinking"),
            None,
            None,
            None,
            None,
            None,
            None
        )),
        "reasoning content is generated output",
    );
    assert!(
        carries_generated_token(&make_delta(
            None,
            None,
            None,
            None,
            None,
            None,
            Some("refused"),
            None
        )),
        "a refusal is generated output",
    );
}

/// Reported token counts win over the delta: a chunk whose content was
/// deferred still marks first token, and one the engine reports as tokenless
/// does not.
#[test]
fn test_chunk_has_generated_tokens() {
    use dynamo_frontend_protocols::annotations::LLMMetricAnnotation;

    let with_chunk_tokens = |content: Option<&str>, chunk_tokens: usize| {
        let mut resp = make_delta(content, None, None, None, None, None, None, None);
        resp.llm_metrics = Some(LLMMetricAnnotation {
            chunk_tokens,
            ..Default::default()
        });
        resp
    };

    assert!(
        chunk_has_generated_tokens(&with_chunk_tokens(None, 3)),
        "deferred content with reported tokens is the first token",
    );
    assert!(
        !chunk_has_generated_tokens(&with_chunk_tokens(Some("hi"), 0)),
        "reported zero tokens overrides visible content",
    );
    assert!(
        chunk_has_generated_tokens(&make_delta(
            Some("hi"),
            None,
            None,
            None,
            None,
            None,
            None,
            None
        )),
        "without metrics, falls back to inspecting the delta",
    );
}

#[test]
fn phase_only_chunks_are_filtered_before_chat_completions_sse() {
    let mut chunk = make_delta(None, None, None, None, None, None, None, None);
    chunk.message_boundary = Some(
        dynamo_frontend_protocols::openai::chat_completions::MessageBoundary::Start(
            dynamo_protocols::types::responses::MessagePhase::Commentary,
        ),
    );
    assert!(is_empty_stream_response(&chunk));
    chunk.message_boundary =
        Some(dynamo_frontend_protocols::openai::chat_completions::MessageBoundary::End);
    assert!(is_empty_stream_response(&chunk));
    chunk.inner.choices[0].finish_reason = Some(dynamo_protocols::types::FinishReason::Stop);
    assert!(!is_empty_stream_response(&chunk));
}

#[test]
fn test_is_empty_stream_response() {
    // Empty: all-None, no finish, no usage
    assert!(
        is_empty_stream_response(&make_delta(None, None, None, None, None, None, None, None)),
        "all-None delta → empty",
    );

    // Not empty: has content
    assert!(
        !is_empty_stream_response(&make_delta(
            Some("hi"),
            None,
            None,
            None,
            None,
            None,
            None,
            None
        )),
        "content present → not empty",
    );

    // Not empty: has reasoning
    assert!(
        !is_empty_stream_response(&make_delta(
            None,
            Some("thinking"),
            None,
            None,
            None,
            None,
            None,
            None
        )),
        "reasoning present → not empty",
    );

    // Not empty: has finish_reason
    assert!(
        !is_empty_stream_response(&make_delta(
            None,
            None,
            None,
            Some(FinishReason::Stop),
            None,
            None,
            None,
            None,
        )),
        "finish_reason → not empty",
    );

    // Not empty: has tool_calls
    let tc = vec![ChatCompletionMessageToolCallChunk {
        custom: None,
        index: 0,
        id: Some("call_1".to_string()),
        r#type: Some(FunctionType::Function),
        function: Some(FunctionCallStream {
            name: Some("f".to_string()),
            arguments: Some("{}".to_string()),
        }),
    }];
    assert!(
        !is_empty_stream_response(&make_delta(
            None,
            None,
            Some(tc),
            None,
            None,
            None,
            None,
            None
        )),
        "tool_calls present → not empty",
    );

    // Not empty: usage present
    let usage = dynamo_protocols::types::CompletionUsage {
        prompt_tokens: 10,
        completion_tokens: 5,
        total_tokens: 15,
        prompt_tokens_details: None,
        completion_tokens_details: None,
    };
    assert!(
        !is_empty_stream_response(&make_delta(
            None,
            None,
            None,
            None,
            Some(usage),
            None,
            None,
            None
        )),
        "usage present → not empty",
    );

    // Role-only: not empty; duplicate roles are removed before this predicate.
    assert!(
        !is_empty_stream_response(&make_delta(
            None,
            None,
            None,
            None,
            None,
            Some(Role::Assistant),
            None,
            None,
        )),
        "role-only → not empty",
    );

    // Not empty: has refusal
    assert!(
        !is_empty_stream_response(&make_delta(
            None,
            None,
            None,
            None,
            None,
            None,
            Some("I can't help with that"),
            None,
        )),
        "refusal present → not empty",
    );

    // Not empty: has function_call (deprecated but still in the struct)
    assert!(
        !is_empty_stream_response(&make_delta(
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(ChatCompletionStreamResponseDeltaFunctionCall {
                name: Some("my_fn".to_string()),
                arguments: Some("{}".to_string()),
            }),
        )),
        "function_call present → not empty",
    );
}

#[test]
fn test_deduplicate_stream_roles_preserves_only_first_role_per_choice() {
    let mut emitted_roles = HashSet::new();
    let mut first_choice_zero = make_delta(
        None,
        Some("thinking"),
        None,
        None,
        None,
        Some(Role::Assistant),
        None,
        None,
    );
    let mut first_choice_one = make_delta(
        None,
        None,
        None,
        None,
        None,
        Some(Role::Assistant),
        None,
        None,
    );
    first_choice_one.inner.choices[0].index = 1;
    let mut second_choice_zero = make_delta(
        None,
        None,
        None,
        None,
        None,
        Some(Role::Assistant),
        None,
        None,
    );
    let mut second_choice_one = make_delta(
        None,
        None,
        None,
        None,
        None,
        Some(Role::Assistant),
        None,
        None,
    );
    second_choice_one.inner.choices[0].index = 1;

    deduplicate_stream_roles(&mut first_choice_zero, &mut emitted_roles);
    deduplicate_stream_roles(&mut first_choice_one, &mut emitted_roles);
    deduplicate_stream_roles(&mut second_choice_zero, &mut emitted_roles);
    deduplicate_stream_roles(&mut second_choice_one, &mut emitted_roles);

    assert_eq!(
        first_choice_zero.inner.choices[0].delta.role,
        Some(Role::Assistant)
    );
    assert_eq!(
        first_choice_one.inner.choices[0].delta.role,
        Some(Role::Assistant)
    );
    assert_eq!(second_choice_zero.inner.choices[0].delta.role, None);
    assert_eq!(second_choice_one.inner.choices[0].delta.role, None);
}

#[test]
fn test_chat_predicate_filters_text_empty_string() {
    use dynamo_protocols::types::{
        ChatChoiceLogprobs, ChatCompletionMessageContent, ChatCompletionResponseContentPart,
        ChatCompletionResponseContentPartText, ChatCompletionTokenLogprob,
    };

    // `Text("")` arises during multi-byte UTF-8 token assembly and must be
    // filtered, matching `is_empty_completion_stream_response`'s `""` case.
    let resp = make_delta(Some(""), None, None, None, None, None, None, None);
    assert!(
        is_empty_stream_response(&resp),
        "Text(\"\") delta should be filtered as empty",
    );

    // Structurally empty multimodal `Parts(vec![])` is also empty.
    let mut resp = make_delta(None, None, None, None, None, None, None, None);
    resp.inner.choices[0].delta.content = Some(ChatCompletionMessageContent::Parts(Vec::new()));
    assert!(
        is_empty_stream_response(&resp),
        "Parts(vec![]) delta should be filtered as empty",
    );

    // Non-empty multimodal Parts must be preserved.
    let mut resp = make_delta(None, None, None, None, None, None, None, None);
    resp.inner.choices[0].delta.content = Some(ChatCompletionMessageContent::Parts(vec![
        ChatCompletionResponseContentPart::Text(ChatCompletionResponseContentPartText {
            text: "hi".to_string(),
        }),
    ]));
    assert!(
        !is_empty_stream_response(&resp),
        "Parts with content must not be filtered",
    );

    // Empty content alongside a semantic field (finish_reason) must survive.
    let resp = make_delta(
        Some(""),
        None,
        None,
        Some(FinishReason::Stop),
        None,
        None,
        None,
        None,
    );
    assert!(
        !is_empty_stream_response(&resp),
        "Text(\"\") + finish_reason must not be filtered",
    );

    // Per-token logprobs can arrive while content is still `Text("")` during
    // multi-byte assembly; that payload is meaningful and must survive.
    let mut resp = make_delta(Some(""), None, None, None, None, None, None, None);
    resp.inner.choices[0].logprobs = Some(ChatChoiceLogprobs {
        content: Some(vec![ChatCompletionTokenLogprob {
            token: "h".to_string(),
            logprob: -0.5,
            token_id: None,
            bytes: Some(vec![104]),
            top_logprobs: vec![],
        }]),
        refusal: None,
    });
    assert!(
        !is_empty_stream_response(&resp),
        "Text(\"\") + logprobs must not be filtered",
    );
}

// ── completions empty-stream-response tests ──────────────────────

use dynamo_protocols::types::{Choice, CompletionFinishReason, CreateCompletionResponse};

/// Build a single-choice `NvCreateCompletionResponse`.
fn make_completion_chunk(
    text: &str,
    finish: Option<CompletionFinishReason>,
    usage: Option<dynamo_protocols::types::CompletionUsage>,
) -> NvCreateCompletionResponse {
    let choice = Choice {
        prompt_token_ids: None,
        token_ids: None,
        text: text.to_string(),
        index: 0,
        logprobs: None,
        finish_reason: finish,
    };
    NvCreateCompletionResponse {
        inner: CreateCompletionResponse {
            id: "test".to_string(),
            choices: vec![choice],
            created: 0,
            model: "m".to_string(),
            system_fingerprint: None,
            object: "text_completion".to_string(),
            usage,
        },
        nvext: None,
        echo: None,
    }
}

#[test]
fn test_is_empty_completion_stream_response() {
    // Empty: no text, no finish, no usage
    assert!(
        is_empty_completion_stream_response(&make_completion_chunk("", None, None)),
        "empty text, no finish → empty",
    );

    // Not empty: has text
    assert!(
        !is_empty_completion_stream_response(&make_completion_chunk("hi", None, None)),
        "text present → not empty",
    );

    // Not empty: has finish_reason
    assert!(
        !is_empty_completion_stream_response(&make_completion_chunk(
            "",
            Some(CompletionFinishReason::Stop),
            None,
        )),
        "finish_reason → not empty",
    );

    // Not empty: usage present
    let usage = dynamo_protocols::types::CompletionUsage {
        prompt_tokens: 10,
        completion_tokens: 5,
        total_tokens: 15,
        prompt_tokens_details: None,
        completion_tokens_details: None,
    };
    assert!(
        !is_empty_completion_stream_response(&make_completion_chunk("", None, Some(usage))),
        "usage present → not empty",
    );
}

fn make_completion_usage_chunk(
    id: &str,
    usage: dynamo_protocols::types::CompletionUsage,
) -> NvCreateCompletionResponse {
    NvCreateCompletionResponse {
        inner: CreateCompletionResponse {
            id: id.to_string(),
            choices: vec![],
            created: 0,
            model: "m".to_string(),
            system_fingerprint: None,
            object: "text_completion".to_string(),
            usage: Some(usage),
        },
        nvext: None,
        echo: None,
    }
}

#[tokio::test]
async fn batch_completion_usage_is_aggregated_once() {
    use dynamo_protocols::types::{CompletionTokensDetails, CompletionUsage, PromptTokensDetails};

    let continuous_usage = CompletionUsage {
        prompt_tokens: 3,
        completion_tokens: 1,
        total_tokens: 4,
        prompt_tokens_details: None,
        completion_tokens_details: None,
    };
    let first_usage = CompletionUsage {
        prompt_tokens: 3,
        completion_tokens: 2,
        total_tokens: 5,
        prompt_tokens_details: Some(PromptTokensDetails {
            audio_tokens: Some(1),
            cached_tokens: Some(2),
            ..Default::default()
        }),
        completion_tokens_details: Some(CompletionTokensDetails {
            accepted_prediction_tokens: Some(1),
            audio_tokens: None,
            reasoning_tokens: Some(2),
            rejected_prediction_tokens: Some(0),
            ..Default::default()
        }),
    };
    let second_usage = CompletionUsage {
        prompt_tokens: 4,
        completion_tokens: 1,
        total_tokens: 5,
        prompt_tokens_details: Some(PromptTokensDetails {
            audio_tokens: Some(2),
            cached_tokens: Some(3),
            ..Default::default()
        }),
        completion_tokens_details: Some(CompletionTokensDetails {
            accepted_prediction_tokens: Some(2),
            audio_tokens: Some(1),
            reasoning_tokens: None,
            rejected_prediction_tokens: Some(1),
            ..Default::default()
        }),
    };

    let chunks = vec![
        Annotated::from_data(make_completion_chunk(
            "first",
            None,
            Some(continuous_usage.clone()),
        )),
        Annotated::from_data(make_completion_usage_chunk("cmpl-request-0", first_usage)),
        Annotated::from_data(make_completion_chunk("second", None, None)),
        Annotated::from_data(make_completion_usage_chunk("cmpl-request-1", second_usage)),
    ];

    let output: Vec<_> =
        aggregate_batch_completion_usage(futures::stream::iter(chunks), "request".to_string())
            .collect()
            .await;

    assert_eq!(output.len(), 3, "two content chunks and one usage chunk");
    assert_eq!(
        output[0]
            .data
            .as_ref()
            .and_then(|data| data.inner.usage.as_ref()),
        Some(&continuous_usage),
        "continuous usage must pass through unchanged",
    );

    let final_response = output[2].data.as_ref().expect("final data chunk");
    assert_eq!(final_response.inner.id, "cmpl-request");
    assert!(final_response.inner.choices.is_empty());
    let usage = final_response
        .inner
        .usage
        .as_ref()
        .expect("aggregate usage");
    assert_eq!(usage.prompt_tokens, 7);
    assert_eq!(usage.completion_tokens, 3);
    assert_eq!(usage.total_tokens, 10);
    let prompt_details = usage
        .prompt_tokens_details
        .as_ref()
        .expect("prompt token details");
    assert_eq!(prompt_details.audio_tokens, Some(3));
    assert_eq!(prompt_details.cached_tokens, Some(5));
    let completion_details = usage
        .completion_tokens_details
        .as_ref()
        .expect("completion token details");
    assert_eq!(completion_details.accepted_prediction_tokens, Some(3));
    assert_eq!(completion_details.audio_tokens, Some(1));
    assert_eq!(completion_details.reasoning_tokens, Some(2));
    assert_eq!(completion_details.rejected_prediction_tokens, Some(1));
}

#[tokio::test]
async fn batch_completion_without_usage_is_unchanged() {
    let chunks = vec![Annotated::from_data(make_completion_chunk(
        "content", None, None,
    ))];

    let output: Vec<_> =
        aggregate_batch_completion_usage(futures::stream::iter(chunks), "request".to_string())
            .collect()
            .await;

    assert_eq!(output.len(), 1);
    let response = output[0].data.as_ref().expect("content chunk");
    assert_eq!(response.inner.id, "test");
    assert_eq!(response.inner.choices[0].text, "content");
    assert!(response.inner.usage.is_none());
}
