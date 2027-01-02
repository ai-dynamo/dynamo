// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request admission and response envelopes through the real Messages HTTP routes.

use std::sync::Arc;
use std::time::Duration;

use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_protocols::types::ChatCompletionToolChoiceOption;
use dynamo_runtime::config::environment_names::llm::{
    DYN_HTTP_BODY_LIMIT_MB, DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS,
};
use reqwest::StatusCode;
use serde_json::{Value, json};
use serial_test::serial;

#[allow(dead_code)]
#[path = "common/http_harness.rs"]
mod http_harness;
#[path = "common/mistral_model.rs"]
mod mistral_model;
#[path = "common/ports.rs"]
mod ports;
#[allow(dead_code)]
#[path = "common/scripted_chat_engine.rs"]
mod scripted_chat_engine;

use http_harness::{HarnessService, MODEL, load_agent_fixture};
use scripted_chat_engine::ScriptedChatEngine;

const ENV: [(&str, Option<&str>); 2] = [
    (DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("0")),
    (DYN_HTTP_BODY_LIMIT_MB, Some("1")),
];

fn request() -> Value {
    json!({
        "model": MODEL, "max_tokens": 2048,
        "messages": [{"role": "user", "content": "ping"}]
    })
}

async fn assert_error(response: reqwest::Response, status: StatusCode, error_type: &str) -> Value {
    assert_eq!(response.status(), status);
    assert_eq!(response.headers()["content-type"], "application/json");
    let request_id = response.headers()["request-id"]
        .to_str()
        .unwrap()
        .to_owned();
    assert!(!request_id.is_empty());
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], error_type);
    assert!(!body["error"]["message"].as_str().unwrap().is_empty());
    assert_eq!(body["request_id"], request_id);
    body
}

#[tokio::test]
#[serial]
async fn extractor_errors_have_anthropic_envelopes_and_request_ids() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let mut oversized = request();
        oversized["messages"][0]["content"] = "x".repeat(1024 * 1024).into();
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            for (content_type, body, status, error_type) in [
                (
                    Some("application/json"),
                    "{".into(),
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                ),
                (
                    Some("application/json"),
                    "{}".into(),
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                ),
                (
                    Some("application/json"),
                    format!("{} {{}}", request()),
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                ),
                (
                    Some("text/plain"),
                    request().to_string(),
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                ),
                (
                    None,
                    request().to_string(),
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                ),
                (
                    Some("application/json"),
                    oversized.to_string(),
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "request_too_large",
                ),
            ] {
                let mut post = svc
                    .client
                    .post(format!("{}{path}", svc.base_url))
                    .timeout(Duration::from_secs(10))
                    .header("x-request-id", "client-correlation")
                    .body(body);
                if let Some(content_type) = content_type {
                    post = post.header("content-type", content_type);
                }
                let response = post.send().await.unwrap();
                assert_eq!(response.headers()["x-request-id"], "client-correlation");
                let body = assert_error(response, status, error_type).await;
                assert_ne!(body["request_id"], "client-correlation");
            }
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn duplicate_request_fields_are_rejected_before_generation() {
    temp_env::async_with_vars(ENV, async {
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start([script]).await;
        let model = serde_json::to_string(MODEL).unwrap();
        let thread = r#""thread":{"type":"continue","previous_message_id":"msg_01"}"#;
        // Parsed as a `serde_json::Value`, this object reads as its payload, `null`.
        let masked = r#""thread":{"$serde_json::private::RawValue":"null"}"#;
        // Keep raw JSON: constructing a Value would discard the duplicate keys.
        let fields = [
            format!(
                r#""model":{model},"model":{model},"messages":[{{"role":"user","content":"ping"}}]"#
            ),
            format!(
                r#""model":{model},"mo\u0064el":{model},"messages":[{{"role":"user","content":"ping"}}]"#
            ),
            format!(
                r#""model":{model},"messages":[{{"role":"user","role":"user","content":"ping"}}]"#
            ),
            format!(
                r#""model":{model},"messages":[{{"role":"user","content":"ping"}}],"system":[{{"type":"text","text":"first","text":"second"}}]"#
            ),
            format!(
                r#""model":{model},"messages":[{{"role":"user","content":"ping"}}],"system":null,"system":null"#
            ),
            // The typed request ignores `thread`, so admission rejects its repeat.
            format!(
                r#""model":{model},"messages":[{{"role":"user","content":"ping"}}],{masked},{thread}"#
            ),
            format!(
                r#""model":{model},"messages":[{{"role":"user","content":"ping"}}],{thread},{masked}"#
            ),
            format!(
                r#""model":{model},"messages":[{{"role":"user","content":"ping"}}],{thread},"thread":null"#
            ),
            format!(
                r#""model":{model},"messages":[{{"role":"user","content":"ping"}}],"thread":null,{thread}"#
            ),
            format!(
                r#""model":{model},"messages":[{{"role":"user","content":"ping"}}],"thread":null,"thr\u0065ad":null"#
            ),
        ];
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            for fields in &fields {
                let body = format!("{{{fields},\"max_tokens\":2048,\"stream\":false}}");
                let response = svc
                    .client
                    .post(format!("{}{path}", svc.base_url))
                    .timeout(Duration::from_secs(10))
                    .header("content-type", "application/json")
                    .body(body)
                    .send()
                    .await
                    .unwrap();
                let error =
                    assert_error(response, StatusCode::BAD_REQUEST, "invalid_request_error").await;
                // A repeated `thread` is rejected as a repeat, not refused as a thread.
                if fields.contains(r#""thread""#) {
                    let message = error["error"]["message"].as_str().unwrap();
                    assert!(
                        message.contains("duplicate field `thread`"),
                        "{path}: {error}"
                    );
                }
            }
        }
        assert!(svc.engine.take_requests().await.is_empty());
        assert_eq!(svc.engine.remaining_scripts().await, 1);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn malformed_request_fields_are_rejected_before_generation() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let invalid = [
            ("tool_choice", json!({"type": "none", "name": "read"})),
            ("tool_choice", json!({"type": "auto", "name": "read"})),
            ("tool_choice", json!({"type": "any", "name": "read"})),
            ("tool_choice", json!({"type": "auto", "name": null})),
            ("tool_choice", json!({"type": "tool"})),
            ("tool_choice", json!({"type": "tool", "name": ""})),
            ("tool_choice", json!({"type": "tool", "name": 1})),
            ("tool_choice", json!({"type": "tool", "name": null})),
            ("tool_choice", json!({"type": "unknown"})),
            ("tool_choice", json!({"name": "read"})),
            (
                "tool_choice",
                json!({"type": "auto", "disable_parallel_tool_use": 1}),
            ),
            (
                "tool_choice",
                json!({"type": "none", "disable_parallel_tool_use": false}),
            ),
            ("tool_choice", json!("auto")),
            ("metadata", json!(123)),
            ("metadata", json!(true)),
            ("metadata", json!("user")),
            ("metadata", json!([])),
            ("metadata", json!({"user_id": 1})),
            ("metadata", json!({"user_id": "é".repeat(513)})),
            ("system", json!([{"type": "image", "text": "instructions"}])),
            ("system", json!([{"text": "instructions"}])),
            ("system", json!([{"type": null, "text": "instructions"}])),
            ("system", json!([{"type": "text", "text": 123}])),
            ("system", json!([{"type": "text", "text": ""}])),
            ("system", json!(["instructions"])),
            ("system", json!(true)),
            ("thinking", json!({"type": "enabled"})),
            (
                "thinking",
                json!({"type": "enabled", "budget_tokens": 1023}),
            ),
            ("thinking", json!({"type": "enabled", "budget_tokens": 0})),
            ("thinking", json!({"type": "enabled", "budget_tokens": -1})),
            (
                "thinking",
                json!({"type": "enabled", "budget_tokens": 1024.5}),
            ),
            (
                "thinking",
                json!({"type": "enabled", "budget_tokens": null}),
            ),
            (
                "thinking",
                json!({"type": "enabled", "budget_tokens": 2048}),
            ),
            (
                "thinking",
                json!({"type": "enabled", "budget_tokens": 2049}),
            ),
            ("thinking", json!({"type": "unknown"})),
            (
                "thinking",
                json!({"type": "disabled", "budget_tokens": 1024}),
            ),
            (
                "thinking",
                json!({"type": "adaptive", "budget_tokens": 1024}),
            ),
            ("thinking", json!(true)),
        ];
        for (field, value) in &invalid {
            let mut body = request();
            body["stream"] = false.into();
            body["tools"] = json!([{"name": "read", "input_schema": {"type": "object"}}]);
            body[*field] = value.clone();
            let response = svc
                .client
                .post(format!("{}/v1/messages", svc.base_url))
                .timeout(Duration::from_secs(10))
                .json(&body)
                .send()
                .await
                .unwrap();
            let error =
                assert_error(response, StatusCode::BAD_REQUEST, "invalid_request_error").await;
            assert!(
                error["error"]["message"].as_str().unwrap().contains(field),
                "{field}={value}: {error}"
            );
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn valid_choices_and_shapes_preserve_backend_requests_and_assigned_ids() {
    temp_env::async_with_vars(ENV, async {
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start(std::iter::repeat_n(script, 5)).await;
        let mut response_ids = Vec::new();
        for (choice_type, stream) in [("none", false), ("auto", false), ("any", false), ("tool", false), ("auto", true)] {
            let mut body = request();
            body["stream"] = stream.into();
            body["max_tokens"] = 1025.into();
            body["thinking"] = if matches!(choice_type, "auto" | "none") {
                json!({"type": "enabled", "budget_tokens": 1024})
            } else {
                json!({"type": "disabled"})
            };
            body["system"] = json!([{"type": "text", "text": "instructions"}]);
            body["metadata"] = json!({"user_id": "é".repeat(512)});
            body["tools"] = json!([{"name": "read", "input_schema": {"type": "object"}}]);
            body["tool_choice"] = json!({"type": choice_type});
            if choice_type == "tool" {
                body["tool_choice"]["name"] = "read".into();
            }
            let response = svc.client.post(format!("{}/v1/messages", svc.base_url)).timeout(Duration::from_secs(10))
                .json(&body).send().await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            response_ids.push(response.headers()["request-id"].to_str().unwrap().to_owned());
            let text = response.text().await.unwrap();
            if stream {
                assert!(!text.contains("[DONE]"));
                assert!(text.trim_end().ends_with("data: {\"type\":\"message_stop\"}"));
            }
        }
        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 5);
        for group in requests.chunks_exact(4) {
            assert_eq!(group[0].inner.tool_choice, Some(ChatCompletionToolChoiceOption::None));
            assert_eq!(group[1].inner.tool_choice, Some(ChatCompletionToolChoiceOption::Auto));
            assert_eq!(group[2].inner.tool_choice, Some(ChatCompletionToolChoiceOption::Required));
            assert!(matches!(&group[3].inner.tool_choice, Some(ChatCompletionToolChoiceOption::Named(named)) if named.function.name == "read"));
        }
        let contexts = svc.engine.take_contexts().await;
        let backend_ids: Vec<_> = contexts.iter().map(|context| context.id().to_owned()).collect();
        assert_eq!(response_ids, backend_ids);
        response_ids.sort();
        response_ids.dedup();
        assert_eq!(response_ids.len(), 5);
        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    }).await;
}

#[tokio::test]
#[serial]
async fn handler_errors_and_token_counts_have_request_ids() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let mut invalid_max_tokens = request();
        invalid_max_tokens["max_tokens"] = json!(0);
        let response = svc
            .client
            .post(format!("{}/v1/messages", svc.base_url))
            .timeout(Duration::from_secs(10))
            .json(&invalid_max_tokens)
            .send()
            .await
            .unwrap();
        assert_error(response, StatusCode::BAD_REQUEST, "invalid_request_error").await;
        let response = svc
            .client
            .post(format!("{}/v1/messages/count_tokens", svc.base_url))
            .timeout(Duration::from_secs(10))
            .json(&request())
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            !response.headers()["request-id"]
                .to_str()
                .unwrap()
                .is_empty()
        );
        let body: Value = response.json().await.unwrap();
        assert!(body["input_tokens"].is_number());

        let mut invalid = request();
        invalid["system"] = json!([{"type": "image", "text": "instructions"}]);
        let response = svc
            .client
            .post(format!("{}/v1/messages/count_tokens", svc.base_url))
            .timeout(Duration::from_secs(10))
            .json(&invalid)
            .send()
            .await
            .unwrap();
        assert_error(response, StatusCode::BAD_REQUEST, "invalid_request_error").await;
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn thinking_admission_observes_interleaved_beta_and_current_modes() {
    temp_env::async_with_vars(ENV, async {
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start(std::iter::repeat_n(script, 4)).await;
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            for (thinking, beta, accepted) in [
                (json!({"type": "between_tools"}), None, true),
                (
                    json!({"type": "enabled", "budget_tokens": 4096}),
                    None,
                    false,
                ),
                (
                    json!({"type": "enabled", "budget_tokens": 4096}),
                    Some("other-beta, interleaved-thinking-2025-05-14"),
                    true,
                ),
                (
                    json!({"type": "enabled", "budget_tokens": 4096}),
                    Some("interleaved-thinking-2025-05-14-extra"),
                    false,
                ),
                (
                    json!({"type": "between_tools", "budget_tokens": 1024}),
                    None,
                    false,
                ),
            ] {
                let mut body = request();
                body["thinking"] = thinking;
                let mut post = svc
                    .client
                    .post(format!("{}{path}", svc.base_url))
                    .json(&body);
                if let Some(beta) = beta {
                    post = post.header("anthropic-beta", beta);
                }
                let response = post.send().await.unwrap();
                if accepted {
                    assert_eq!(
                        response.status(),
                        StatusCode::OK,
                        "{}",
                        response.text().await.unwrap()
                    );
                } else {
                    assert_error(response, StatusCode::BAD_REQUEST, "invalid_request_error").await;
                }
            }
        }
        assert_eq!(svc.engine.take_requests().await.len(), 2);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn message_threads_are_refused_before_generation() {
    temp_env::async_with_vars(ENV, async {
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start([script]).await;
        let mut create = request();
        create["system"] = json!("instructions");
        create["tools"] = json!([{"name": "read", "input_schema": {"type": "object"}}]);
        create["thread"] = json!({"type": "create"});
        // A continue request carries only the new messages: the thread holds the rest.
        let mut follow_up = request();
        follow_up["stream"] = true.into();
        follow_up["thread"] = json!({"type": "continue", "previous_message_id": "msg_01"});
        // Any value but a literal `null` names a thread, also the object that a
        // `serde_json::Value` parse reads as its payload, `null`.
        let mut masked = request();
        masked["thread"] = json!({"$serde_json::private::RawValue": "null"});
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            for body in [&create, &follow_up, &masked] {
                let response = svc
                    .client
                    .post(format!("{}{path}", svc.base_url))
                    .timeout(Duration::from_secs(10))
                    .header("anthropic-beta", "message-threads-2026-08-12")
                    .json(body)
                    .send()
                    .await
                    .unwrap();
                let error =
                    assert_error(response, StatusCode::BAD_REQUEST, "invalid_request_error").await;
                // The Anthropic SDK tool runner resends the turn without `thread` on this code.
                assert_eq!(
                    error["error"]["details"]["error_code"], "thread_unsupported_request",
                    "{path}: {error}"
                );
            }
        }
        let mut unthreaded = request();
        unthreaded["thread"] = Value::Null;
        let response = svc
            .client
            .post(format!("{}/v1/messages", svc.base_url))
            .timeout(Duration::from_secs(10))
            .json(&unthreaded)
            .send()
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "{}",
            response.text().await.unwrap()
        );
        assert_eq!(svc.engine.take_requests().await.len(), 1);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn admission_retains_typed_paths_unknown_fields_and_nonempty_method_errors() {
    temp_env::async_with_vars(ENV, async {
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start([script]).await;
        let mut body = request();
        body["messages"][0]["role"] = json!("invalid");
        let response = svc
            .client
            .post(format!("{}/v1/messages", svc.base_url))
            .json(&body)
            .send()
            .await
            .unwrap();
        let error = assert_error(response, StatusCode::BAD_REQUEST, "invalid_request_error").await;
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("messages[0].role"),
            "{error}"
        );
        let raw = request().to_string();
        let raw = format!("{},\"unknown\":1e999}}", raw.strip_suffix('}').unwrap());
        let response = svc
            .client
            .post(format!("{}/v1/messages", svc.base_url))
            .header("content-type", "application/vnd.test+json; charset=utf-8")
            .body(raw)
            .send()
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "{}",
            response.text().await.unwrap()
        );
        for top_k in [2147483648_u64, u32::MAX as u64] {
            let mut body = request();
            body["top_k"] = json!(top_k);
            let response = svc
                .client
                .post(format!("{}/v1/messages", svc.base_url))
                .json(&body)
                .send()
                .await
                .unwrap();
            let error =
                assert_error(response, StatusCode::BAD_REQUEST, "invalid_request_error").await;
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("top_k")
            );
        }
        let response = svc
            .client
            .get(format!("{}/v1/messages", svc.base_url))
            .send()
            .await
            .unwrap();
        assert_error(
            response,
            StatusCode::METHOD_NOT_ALLOWED,
            "invalid_request_error",
        )
        .await;
        assert_eq!(svc.engine.take_requests().await.len(), 1);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn inline_system_after_tool_is_merged_before_native_rendering() {
    temp_env::async_with_vars(ENV, async {
        for with_hf_config in [false, true] {
            let dir = mistral_model::model_dir(with_hf_config, "v15", &["low", "medium", "high"]);
            let card = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap();
            let dynamo_renderer::PromptFormatter::OAI(formatter) =
                dynamo_preprocessor::prompt::prompt_formatter_from_mdc(&card).unwrap();
            let script = load_agent_fixture("text.sse").await.unwrap();
            let svc = HarnessService::start_with_engine_and_card(
                Arc::new(ScriptedChatEngine::new([Ok(script)])), card,
            ).await;
            let response = svc.client.post(format!("{}/v1/messages", svc.base_url)).json(&json!({
                "model":MODEL,"max_tokens":32,"system":"Initial instruction", "messages":[
                    {"role":"user","content":"read notes"},
                    {"role":"assistant","content":[{"type":"tool_use","id":"call00001","name":"Bash","input":{"command":"cat notes"}}]},
                    {"role":"user","content":[{"type":"tool_result","tool_use_id":"call00001","content":"hello"}]},
                    {"role":"system","content":"Budget reminder"}
                ]
            })).send().await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            response.bytes().await.unwrap();
            let requests = svc.engine.take_requests().await;
            let prompt = formatter.render(&requests[0]).unwrap();
            assert!(prompt.starts_with("<s>[SYSTEM_PROMPT]Initial instruction\nBudget reminder[/SYSTEM_PROMPT]"));
            assert!(prompt.contains("[TOOL_RESULTS]hello[/TOOL_RESULTS]"));
            svc.shutdown().await;
        }
    }).await;
}

const LENIENT: &str = "DYN_ANTHROPIC_LENIENT_REQUESTS";

async fn post(svc: &HarnessService, path: &str, body: &Value) -> reqwest::Response {
    svc.client
        .post(format!("{}{path}", svc.base_url))
        .timeout(Duration::from_secs(10))
        .json(body)
        .send()
        .await
        .unwrap()
}

fn with_server_tool(mut body: Value) -> Value {
    body["tools"] = json!([
        {"type": "web_search_20250305", "name": "web_search"},
        {"name": "read", "input_schema": {"type": "object"}}
    ]);
    body
}

fn with_unknown_block(mut body: Value) -> Value {
    body["messages"][0]["content"] = json!([
        {"type": "text", "text": "ping"},
        {"type": "new_kind", "text": "kept"},
        {"type": "other_kind"}
    ]);
    body
}

#[tokio::test]
#[serial]
async fn lenient_requests_are_off_by_default() {
    temp_env::async_with_vars([ENV[0], ENV[1], (LENIENT, None::<&str>)], async {
        let svc = HarnessService::start([]).await;
        for (path, body, expected) in [
            (
                "/v1/messages",
                with_server_tool(request()),
                "server tool type \"web_search_20250305\" is not supported",
            ),
            (
                "/v1/messages",
                with_unknown_block(request()),
                "content block type \"new_kind\" is not supported",
            ),
            (
                "/v1/messages/count_tokens",
                with_unknown_block(request()),
                "content block type \"new_kind\" is not supported",
            ),
        ] {
            let response = post(&svc, path, &body).await;
            let error =
                assert_error(response, StatusCode::BAD_REQUEST, "invalid_request_error").await;
            assert!(
                error["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(expected)
            );
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn lenient_requests_drop_server_tools_and_degrade_unknown_blocks() {
    temp_env::async_with_vars([ENV[0], ENV[1], (LENIENT, Some("1"))], async {
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start(std::iter::repeat_n(script, 3)).await;

        // Server tool dropped, client tool kept.
        let response = post(&svc, "/v1/messages", &with_server_tool(request())).await;
        assert_eq!(response.status(), StatusCode::OK);
        // Unknown blocks degraded to text.
        let response = post(&svc, "/v1/messages", &with_unknown_block(request())).await;
        assert_eq!(response.status(), StatusCode::OK);
        // Only server tools: no tools left, `any` is cleared.
        let mut only_server = request();
        only_server["tools"] = json!([{"type": "web_search_20250305", "name": "web_search"}]);
        only_server["tool_choice"] = json!({"type": "any"});
        let response = post(&svc, "/v1/messages", &only_server).await;
        assert_eq!(response.status(), StatusCode::OK);

        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 3);
        let tools = requests[0].inner.tools.as_ref().expect("client tool kept");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].function.name, "read");
        let sent = serde_json::to_string(&requests[1].inner.messages).unwrap();
        assert!(sent.contains("kept"));
        assert!(sent.contains("'other_kind' omitted"));
        assert!(requests[2].inner.tools.is_none());
        assert_eq!(requests[2].inner.tool_choice, None);

        // A tool_choice naming the dropped server tool still fails.
        let mut named = request();
        named["tools"] = json!([{"type": "web_search_20250305", "name": "web_search"}]);
        named["tool_choice"] = json!({"type": "tool", "name": "web_search"});
        let response = post(&svc, "/v1/messages", &named).await;
        let error = assert_error(response, StatusCode::BAD_REQUEST, "invalid_request_error").await;
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("is an Anthropic server tool")
        );

        // count_tokens degrades unknown content blocks as well.
        let response = post(
            &svc,
            "/v1/messages/count_tokens",
            &with_unknown_block(request()),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        assert!(body["input_tokens"].is_number());
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}
