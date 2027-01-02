// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP regressions for validation performed by protocol adapters.

use std::sync::Arc;
use std::time::{Duration, Instant};

use dynamo_discovery::UNKNOWN_METRIC_MODEL;
use dynamo_frontend_protocols::{
    Annotated, openai::chat_completions::NvCreateChatCompletionStreamResponse,
};
use dynamo_metrics::request::{Endpoint, ErrorType, RequestType, Status};
use dynamo_model_card::{
    local_model::runtime_config::MAX_LOGPROBS_RUNTIME_KEY, model_card::ModelDeploymentCard,
};
use dynamo_runtime::{
    config::environment_names::llm::{
        DYN_DISABLE_FRONTEND_NVEXT, DYN_DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION,
        DYN_ENABLE_STREAMING_TOOL_DISPATCH, DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS,
        DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS,
    },
    error::{DynamoError, ErrorType as DynamoErrorType},
};
use serde_json::{Value, json};
use serial_test::serial;

#[allow(dead_code)]
#[path = "common/http_harness.rs"]
mod http_harness;
#[path = "common/ports.rs"]
mod ports;
#[allow(dead_code)]
#[path = "common/scripted_chat_engine.rs"]
mod scripted_chat_engine;

use http_harness::{HarnessService, MODEL, load_agent_fixture};
use scripted_chat_engine::{Script, ScriptedChatEngine};

const BASE_ENV: [(&str, Option<&str>); 3] = [
    (DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("0")),
    (DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS, None),
    (DYN_DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION, None),
];

fn nvext_disabled_env() -> Vec<(&'static str, Option<&'static str>)> {
    let mut env = BASE_ENV.to_vec();
    env.push((DYN_DISABLE_FRONTEND_NVEXT, Some("1")));
    env
}

const HTTP_TIMEOUT: Duration = Duration::from_secs(10);

async fn bounded<F: std::future::Future>(future: F) -> F::Output {
    tokio::time::timeout(HTTP_TIMEOUT, future)
        .await
        .expect("HTTP operation exceeded HTTP_TIMEOUT")
}

async fn post_json(svc: &HarnessService, path: &str, body: Value) -> reqwest::Response {
    let request = svc
        .client
        .post(format!("{}{path}", svc.base_url))
        .json(&body);
    bounded(request.send()).await.unwrap()
}

fn custom_chat_request(streaming: bool) -> Value {
    json!({"model":MODEL,"messages":[{"role":"user","content":"Calculate and look up"}],
        "tools":[{"type":"custom","custom":{"name":"run_python","format":{"type":"text"}}},
                 {"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],
        "tool_choice":"auto","stream":streaming})
}

fn custom_chat_script(input: &str) -> Script {
    let arguments = json!({"input":input}).to_string();
    // Split an escape sequence to prove the JSON wrapper cannot leak into input.
    let split = arguments
        .find("\\\"")
        .map(|i| i + 1)
        .unwrap_or(arguments.len() / 2);
    [
        json!({"tool_calls":[{"index":0,"id":"custom-1","type":"function","function":{"name":"run_python","arguments":&arguments[..split]}}]}),
        json!({"tool_calls":[{"index":0,"function":{"arguments":&arguments[split..]}},
                            {"index":1,"id":"function-1","type":"function","function":{"name":"lookup","arguments":"{}"}}]}),
        json!({})
    ].into_iter().enumerate().map(|(index,delta)| Annotated::from_data(serde_json::from_value(json!({
        "id":"chat-custom","object":"chat.completion.chunk","created":1,"model":MODEL,
        "choices":[{"index":0,"delta":delta,"finish_reason":if index==2 {json!("tool_calls")} else {json!(null)},"logprobs":null}]
    })).unwrap())).collect()
}

#[tokio::test]
#[serial]
async fn chat_custom_tools_unary_stream_and_replay_preserve_openai_shapes() {
    temp_env::async_with_vars(BASE_ENV, async {
        let input = "print(\"café 日本語\")\n# \\backslash";
        for streaming in [false,true] {
            let final_answer = vec![Annotated::from_data(serde_json::from_value(json!({
                "id":"chat-final","object":"chat.completion.chunk","created":1,"model":MODEL,
                "choices":[{"index":0,"delta":{"role":"assistant","content":"5"},"finish_reason":"stop","logprobs":null}]
            })).unwrap())];
            let svc = HarnessService::start([custom_chat_script(input), final_answer]).await;
            let body = custom_chat_request(streaming);
            let response = post_json(&svc,"/v1/chat/completions",body.clone()).await;
            assert_eq!(response.status(),reqwest::StatusCode::OK);
            let call = json!({"id":"custom-1","type":"custom","custom":{"name":"run_python","input":input}});
            let function = json!({"id":"function-1","type":"function","function":{"name":"lookup","arguments":"{}"}});
            if streaming {
                let raw = bounded(response.text()).await.unwrap();
                let events = http_harness::parse_json_sse(&raw).await.unwrap();
                assert_eq!(raw.lines().filter_map(|line|line.strip_prefix("data:")).next_back().map(str::trim), Some("[DONE]"));
                let mut custom_input = String::new();
                let mut ordinary_arguments = String::new();
                let mut custom_name = None;
                let mut terminal = false;
                for event in &events {
                    assert_ne!(event.event,"error","{raw}");
                    for choice in event.data["choices"].as_array().into_iter().flatten() {
                        terminal |= choice["finish_reason"] == "tool_calls";
                        for delta in choice["delta"]["tool_calls"].as_array().into_iter().flatten() {
                            if delta["index"] == 0 {
                                assert!(delta.get("function").is_none());
                                if let Some(name) = delta["custom"]["name"].as_str() { custom_name = Some(name.to_owned()); }
                                if let Some(input) = delta["custom"]["input"].as_str() { custom_input.push_str(input); }
                            } else if let Some(arguments) = delta["function"]["arguments"].as_str() { ordinary_arguments.push_str(arguments); }
                        }
                    }
                }
                assert_eq!(custom_name.as_deref(),Some("run_python"));
                assert_eq!(custom_input,input);
                assert_eq!(ordinary_arguments,"{}");
                assert!(terminal);
            } else {
                let value: Value = bounded(response.json()).await.unwrap();
                assert_eq!(value["choices"][0]["message"]["tool_calls"],json!([call.clone(),function.clone()]));
                assert_eq!(value["choices"][0]["finish_reason"],"tool_calls");
            }
            let mut replay = body;
            replay["stream"] = json!(false);
            replay["tool_choice"] = json!("none");
            replay["messages"].as_array_mut().unwrap().extend([
                json!({"role":"assistant","tool_calls":[call,function]}),
                json!({"role":"tool","tool_call_id":"custom-1","content":"5"}),
                json!({"role":"tool","tool_call_id":"function-1","content":"Found"})
            ]);
            let response = post_json(&svc,"/v1/chat/completions",replay).await;
            assert_eq!(response.status(),reqwest::StatusCode::OK);
            let value: Value = bounded(response.json()).await.unwrap();
            assert_eq!(value["choices"][0]["message"]["content"],"5");
            let captured = svc.engine.take_requests().await;
            assert_eq!(captured.len(),2);
            for request in &captured {
                let worker = request.python_chat_processor_request_json(Default::default()).unwrap();
                assert_eq!(worker["tools"][0]["type"],"function");
                assert!(worker["tools"][0].get("custom").is_none());
                assert_eq!(worker["tools"][0]["function"]["parameters"]["properties"]["input"]["type"],"string");
            }
            let replay = serde_json::to_value(&captured[1]).unwrap();
            let arguments: Value = serde_json::from_str(replay["messages"][1]["tool_calls"][0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(arguments["input"],input);
            svc.shutdown().await;
        }
    }).await;
}

#[tokio::test]
#[serial]
async fn chat_custom_malformed_output_preserves_valid_siblings_over_http() {
    temp_env::async_with_vars(BASE_ENV, async {
        for arguments in [r#"{"code":"print(1)"}"#, r#"{"input":42}"#] {
            for streaming in [false, true] {
                let script = vec![Annotated::from_data(serde_json::from_value(json!({
                    "id":"chat-custom","object":"chat.completion.chunk","created":1,"model":MODEL,
                    "choices":[{"index":0,"delta":{"content":"Checking.","tool_calls":[
                        {"index":0,"id":"custom-1","type":"function","function":{"name":"run_python","arguments":arguments}},
                        {"index":1,"id":"function-1","type":"function","function":{"name":"lookup","arguments":"{}"}}
                    ]},"finish_reason":"tool_calls","logprobs":null}],
                    "usage":{"prompt_tokens":4,"completion_tokens":3,"total_tokens":7}
                })).unwrap())];
                let svc = HarnessService::start([script]).await;
                let mut body = custom_chat_request(streaming);
                if streaming {
                    body["stream_options"] = json!({"include_usage":true});
                }
                let response = post_json(&svc, "/v1/chat/completions", body).await;
                assert_eq!(response.status(), reqwest::StatusCode::OK);
                if streaming {
                    let raw = bounded(response.text()).await.unwrap();
                    assert_eq!(raw.lines().filter_map(|line| line.strip_prefix("data:")).next_back().map(str::trim), Some("[DONE]"));
                    let events = http_harness::parse_json_sse(&raw).await.unwrap();
                    assert!(events.iter().all(|event| event.event != "error"), "{raw}");
                    let choice = events.iter().find_map(|event| event.data["choices"].as_array().and_then(|choices| choices.first())).unwrap();
                    let calls = choice["delta"]["tool_calls"].as_array().unwrap();
                    assert_eq!(calls.len(), 2, "one entry per tool-call index: {raw}");
                    assert_eq!(calls[0]["custom"]["input"], arguments);
                    assert_eq!(calls[1]["function"]["arguments"], "{}");
                    assert_eq!(choice["delta"]["content"], "Checking.");
                    assert_eq!(choice["finish_reason"], "tool_calls");
                    assert!(events.iter().any(|event| event.data["usage"]["total_tokens"] == 7));
                } else {
                    let value: Value = bounded(response.json()).await.unwrap();
                    assert_eq!(value["choices"][0]["message"]["tool_calls"][0]["custom"]["input"], arguments);
                    assert_eq!(value["choices"][0]["message"]["tool_calls"][1]["function"]["arguments"], "{}");
                    assert_eq!(value["choices"][0]["message"]["content"], "Checking.");
                    assert_eq!(value["usage"]["total_tokens"], 7);
                }
                svc.shutdown().await;
            }
        }
    }).await;
}

#[tokio::test]
#[serial]
async fn chat_custom_unsupported_grammar_and_wrong_choice_do_not_reach_engine() {
    temp_env::async_with_vars(BASE_ENV, async {
        let svc = HarnessService::start([]).await;
        for streaming in [false, true] {
            let mut grammar = custom_chat_request(streaming);
            grammar["tools"][0]["custom"]["format"] =
                json!({"type":"grammar","grammar":{"syntax":"regex","definition":".*"}});
            assert_openai_error(
                post_json(&svc, "/v1/chat/completions", grammar).await,
                ExpectedError::Validation,
                "grammar formats are not supported",
            )
            .await;
            let mut wrong = custom_chat_request(streaming);
            wrong["tool_choice"] = json!({"type":"custom","custom":{"name":"lookup"}});
            assert_openai_error(
                post_json(&svc, "/v1/chat/completions", wrong).await,
                ExpectedError::Validation,
                "not present in tools",
            )
            .await;
            let mut ambiguous = custom_chat_request(streaming);
            ambiguous["tools"][1]["function"]["name"] = json!("run_python");
            assert_openai_error(
                post_json(&svc, "/v1/chat/completions", ambiguous).await,
                ExpectedError::Validation,
                "both custom and function",
            )
            .await;
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn chat_deprecated_function_fields_are_client_errors() {
    temp_env::async_with_vars(BASE_ENV, async {
        let svc = HarnessService::start([]).await;
        for streaming in [false, true] {
            for (field, value, message) in [
                (
                    "functions",
                    json!([{"name":"lookup","parameters":{"type":"object"}}]),
                    "`functions` is deprecated",
                ),
                (
                    "function_call",
                    json!("auto"),
                    "`function_call` is deprecated",
                ),
            ] {
                let mut request = json!({"model":MODEL,"stream":streaming,
                    "messages":[{"role":"user","content":"hi"}]});
                request[field] = value;
                assert_openai_error(
                    post_json(&svc, "/v1/chat/completions", request).await,
                    ExpectedError::UnsupportedContent,
                    message,
                )
                .await;
            }
        }
        for request_type in [RequestType::Unary, RequestType::Stream] {
            assert_error_metrics(
                &svc,
                &Endpoint::ChatCompletions,
                &request_type,
                &[(ErrorType::NotImplemented, 2), (ErrorType::Internal, 0)],
            );
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn conflicting_tool_schemas_are_checked_for_callable_tools() {
    temp_env::async_with_vars(BASE_ENV, async {
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start(vec![script; 4]).await;
        let first = json!({
            "name":"lookup", "parameters":{"type":"object","properties":{"city":{"type":"string"}},
            "required":["city"],"additionalProperties":false}
        });
        let second = json!({
            "name":"lookup", "parameters":{"type":"object","properties":{"order_id":{"type":"integer"}},
            "required":["order_id"],"additionalProperties":false}
        });
        for (path, mut body) in strict_tool_requests(first.clone()) {
            let is_chat = path == "/v1/chat/completions";
            let namespaced = body["tools"][0]["type"] == "namespace";
            let tools = if namespaced { &mut body["tools"][0]["tools"] } else { &mut body["tools"] };
            let mut added = second.clone();
            if is_chat {
                added = json!({"type":"function","function":added});
            } else {
                added["type"] = json!("function");
            }
            tools.as_array_mut().unwrap().push(added);
            let named = if is_chat {
                json!({"type":"function","function":{"name":"lookup"}})
            } else {
                json!({"type":"function","name":"lookup"})
            };
            for streaming in [false, true] {
                body["stream"] = json!(streaming);
                body["tool_choice"] = named.clone();
                for _ in 0..2 {
                    assert_openai_error(
                        post_json(&svc, path, body.clone()).await,
                        ExpectedError::Validation,
                        if namespaced {
                            "Conflicting definitions for tool 'utilities.lookup' in tools[0].tools[0] and tools[0].tools[1]: \
                             parameter schemas or strict settings differ"
                        } else {
                            "Conflicting definitions for tool 'lookup' in tools[0] and tools[1]: \
                             parameter schemas or strict settings differ"
                        },
                    ).await;
                    let tools = if namespaced { &mut body["tools"][0]["tools"] } else { &mut body["tools"] };
                    tools.as_array_mut().unwrap().reverse();
                }
            }

            if is_chat {
                body["stream"] = json!(false);
                for choice in ["auto", "required"] {
                    body["tool_choice"] = json!(choice);
                    assert_openai_error(
                        post_json(&svc, path, body.clone()).await,
                        ExpectedError::Validation,
                        "Conflicting definitions for tool 'lookup'",
                    ).await;
                }
            }
            assert!(svc.engine.take_requests().await.is_empty());

            if !namespaced {
                body["stream"] = json!(false);
                let (other, choice) = if is_chat {
                    (
                        json!({"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}),
                        json!({"type":"function","function":{"name":"weather"}}),
                    )
                } else {
                    (
                        json!({"type":"function","name":"weather","parameters":{"type":"object"}}),
                        json!({"type":"function","name":"weather"}),
                    )
                };
                body["tools"].as_array_mut().unwrap().push(other);
                body["tool_choice"] = choice;
                let response = post_json(&svc, path, body).await;
                let status = response.status();
                let body = bounded(response.text()).await.unwrap();
                assert_eq!(status, reqwest::StatusCode::OK, "{body}");
                let requests = svc.engine.take_requests().await;
                assert_eq!(requests.len(), 1);
                assert!(matches!(
                    &requests[0].inner.tool_choice,
                    Some(dynamo_protocols::types::ChatCompletionToolChoiceOption::Named(choice))
                        if choice.function.name == "weather"
                ));
            }
        }
        for request_type in [RequestType::Unary, RequestType::Stream] {
            assert_error_metrics(
                &svc,
                &Endpoint::Responses,
                &request_type,
                &[(ErrorType::Validation, 4), (ErrorType::Internal, 0)],
            );
        }
        let mut first = first;
        let mut second = second;
        first["type"] = json!("function");
        second["type"] = json!("function");
        for streaming in [false, true] {
            let response = post_json(&svc, "/v1/responses", json!({
                "model":MODEL,"input":"look up the record","stream":streaming,
                "tools":[
                    {"type":"namespace","name":"cities","description":"Cities","tools":[first]},
                    {"type":"namespace","name":"orders","description":"Orders","tools":[second]}
                ],
                "tool_choice":"auto"
            })).await;
            let status = response.status();
            let body = bounded(response.text()).await.unwrap();
            assert_eq!(status, reqwest::StatusCode::OK, "{body}");
            let requests = svc.engine.take_requests().await;
            assert_eq!(requests.len(), 1);
            let tools = requests[0].inner.tools.as_ref().unwrap();
            assert_eq!(tools.len(), 2);
            assert_ne!(tools[0].function.name, tools[1].function.name);
        }
        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    }).await;
}

#[tokio::test]
#[serial]
async fn responses_conflicts_keep_wire_paths_after_tool_selection_and_replay() {
    temp_env::async_with_vars(BASE_ENV, async {
        let svc = HarnessService::start([]).await;
        let first = json!({
            "type":"function","name":"lookup","parameters":{
                "type":"object","properties":{"city":{"type":"string"}}
            }
        });
        let second = json!({
            "type":"function","name":"lookup","parameters":{
                "type":"object","properties":{"order_id":{"type":"integer"}}
            }
        });
        let cities = json!({"type":"namespace","name":"cities","description":"Cities","tools":[first]});
        let allowed = json!({
            "type":"allowed_tools","mode":"auto",
            "tools":[{"type":"function","namespace":"orders","name":"lookup"}]
        });
        for (tools, input, locations) in [
            (
                json!([cities, {"type":"namespace","name":"orders","description":"Orders","tools":[first, second]}]),
                json!("Look up an order."),
                "tools[1].tools[0] and tools[1].tools[1]",
            ),
            (
                json!([
                    {"type":"tool_search","execution":"client","description":"Discover tools.",
                        "parameters":{"type":"object","properties":{"query":{"type":"string"}},
                            "required":["query"],"additionalProperties":false}},
                    cities,
                    {"type":"namespace","name":"orders","description":"Orders","tools":[second]}
                ]),
                json!([
                    {"role":"user","content":"Look up an order."},
                    {"type":"additional_tools","tools":[
                        {"type":"namespace","name":"orders","description":"Orders","tools":[second]}
                    ]},
                    {"type":"tool_search_call","execution":"client","call_id":"search-1","status":"completed","arguments":{"query":"order lookup"}},
                    {"type":"tool_search_output","execution":"client","call_id":"search-1","status":"completed","tools":[
                        {"type":"namespace","name":"orders","description":"Orders","tools":[first]}
                    ]}
                ]),
                "input[3].tools[0].tools[0] and input[1].tools[0].tools[0]",
            ),
        ] {
            let response = post_json(&svc, "/v1/responses", json!({
                "model":MODEL,"input":input,"tools":tools,"tool_choice":allowed
            })).await;
            assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
            let body: Value = bounded(response.json()).await.unwrap();
            let message = body["message"].as_str().unwrap();
            assert!(message.contains(&format!("Conflicting definitions for tool 'orders.lookup' in {locations}")), "{body}");
            assert!(!message.contains("orders__lookup"), "{body}");
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    }).await;
}

#[tokio::test]
#[serial]
async fn responses_backend_validation_diagnostics_remain_private() {
    temp_env::async_with_vars(BASE_ENV, async {
        let engine = Arc::new(ScriptedChatEngine::new((0..2).map(|_| {
            Err(dynamo_error(
                DynamoErrorType::InvalidArgument,
                "PRIVATE_BACKEND_DIAGNOSTIC=/srv/worker/private",
            ))
        })));
        let svc = HarnessService::start_with_engine(engine).await;
        for stream in [false, true] {
            let response = post_json(
                &svc,
                "/v1/responses",
                json!({
                    "model": MODEL, "input": "hello", "stream": stream
                }),
            )
            .await;
            assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
            let body: Value = bounded(response.json()).await.unwrap();
            assert_eq!(body["message"], "Invalid request");
            assert!(!body.to_string().contains("PRIVATE_BACKEND_DIAGNOSTIC"));
        }
        assert_eq!(svc.engine.take_requests().await.len(), 2);
        svc.shutdown().await;
    })
    .await;
}

#[derive(Clone, Copy)]
enum ExpectedError {
    Validation,
    NotImplemented,
    UnsupportedContent,
    DeadlineExceeded,
}

impl ExpectedError {
    fn status(self) -> reqwest::StatusCode {
        match self {
            Self::Validation => reqwest::StatusCode::BAD_REQUEST,
            Self::NotImplemented => reqwest::StatusCode::BAD_REQUEST,
            Self::UnsupportedContent => reqwest::StatusCode::BAD_REQUEST,
            Self::DeadlineExceeded => reqwest::StatusCode::TOO_MANY_REQUESTS,
        }
    }

    fn anthropic_type(self) -> &'static str {
        match self {
            Self::Validation => "invalid_request_error",
            Self::NotImplemented => "invalid_request_error",
            Self::UnsupportedContent => "invalid_request_error",
            Self::DeadlineExceeded => "rate_limit_error",
        }
    }
}

async fn assert_openai_error(response: reqwest::Response, expected: ExpectedError, message: &str) {
    let status = expected.status();
    assert_eq!(response.status(), status);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["code"].as_u64(), Some(u64::from(status.as_u16())));
    assert!(
        body["message"].as_str().is_some_and(|actual| actual
            .to_ascii_lowercase()
            .contains(&message.to_ascii_lowercase())),
        "unexpected OpenAI error body: {body}"
    );
}

async fn assert_anthropic_error(
    response: reqwest::Response,
    expected: ExpectedError,
    message: &str,
) {
    assert_eq!(response.status(), expected.status());
    let request_id = response.headers()["request-id"]
        .to_str()
        .unwrap()
        .to_owned();
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["request_id"], request_id);
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], expected.anthropic_type());
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|actual| actual.contains(message)),
        "unexpected Anthropic error body: {body}"
    );
}

async fn assert_anthropic_status(
    response: reqwest::Response,
    status: reqwest::StatusCode,
    error_type: &str,
    message: &str,
) {
    assert_eq!(response.status(), status);
    assert_eq!(response.headers()["content-type"], "application/json");
    let request_id = response.headers()["request-id"]
        .to_str()
        .unwrap()
        .to_owned();
    assert!(!request_id.is_empty());
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["request_id"], request_id);
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], error_type);
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|actual| actual.contains(message)),
        "unexpected Anthropic error body: {body}"
    );
}

#[tokio::test]
#[serial]
async fn invalid_anthropic_cache_salt_is_rejected_when_nvext_is_disabled() {
    temp_env::async_with_vars(nvext_disabled_env(), async {
        let svc = HarnessService::start(Vec::new()).await;
        for streaming in [false, true] {
            let response = post_json(
                &svc,
                "/v1/messages",
                json!({
                    "model": MODEL,
                    "max_tokens": 16,
                    "stream": streaming,
                    "messages": [{"role": "user", "content": "ping"}],
                    "nvext": {
                        "cache_salt": 42,
                        "agent_hints": {"priority": 5}
                    }
                }),
            )
            .await;

            assert_anthropic_error(
                response,
                ExpectedError::Validation,
                "invalid nvext.cache_salt: expected a string or null",
            )
            .await;
            let request_type = if streaming {
                RequestType::Stream
            } else {
                RequestType::Unary
            };
            assert_error_metrics(
                &svc,
                &Endpoint::AnthropicMessages,
                &request_type,
                &[(ErrorType::Validation, 1), (ErrorType::Internal, 0)],
            );
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

fn assert_error_metrics(
    svc: &HarnessService,
    endpoint: &Endpoint,
    request_type: &RequestType,
    expected: &[(ErrorType, u64)],
) {
    assert_error_metrics_for_model(svc, MODEL, endpoint, request_type, expected);
}

fn assert_error_metrics_for_model(
    svc: &HarnessService,
    model: &str,
    endpoint: &Endpoint,
    request_type: &RequestType,
    expected: &[(ErrorType, u64)],
) {
    for (error_type, expected) in expected {
        assert_eq!(
            svc.metrics.get_request_counter(
                model,
                endpoint,
                request_type,
                &Status::Error,
                error_type,
            ),
            *expected,
            "unexpected {error_type:?} count for {endpoint}/{request_type}"
        );
    }
}

/// A router deadline rejection reaches the Anthropic surface as HTTP 429
/// `rate_limit_error` with the `Cancelled` metric label, the same contract as
/// the OpenAI surface, rather than falling through to a 500 `api_error`.
#[tokio::test]
#[serial]
async fn anthropic_deadline_exceeded_maps_to_rate_limit_error_with_cancelled_metric() {
    temp_env::async_with_vars(BASE_ENV, async {
        let error = DynamoError::builder()
            .error_type(DynamoErrorType::DeadlineExceeded)
            .reason(
                dynamo_runtime::error::ErrorReason::new("router.queue_deadline_exceeded").unwrap(),
            )
            .message("internal deadline detail")
            .build();
        let svc = HarnessService::start_with_generate_error(error).await;

        let response = post_json(
            &svc,
            "/v1/messages",
            json!({
                "model": MODEL,
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "ping"}]
            }),
        )
        .await;

        assert_anthropic_error(
            response,
            ExpectedError::DeadlineExceeded,
            "request deadline exceeded",
        )
        .await;
        assert_error_metrics(
            &svc,
            &Endpoint::AnthropicMessages,
            &RequestType::Unary,
            &[
                (ErrorType::Cancelled, 1),
                (ErrorType::Overload, 0),
                (ErrorType::Internal, 0),
            ],
        );
        svc.shutdown().await;
    })
    .await;
}

fn tool_name_requests(name: &str) -> [(&'static str, Value, bool); 3] {
    [
        (
            "/v1/messages",
            json!({
                "model": MODEL,
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "ping"}],
                "tools": [{
                    "name": name,
                    "input_schema": {"type": "object", "properties": {}}
                }]
            }),
            true,
        ),
        (
            "/v1/responses",
            json!({
                "model": MODEL,
                "input": "ping",
                "tools": [{
                    "type": "function",
                    "name": name,
                    "parameters": {"type": "object", "properties": {}}
                }]
            }),
            false,
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "ping"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": name,
                        "parameters": {"type": "object", "properties": {}}
                    }
                }]
            }),
            false,
        ),
    ]
}

fn strict_tool_requests(function: Value) -> [(&'static str, Value); 3] {
    let mut flat = function.clone();
    flat["type"] = json!("function");
    [
        (
            "/v1/chat/completions",
            json!({
                "model": MODEL, "messages": [{"role": "user", "content": "ping"}],
                "tools": [{"type": "function", "function": function}]
            }),
        ),
        (
            "/v1/responses",
            json!({
                "model": MODEL, "input": "ping", "tools": [flat]
            }),
        ),
        (
            "/v1/responses",
            json!({
                "model": MODEL, "input": "ping", "tools": [{
                    "type": "namespace", "name": "utilities", "description": "Utility functions",
                    "tools": [flat]
                }]
            }),
        ),
    ]
}

#[tokio::test]
#[serial]
async fn strict_tool_schema_rejected_before_dispatch() {
    temp_env::async_with_vars(BASE_ENV, async {
        let svc = HarnessService::start(Vec::new()).await;
        for (path, body) in strict_tool_requests(json!({
            "name": "search", "strict": true, "parameters": {
                "type": "object", "properties": {"query": {"type": "string", "minLength": 1}}
            }
        })) {
            for stream in [false, true] {
                for choice in [
                    json!("auto"),
                    json!("none"),
                    json!({
                        "type": "allowed_tools", "mode": "auto",
                        "tools": [{"type": "function", "name": "retained"}]
                    }),
                ] {
                    if choice.is_object() && path != "/v1/responses" {
                        continue;
                    }
                    let mut body = body.clone();
                    body["stream"] = json!(stream);
                    if choice.is_object() {
                        body["tools"].as_array_mut().unwrap().push(json!({
                            "type": "function", "name": "retained"
                        }));
                    }
                    body["tool_choice"] = choice;
                    let response = post_json(&svc, path, body).await;
                    assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
                    let error: Value = bounded(response.json()).await.unwrap();
                    assert_eq!(error["code"], 400);
                    assert_eq!(error["type"], "Bad Request");
                    let message = error["message"].as_str().unwrap();
                    let prefix = if path == "/v1/responses" {
                        "Failed to convert responses request: "
                    } else {
                        "Validation: "
                    };
                    assert!(message.starts_with(prefix), "{message}");
                    assert!(
                        message.contains("Invalid schema for function 'search': In context="),
                        "{message}"
                    );
                    assert!(message.contains("additionalProperties"), "{message}");
                    assert!(svc.engine.take_requests().await.is_empty());
                }
            }
        }
        for request_type in [RequestType::Unary, RequestType::Stream] {
            assert_error_metrics(
                &svc,
                &Endpoint::Responses,
                &request_type,
                &[(ErrorType::Validation, 6), (ErrorType::Internal, 0)],
            );
        }
        svc.shutdown().await;
    })
    .await;
}

// Beam route: the handler normalizes the request from the parsing options of the engine
// it then dispatches to, and does so before generic validation, which would otherwise
// reject the shape being normalized: a legacy `builtin_tools` declaration with
// `tool_choice: "required"` and no top-level `tools`. A `strict` tool whose schema is
// outside OpenAI's strict subset stays rejected on every route, Beam included.
#[tokio::test]
#[serial]
async fn beam_request_normalization_precedes_generic_validation() {
    let noncompliant_strict = json!({
        "model": MODEL, "messages": [{"role": "user", "content": "ping"}],
        "tools": [{"type": "function", "function": {
            "name": "search", "strict": true, "parameters": {
                "type": "object", "properties": {"query": {"type": "string", "minLength": 1}}
            }
        }}]
    });
    let legacy_builtin_required = json!({
        "model": MODEL, "messages": [{"role": "user", "content": "ping"}],
        "tool_choice": "required",
        "chat_template_kwargs": {"builtin_tools": [{
            "name": "lookup", "parameters": {"type": "object", "properties": {}}
        }]}
    });
    temp_env::async_with_vars(BASE_ENV, async {
        // Control: without the Beam parsers, generic validation rejects both shapes.
        let svc = HarnessService::start(Vec::new()).await;
        for (case, body) in [
            ("noncompliant strict", &noncompliant_strict),
            ("legacy builtin_tools", &legacy_builtin_required),
        ] {
            for stream in [false, true] {
                let mut body = body.clone();
                body["stream"] = json!(stream);
                let response = post_json(&svc, "/v1/chat/completions", body).await;
                assert_eq!(
                    response.status(),
                    reqwest::StatusCode::BAD_REQUEST,
                    "{case} stream={stream} must be rejected off the Beam route"
                );
                assert!(svc.engine.take_requests().await.is_empty());
            }
        }
        svc.shutdown().await;

        let script = load_agent_fixture("text.sse").await.unwrap();
        let mut card = dynamo_model_card::model_card::ModelDeploymentCard::with_name_only(MODEL);
        card.runtime_config.tool_call_parser = Some("beam".to_string());
        card.runtime_config.reasoning_parser = Some("beam".to_string());
        let engine = Arc::new(ScriptedChatEngine::new(
            std::iter::repeat_n(script, 2).map(Ok),
        ));
        let svc = HarnessService::start_with_engine_and_card(engine, card).await;
        for stream in [false, true] {
            let mut body = noncompliant_strict.clone();
            body["stream"] = json!(stream);
            let response = post_json(&svc, "/v1/chat/completions", body).await;
            assert_eq!(
                response.status(),
                reqwest::StatusCode::BAD_REQUEST,
                "noncompliant strict stream={stream} must be rejected on the Beam route"
            );
            assert!(svc.engine.take_requests().await.is_empty());

            let mut body = legacy_builtin_required.clone();
            body["stream"] = json!(stream);
            let response = post_json(&svc, "/v1/chat/completions", body).await;
            let status = response.status();
            let text = bounded(response.text()).await.unwrap_or_default();
            assert_eq!(
                status,
                reqwest::StatusCode::OK,
                "legacy builtin_tools stream={stream}: {text}"
            );
            let requests = svc.engine.take_requests().await;
            assert_eq!(requests.len(), 1, "stream={stream} dispatches once");
            let tools = requests[0].inner.tools.as_ref().unwrap();
            assert_eq!(tools.len(), 1);
            assert_eq!(tools[0].function.name, "lookup", "promoted into tools");
        }
        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    })
    .await;
}

// The process-wide startup policy needs a fresh process for opt-in cases.
async fn run_compatibility_subprocess(test_name: &str) -> bool {
    const CHILD: &str = "DYNAMO_STRICT_SCHEMA_TEST_CHILD";
    if std::env::var(CHILD).as_deref() == Ok(test_name) {
        return false;
    }
    let output = tokio::time::timeout(
        Duration::from_secs(45),
        tokio::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test_name, "--nocapture"])
            .env(CHILD, test_name)
            .env(DYN_DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION, "1")
            .kill_on_drop(true)
            .output(),
    )
    .await
    .expect("compatibility subprocess must finish")
    .unwrap();
    assert!(
        output.status.success(),
        "compatibility subprocess failed: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed"),
        "subprocess must execute the selected test: {}",
        String::from_utf8_lossy(&output.stdout),
    );
    true
}

#[tokio::test]
#[serial]
async fn strict_tool_schema_compatibility_preserves_submitted_functions_across_adapters() {
    let parameters = json!({
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "value": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
            "options": {
                "type": "object",
                "properties": {"limit": {"type": "integer", "default": 5}}
            }
        },
        "required": ["query"],
        "additionalProperties": false
    });
    if run_compatibility_subprocess(
        "strict_tool_schema_compatibility_preserves_submitted_functions_across_adapters",
    )
    .await
    {
        temp_env::async_with_vars(BASE_ENV, async {
            let svc = HarnessService::start(Vec::new()).await;
            temp_env::async_with_vars(
                [(DYN_DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION, Some("1"))],
                async {
                    let response = post_json(
                        &svc,
                        "/v1/messages",
                        json!({
                            "model": MODEL, "max_tokens": 64,
                            "messages": [{"role": "user", "content": "ping"}],
                            "tools": [{"name": "search", "strict": true, "input_schema": parameters}]
                        }),
                    )
                    .await;
                    assert_anthropic_error(response, ExpectedError::Validation, "must include property").await;
                    assert!(svc.engine.take_requests().await.is_empty());
                },
            )
            .await;
            svc.shutdown().await;
        })
        .await;
        return;
    }

    let function = json!({"name": "search", "strict": true, "parameters": parameters});
    let mut requests = strict_tool_requests(function).to_vec();
    requests.push((
        "/v1/messages",
        json!({
            "model": MODEL, "max_tokens": 64,
            "messages": [{"role": "user", "content": "ping"}],
            "tools": [{"name": "search", "strict": true, "input_schema": parameters}]
        }),
    ));

    let script = load_agent_fixture("text.sse").await.unwrap();
    let mut env = BASE_ENV;
    env.iter_mut()
        .find(|(name, _)| *name == DYN_DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION)
        .unwrap()
        .1 = Some("1");
    temp_env::async_with_vars(env, async {
        let svc = HarnessService::start(vec![script; requests.len()]).await;
        temp_env::async_with_vars(
            [(DYN_DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION, None::<&str>)],
            async {
                for (path, body) in requests {
                    let response = post_json(&svc, path, body).await;
                    assert_eq!(response.status(), reqwest::StatusCode::OK);
                    bounded(response.bytes()).await.unwrap();
                    let requests = svc.engine.take_requests().await;
                    assert_eq!(requests.len(), 1);
                    let tools = requests[0].inner.tools.as_ref().unwrap();
                    assert_eq!(tools.len(), 1);
                    assert_eq!(tools[0].function.name, "search");
                    assert_eq!(tools[0].function.strict, Some(true));
                    assert_eq!(tools[0].function.parameters.as_ref(), Some(&parameters));
                }
            },
        )
        .await;
        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn strict_tool_schema_compatibility_retains_basic_validation() {
    if run_compatibility_subprocess("strict_tool_schema_compatibility_retains_basic_validation")
        .await
    {
        return;
    }
    let mut env = BASE_ENV;
    env.iter_mut()
        .find(|(name, _)| *name == DYN_DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION)
        .unwrap()
        .1 = Some("1");
    temp_env::async_with_vars(env, async {
        let svc = HarnessService::start(Vec::new()).await;
        for (function, message) in [
            (
                json!({"name": "invalid name", "strict": true, "parameters": {}}),
                "invalid name",
            ),
            (
                json!({"name": "search", "strict": true, "parameters": []}),
                "must be a JSON Schema object",
            ),
        ] {
            for (path, body) in strict_tool_requests(function) {
                let response = post_json(&svc, path, body).await;
                assert_openai_error(response, ExpectedError::Validation, message).await;
            }
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn strict_tool_schema_diagnostics_are_bounded() {
    temp_env::async_with_vars(BASE_ENV, async {
        let svc = HarnessService::start(Vec::new()).await;
        let name = "x".repeat(1 << 20);
        for (path, body) in strict_tool_requests(json!({
            "name": "search", "strict": true, "parameters": {
                "type": "object", "additionalProperties": false, "properties": {name: true}
            }
        })) {
            for stream in [false, true] {
                let mut body = body.clone();
                body["stream"] = json!(stream);
                let response = post_json(&svc, path, body).await;
                assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
                let bytes = bounded(response.bytes()).await.unwrap();
                assert!(bytes.len() <= 4096, "error body is {} bytes", bytes.len());
                let error: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(error["code"], 400);
                let message = error["message"].as_str().unwrap();
                assert!(message.contains("In context=#/required"));
                assert!(message.contains("must include property"));
                assert!(message.contains("..."));
                assert!(svc.engine.take_requests().await.is_empty());
            }
        }
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn strict_tool_schema_reference_chain_completes() {
    temp_env::async_with_vars(BASE_ENV, async {
        let count = 16_000;
        let mut definitions = serde_json::Map::new();
        for i in 0..count {
            definitions.insert(
                format!("n{i:05}"),
                json!({"type": "object", "$ref": format!("#/$defs/n{:05}", i + 1)}),
            );
        }
        definitions.insert(
            format!("n{count:05}"),
            json!({"type": "object", "additionalProperties": false}),
        );
        let parameters = json!({"$ref": "#/$defs/n00000", "$defs": definitions});
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start(vec![script]).await;
        let started = Instant::now();
        let response = post_json(
            &svc,
            "/v1/responses",
            json!({
                "model": MODEL, "input": "ping", "tools": [{
                    "type": "function", "name": "search", "strict": true, "parameters": parameters
                }]
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        bounded(response.bytes()).await.unwrap();
        assert!(
            started.elapsed() < HTTP_TIMEOUT,
            "reference-chain request exceeded HTTP_TIMEOUT"
        );
        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 1);
        assert!(
            requests[0].inner.tools.as_ref().unwrap()[0]
                .function
                .parameters
                .as_ref()
                == Some(&parameters)
        );
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn strict_tool_schema_acceptance_preserves_submitted_functions() {
    temp_env::async_with_vars(BASE_ENV, async {
        let valid = json!({"type": "object", "properties": {"query": {"type": "string", "minLength": 1}}, "required": ["query"], "additionalProperties": false});
        let loose = json!({"type": "object", "properties": {"query": {"type": "string"}}});
        let mut functions = vec![json!({"name": "search", "strict": true, "parameters": valid})];
        for strict in [None, Some(json!(false))] {
            let mut function = json!({"name": "search", "parameters": loose});
            if let Some(strict) = strict { function["strict"] = strict; }
            functions.push(function);
        }
        functions.push(json!({"name": "search", "strict": true}));
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start(vec![script; functions.len() * 6]).await;
        for function in functions {
            for (path, body) in strict_tool_requests(function.clone()) {
                for stream in [false, true] {
                    let mut body = body.clone();
                    body["stream"] = json!(stream);
                    let response = post_json(&svc, path, body).await;
                    assert_eq!(response.status(), reqwest::StatusCode::OK);
                    bounded(response.bytes()).await.unwrap();
                    let requests = svc.engine.take_requests().await;
                    assert_eq!(requests.len(), 1);
                    let tools = requests[0].inner.tools.as_ref().unwrap();
                    assert_eq!(tools.len(), 1);
                    let actual = &tools[0].function;
                    assert_eq!(actual.name, "search");
                    assert_eq!(actual.strict, function["strict"].as_bool());
                    assert_eq!(actual.parameters.as_ref(), function.get("parameters"));
                }
            }
        }
        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    }).await;
}

fn dynamo_error(error_type: DynamoErrorType, message: &str) -> anyhow::Error {
    anyhow::Error::new(
        DynamoError::builder()
            .error_type(error_type)
            .message(message)
            .build(),
    )
}

fn backend_error_script(status: reqwest::StatusCode, message: &str) -> Script {
    vec![Annotated::<NvCreateChatCompletionStreamResponse> {
        data: None,
        id: None,
        event: Some("error".to_string()),
        comment: Some(vec![
            json!({
                "message": message,
                "code": status.as_u16(),
            })
            .to_string(),
        ]),
        error: None,
    }]
}

#[tokio::test]
#[serial]
async fn responses_conversion_distinguishes_invalid_from_unsupported() {
    temp_env::async_with_vars(BASE_ENV, async {
        let svc = HarnessService::start(Vec::new()).await;

        for (stream, content, expected, message) in [
            (
                true,
                json!({"type": "input_image", "file_id": "file_123"}),
                ExpectedError::UnsupportedContent,
                "image input by file_id",
            ),
            (
                false,
                json!({
                    "type": "input_file",
                    "file_url": "https://example.com/report.pdf"
                }),
                ExpectedError::UnsupportedContent,
                "file input content",
            ),
            (
                false,
                json!({"type": "input_image"}),
                ExpectedError::Validation,
                "requires file_id or image_url",
            ),
            (
                true,
                json!({"type": "input_file"}),
                ExpectedError::Validation,
                "requires exactly one of file_data, file_id, or file_url",
            ),
        ] {
            let response = post_json(
                &svc,
                "/v1/responses",
                json!({
                    "model": MODEL,
                    "stream": stream,
                    "input": [{"role": "user", "content": [content]}]
                }),
            )
            .await;
            assert_openai_error(response, expected, message).await;
        }

        for request_type in [RequestType::Unary, RequestType::Stream] {
            assert_error_metrics(
                &svc,
                &Endpoint::Responses,
                &request_type,
                &[
                    (ErrorType::NotImplemented, 1),
                    (ErrorType::Validation, 1),
                    (ErrorType::Internal, 0),
                ],
            );
        }

        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn anthropic_tools_reject_unsupported_and_malformed_definitions() {
    temp_env::async_with_vars(BASE_ENV, async {
        let svc = HarnessService::start(Vec::new()).await;

        for (stream, tool_choice) in [
            (false, None),
            (true, Some(json!({"type": "tool", "name": "web_search"}))),
        ] {
            let mut body = json!({
                "model": MODEL,
                "max_tokens": 16,
                "stream": stream,
                "messages": [{"role": "user", "content": "ping"}],
                "tools": [{
                    "type": "web_search_20260209",
                    "name": "web_search"
                }]
            });
            if let Some(tool_choice) = tool_choice {
                body["tool_choice"] = tool_choice;
            }
            let response = post_json(&svc, "/v1/messages", body).await;
            assert_anthropic_error(
                response,
                ExpectedError::NotImplemented,
                "server tool type \"web_search_20260209\" is not supported",
            )
            .await;
        }

        let response = post_json(
            &svc,
            "/v1/messages",
            json!({
                    "model": MODEL,
                    "max_tokens": 16,
                    "stream": false,
                    "messages": [{"role": "user", "content": "ping"}],
                    "tools": [{"name": "get_weather"}]
            }),
        )
        .await;
        assert_anthropic_error(
            response,
            ExpectedError::Validation,
            "tools[0].input_schema: field required",
        )
        .await;

        for request_type in [RequestType::Unary, RequestType::Stream] {
            let validation = match &request_type {
                RequestType::Unary => 1,
                RequestType::Stream => 0,
            };
            assert_error_metrics(
                &svc,
                &Endpoint::AnthropicMessages,
                &request_type,
                &[
                    (ErrorType::NotImplemented, 1),
                    (ErrorType::Validation, validation),
                    (ErrorType::Internal, 0),
                ],
            );
        }

        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn anthropic_named_tool_choice_requires_a_name_before_dispatch() {
    temp_env::async_with_vars(BASE_ENV, async {
        let script = load_agent_fixture("fragmented-tool.sse").await.unwrap();
        let svc = HarnessService::start([script]).await;
        let mut body = json!({
            "model": MODEL,
            "max_tokens": 64,
            "stream": true,
            "messages": [{"role": "user", "content": "List the current directory."}],
            "tools": [
                {"name": "list_directory", "input_schema": {
                    "type": "object", "properties": {"path": {"type": "string"}}
                }},
                {"name": "get_weather", "input_schema": {
                    "type": "object", "properties": {"city": {"type": "string"}}
                }}
            ],
            "tool_choice": {"type": "tool"}
        });

        let response = post_json(&svc, "/v1/messages", body.clone()).await;
        assert_anthropic_error(response, ExpectedError::Validation, "tool_choice.name").await;
        assert!(svc.engine.take_requests().await.is_empty());

        body["tool_choice"]["name"] = json!("list_directory");
        let response = post_json(&svc, "/v1/messages", body).await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        bounded(response.bytes()).await.unwrap();
        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 1);
        assert_eq!(
            serde_json::to_value(&requests[0].inner.tool_choice).unwrap(),
            json!({"type": "function", "function": {"name": "list_directory"}})
        );
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn anthropic_backend_error_events_record_status_classification() {
    temp_env::async_with_vars(BASE_ENV, async {
        let overload_status = reqwest::StatusCode::from_u16(529).unwrap();
        let cancelled_status = reqwest::StatusCode::from_u16(499).unwrap();
        let engine = Arc::new(ScriptedChatEngine::new(
            [
                backend_error_script(cancelled_status, "backend cancellation context"),
                backend_error_script(reqwest::StatusCode::SERVICE_UNAVAILABLE, "worker offline"),
                backend_error_script(reqwest::StatusCode::TOO_MANY_REQUESTS, "rate limited"),
                backend_error_script(overload_status, "pool overloaded"),
                backend_error_script(reqwest::StatusCode::NOT_FOUND, "missing backend model"),
                backend_error_script(reqwest::StatusCode::BAD_REQUEST, "bad backend request"),
                backend_error_script(reqwest::StatusCode::INTERNAL_SERVER_ERROR, "backend panic"),
            ]
            .into_iter()
            .map(Ok),
        ));
        let svc = HarnessService::start_with_engine(engine).await;

        for (status, error_type, message) in [
            (cancelled_status, "api_error", "Request cancelled"),
            (
                reqwest::StatusCode::SERVICE_UNAVAILABLE,
                "overloaded_error",
                "Internal server error",
            ),
            (
                reqwest::StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "Too Many Requests",
            ),
            (overload_status, "overloaded_error", "Internal server error"),
            (
                reqwest::StatusCode::NOT_FOUND,
                "not_found_error",
                "Not Found",
            ),
            (
                reqwest::StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "Bad Request",
            ),
            (
                reqwest::StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "Internal server error",
            ),
        ] {
            let response = post_json(
                &svc,
                "/v1/messages",
                json!({
                    "model": MODEL,
                    "max_tokens": 16,
                    "stream": false,
                    "messages": [{"role": "user", "content": "ping"}]
                }),
            )
            .await;
            assert_anthropic_status(response, status, error_type, message).await;
        }

        assert_error_metrics(
            &svc,
            &Endpoint::AnthropicMessages,
            &RequestType::Unary,
            &[
                (ErrorType::Cancelled, 1),
                (ErrorType::Unavailable, 1),
                (ErrorType::Overload, 2),
                (ErrorType::NotFound, 1),
                (ErrorType::Validation, 1),
                (ErrorType::Internal, 1),
            ],
        );

        assert_eq!(svc.engine.take_requests().await.len(), 7);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn anthropic_handler_errors_record_classification_with_response() {
    temp_env::async_with_vars(BASE_ENV, async {
        let mut failures = Vec::new();
        for _ in 0..2 {
            failures.extend([
                dynamo_error(DynamoErrorType::ResourceExhausted, "too busy"),
                dynamo_error(DynamoErrorType::Unavailable, "no worker"),
                dynamo_error(DynamoErrorType::Cancelled, "client went away"),
                dynamo_error(DynamoErrorType::InvalidArgument, "bad backend input"),
                anyhow::anyhow!("generation failed"),
            ]);
        }
        let engine = Arc::new(ScriptedChatEngine::new(
            failures.into_iter().map(Err::<Script, _>),
        ));
        let svc = HarnessService::start_with_engine(engine).await;

        for (stream, request_type) in [(false, RequestType::Unary), (true, RequestType::Stream)] {
            for (status, error_type, message) in [
                (
                    reqwest::StatusCode::from_u16(529).unwrap(),
                    "overloaded_error",
                    "Service temporarily overloaded",
                ),
                (
                    reqwest::StatusCode::SERVICE_UNAVAILABLE,
                    "overloaded_error",
                    "Service temporarily unavailable",
                ),
                (
                    reqwest::StatusCode::from_u16(499).unwrap(),
                    "api_error",
                    "Request cancelled",
                ),
                (
                    reqwest::StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "Invalid request",
                ),
                (
                    reqwest::StatusCode::INTERNAL_SERVER_ERROR,
                    "api_error",
                    "Internal server error",
                ),
            ] {
                let response = post_json(
                    &svc,
                    "/v1/messages",
                    json!({
                        "model": MODEL,
                        "max_tokens": 16,
                        "stream": stream,
                        "messages": [{"role": "user", "content": "ping"}]
                    }),
                )
                .await;
                assert_anthropic_status(response, status, error_type, message).await;
            }

            let response = post_json(
                &svc,
                "/v1/messages",
                json!({
                    "model": "missing-model",
                    "max_tokens": 16,
                    "stream": stream,
                    "messages": [{"role": "user", "content": "ping"}]
                }),
            )
            .await;
            assert_anthropic_status(
                response,
                reqwest::StatusCode::NOT_FOUND,
                "not_found_error",
                "Model 'missing-model' not found",
            )
            .await;

            for (fields, diagnostic) in [
                (format!(r#""model":"{MODEL}","model":"{MODEL}","messages":[{{"role":"user","content":"ping"}}]"#), "duplicate field"),
                (format!(r#""model":"{MODEL}","messages":[{{"role":"invalid","content":"ping"}}]"#), "messages[0].role"),
                (format!(r#""model":"{MODEL}","messages":[{{"role":"user","content":"ping"}}],"metadata":true"#), "metadata"),
                (format!(r#""model":"{MODEL}","messages":[{{"role":"user","content":"ping"}}],"metadata":{{"extra":1e999}}"#), "metadata"),
            ] {
                let response = svc.client.post(format!("{}/v1/messages", svc.base_url))
                    .header("content-type", "application/json")
                    .body(format!("{{{fields},\"max_tokens\":16,\"stream\":{stream}}}"))
                    .send().await.unwrap();
                assert_anthropic_status(response, reqwest::StatusCode::BAD_REQUEST, "invalid_request_error", diagnostic).await;
            }

            assert_error_metrics(
                &svc,
                &Endpoint::AnthropicMessages,
                &request_type,
                &[
                    (ErrorType::Overload, 1),
                    (ErrorType::Unavailable, 1),
                    (ErrorType::Cancelled, 1),
                    (ErrorType::Validation, 5),
                    (ErrorType::Internal, 1),
                ],
            );
            assert_error_metrics_for_model(
                &svc,
                UNKNOWN_METRIC_MODEL,
                &Endpoint::AnthropicMessages,
                &request_type,
                &[(ErrorType::NotFound, 1)],
            );
            assert_error_metrics(
                &svc,
                &Endpoint::AnthropicMessages,
                &request_type,
                &[(ErrorType::NotFound, 0)],
            );
        }

        assert_eq!(svc.engine.take_requests().await.len(), 10);
        svc.shutdown().await;
    })
    .await;
}

/// Invalid keys must produce HTTP 400 before generation, including before HTTP
/// 200 streaming headers can be committed for a streaming request.
#[tokio::test]
#[serial]
async fn completion_endpoints_reject_invalid_logit_bias_keys() {
    temp_env::async_with_vars(BASE_ENV, async {
        let svc = HarnessService::start(Vec::new()).await;

        for stream in [false, true] {
            for (path, body) in [
                (
                    "/v1/chat/completions",
                    json!({
                        "model": MODEL,
                        "messages": [{"role": "user", "content": "ping"}],
                        "stream": stream,
                        "logit_bias": {"not-a-token": 1.0}
                    }),
                ),
                (
                    "/v1/completions",
                    json!({
                        "model": MODEL,
                        "prompt": "ping",
                        "stream": stream,
                        "logit_bias": {"not-a-token": 1.0}
                    }),
                ),
            ] {
                let response = post_json(&svc, path, body).await;
                assert_openai_error(
                    response,
                    ExpectedError::Validation,
                    "Logit bias key must be a non-negative 32-bit integer token id",
                )
                .await;
            }
        }

        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

/// A model whose workers publish `max_logprobs` takes log-probability counts
/// up to that limit instead of 20. Chat and completions refuse a larger count
/// before the engine sees it; responses lowers it and reports the lowered value.
#[tokio::test]
#[serial]
async fn published_max_logprobs_sets_the_models_logprobs_limit() {
    temp_env::async_with_vars(BASE_ENV, async {
        let chat = |top_logprobs: u8| {
            json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "ping"}],
                "logprobs": true,
                "top_logprobs": top_logprobs
            })
        };

        // Nothing published: the limit stays at 20.
        let svc = HarnessService::start(Vec::new()).await;
        let response = post_json(&svc, "/v1/chat/completions", chat(32)).await;
        assert_openai_error(
            response,
            ExpectedError::Validation,
            "Top_logprobs must be between 0 and 20, got 32",
        )
        .await;
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;

        let script = load_agent_fixture("text.sse").await.unwrap();
        let engine = Arc::new(ScriptedChatEngine::new(vec![script; 2].into_iter().map(Ok)));
        let mut card = ModelDeploymentCard::with_name_only(MODEL);
        card.runtime_config
            .runtime_data
            .insert(MAX_LOGPROBS_RUNTIME_KEY.to_string(), json!(32));
        let svc = HarnessService::start_with_engine_and_card(engine, card).await;

        // At the published limit: the count reaches the engine unchanged.
        let response = post_json(&svc, "/v1/chat/completions", chat(32)).await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        bounded(response.bytes()).await.unwrap();
        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].inner.top_logprobs, Some(32));

        // Above it: refused before the engine, and the message names the limit.
        let response = post_json(&svc, "/v1/chat/completions", chat(33)).await;
        assert_openai_error(
            response,
            ExpectedError::Validation,
            "Top_logprobs must be between 0 and 32, got 33",
        )
        .await;
        assert!(svc.engine.take_requests().await.is_empty());

        // Completions checks `logprobs` against the same published limit.
        let response = post_json(
            &svc,
            "/v1/completions",
            json!({"model": MODEL, "prompt": "ping", "logprobs": 33}),
        )
        .await;
        assert_openai_error(
            response,
            ExpectedError::Validation,
            "Logprobs must be between 0 and 32, got 33",
        )
        .await;

        // Responses lowers an over-limit count to the published limit and echoes it.
        let response = post_json(
            &svc,
            "/v1/responses",
            json!({
                "model": MODEL,
                "input": "ping",
                "include": ["message.output_text.logprobs"],
                "top_logprobs": 40
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let body: Value = bounded(response.json()).await.unwrap();
        assert_eq!(body["top_logprobs"], json!(32));
        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].inner.logprobs, Some(true));
        assert_eq!(requests[0].inner.top_logprobs, Some(32));

        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    })
    .await;
}

// `reqwest::send` completes when response headers arrive. A 400 for `stream: true`
// proves converted-request validation ran before the HTTP 200 SSE response was committed.
#[tokio::test]
#[serial]
async fn converted_validation_errors_are_returned_before_streaming_headers() {
    temp_env::async_with_vars(BASE_ENV, async {
        let svc = HarnessService::start(Vec::new()).await;

        for (stream, field) in [
            (false, json!({"top_p": 2.0})),
            (true, json!({"temperature": 3.0})),
        ] {
            let mut body = json!({"model": MODEL, "input": "ping", "stream": stream});
            body.as_object_mut()
                .unwrap()
                .extend(field.as_object().unwrap().clone());
            let response = post_json(&svc, "/v1/responses", body).await;
            assert_openai_error(response, ExpectedError::Validation, "must be").await;
        }

        for (stream, field) in [
            (false, json!({"temperature": 3.0})),
            (true, json!({"top_p": 2.0})),
        ] {
            let mut body = json!({
                "model": MODEL,
                "max_tokens": 16,
                "stream": stream,
                "messages": [{"role": "user", "content": "ping"}]
            });
            body.as_object_mut()
                .unwrap()
                .extend(field.as_object().unwrap().clone());
            let response = post_json(&svc, "/v1/messages", body).await;
            assert_anthropic_error(response, ExpectedError::Validation, "must be").await;
        }

        for endpoint in [Endpoint::Responses, Endpoint::AnthropicMessages] {
            for request_type in [RequestType::Unary, RequestType::Stream] {
                assert_error_metrics(
                    &svc,
                    &endpoint,
                    &request_type,
                    &[(ErrorType::Validation, 1), (ErrorType::Internal, 0)],
                );
            }
        }

        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn responses_auto_tool_choice_without_tools_reaches_backend() {
    temp_env::async_with_vars(BASE_ENV, async {
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start(vec![script; 4]).await;

        for tools in [Value::Null, json!([])] {
            for stream in [false, true] {
                let mut body = json!({
                    "model": MODEL,
                    "input": "ping",
                    "tool_choice": "auto",
                    "stream": stream
                });
                if !tools.is_null() {
                    body["tools"] = tools.clone();
                }
                let response = post_json(&svc, "/v1/responses", body).await;
                assert_eq!(response.status(), reqwest::StatusCode::OK);
                bounded(response.bytes()).await.unwrap();

                let requests = svc.engine.take_requests().await;
                assert_eq!(requests.len(), 1);
                assert!(requests[0].inner.tools.is_none());
                assert!(requests[0].inner.tool_choice.is_none());
            }
        }

        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn responses_reject_empty_input_and_required_tool_choice_without_tools() {
    temp_env::async_with_vars(BASE_ENV, async {
        let svc = HarnessService::start(Vec::new()).await;

        for (body, message) in [
            (
                json!({"model": MODEL, "input": [], "max_tokens": 10}),
                "messages",
            ),
            (
                json!({
                    "model": MODEL,
                    "input": "ping",
                    "tools": [],
                    "tool_choice": "required"
                }),
                "tool_choice is \"required\"",
            ),
        ] {
            let response = post_json(&svc, "/v1/responses", body).await;
            assert_openai_error(response, ExpectedError::Validation, message).await;
        }

        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

fn chat_allowed_tools_request(mode: &str, function: &str, stream: bool) -> Value {
    json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Look up the answer"}],
        "tools": [
            {"type": "function", "function": {"name": "lookup"}},
            {"type": "function", "function": {"name": "delete"}}
        ],
        "tool_choice": {
            "type": "allowed_tools",
            "allowed_tools": {"mode": mode, "tools": [
                {"type": "function", "function": {"name": function}}
            ]}
        },
        "stream": stream
    })
}

fn chat_allowed_tools_script(name: &str) -> Script {
    [
        (json!({"role": "assistant", "content": "Checking."}), None),
        (
            json!({"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]}),
            None,
        ),
        (
            json!({"tool_calls": [{"index": 0, "id": "call-1", "type": "function",
                "function": {"name": name, "arguments": "}"}}]}),
            Some("tool_calls"),
        ),
    ]
    .into_iter()
    .map(|(delta, finish_reason)| {
        Annotated::from_data(
            serde_json::from_value(json!({
                "id": "chat-allowed", "object": "chat.completion.chunk", "created": 1,
                "model": MODEL, "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
            }))
            .unwrap(),
        )
    })
    .collect()
}

#[tokio::test]
#[serial]
async fn chat_allowed_tools_preserves_catalog_and_limits_dispatched_tools() {
    temp_env::async_with_vars(BASE_ENV, async {
        let text = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start([text, chat_allowed_tools_script("lookup")]).await;
        for (mode, stream) in [("auto", false), ("required", true)] {
            let response = post_json(
                &svc,
                "/v1/chat/completions",
                chat_allowed_tools_request(mode, "lookup", stream),
            )
            .await;
            assert_eq!(response.status(), reqwest::StatusCode::OK);
            if stream {
                let body = bounded(response.text()).await.unwrap();
                let events = http_harness::parse_json_sse(&body).await.unwrap();
                assert!(events.iter().all(|event| event.event != "error"), "{body}");
                let calls: Vec<_> = events
                    .iter()
                    .filter_map(|event| event.data["choices"][0]["delta"]["tool_calls"].as_array())
                    .flatten()
                    .collect();
                assert_eq!(calls.len(), 1, "{body}");
                assert_eq!(
                    calls[0]["function"],
                    json!({"name": "lookup", "arguments": "{}"})
                );
            } else {
                let body: Value = bounded(response.json()).await.unwrap();
                assert!(
                    body["choices"][0]["message"]["content"].is_string(),
                    "{body}"
                );
                assert!(
                    body["choices"][0]["message"]["tool_calls"].is_null(),
                    "{body}"
                );
            }
            let dispatched = svc.engine.take_requests().await;
            assert_eq!(dispatched.len(), 1);
            let request = &dispatched[0];
            let tool_names = |tools: &[dynamo_protocols::types::ChatCompletionTool]| {
                tools
                    .iter()
                    .map(|tool| tool.function.name.clone())
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                tool_names(request.inner.tools.as_deref().unwrap()),
                ["lookup"]
            );
            assert_eq!(
                tool_names(request.chat_template_tools.as_deref().unwrap()),
                ["lookup", "delete"]
            );
            let choice = serde_json::to_value(&request.inner.tool_choice).unwrap();
            assert_eq!(choice, mode);
        }

        assert_openai_error(
            post_json(
                &svc,
                "/v1/chat/completions",
                chat_allowed_tools_request("required", "unknown", true),
            )
            .await,
            ExpectedError::Validation,
            "allowed_tools references unknown function",
        )
        .await;
        let malformed_mode = chat_allowed_tools_request("bogus", "lookup", false);
        let mut malformed_sampling = chat_allowed_tools_request("auto", "lookup", false);
        malformed_sampling["top_p"] = json!("invalid_top_p");
        let mut ordinary = chat_allowed_tools_request("auto", "lookup", false);
        ordinary["tool_choice"] = json!("bogus");

        for (request, message) in [
            (malformed_mode, "unknown variant `bogus`"),
            (malformed_sampling, "invalid type: string \"invalid_top_p\""),
            (ordinary, "ChatCompletionToolChoiceOption"),
        ] {
            assert_openai_error(
                post_json(&svc, "/v1/chat/completions", request).await,
                ExpectedError::Validation,
                message,
            )
            .await;
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn chat_allowed_tools_blocks_disallowed_or_conflicting_backend_calls() {
    let env = [
        BASE_ENV.as_slice(),
        &[(DYN_ENABLE_STREAMING_TOOL_DISPATCH, Some("1"))],
    ]
    .concat();
    temp_env::async_with_vars(env, async {
        let script = chat_allowed_tools_script("delete");
        let mut conflicting = chat_allowed_tools_script("lookup");
        conflicting[1].data.as_mut().unwrap().inner.choices[0]
            .delta
            .tool_calls
            .as_mut()
            .unwrap()[0]
            .id = Some("conflicting-id".to_string());
        // The ID changes after name approval: the named fragment may reach the
        // client, the changed one must not.
        let mut changed_after_naming = chat_allowed_tools_script("lookup");
        let mut changed = changed_after_naming[2].clone();
        let named = &mut changed_after_naming[2].data.as_mut().unwrap().inner.choices[0];
        named.finish_reason = None;
        named.delta.tool_calls.as_mut().unwrap()[0]
            .function
            .as_mut()
            .unwrap()
            .arguments = None;
        changed.data.as_mut().unwrap().inner.choices[0]
            .delta
            .tool_calls = Some(vec![
            serde_json::from_value(
                json!({"index": 0, "id": "conflicting-id", "function": {"arguments": "}"}}),
            )
            .unwrap(),
        ]);
        changed_after_naming.push(changed);
        let svc =
            HarnessService::start([script.clone(), script, conflicting, changed_after_naming])
                .await;
        for stream in [false, true, true] {
            let response = post_json(
                &svc,
                "/v1/chat/completions",
                chat_allowed_tools_request("auto", "lookup", stream),
            )
            .await;
            if stream {
                assert_eq!(response.status(), reqwest::StatusCode::OK);
                let body = bounded(response.text()).await.unwrap();
                let events = http_harness::parse_json_sse(&body).await.unwrap();
                assert!(
                    events.iter().any(|event| event.data["error"].is_object()),
                    "{body}"
                );
                assert!(
                    events.iter().all(|event| {
                        event.event != "tool_call_dispatch"
                            && event.data["choices"][0]["delta"]["tool_calls"].is_null()
                    }),
                    "{body}"
                );
            } else {
                assert_eq!(
                    response.status(),
                    reqwest::StatusCode::INTERNAL_SERVER_ERROR
                );
                let body: Value = bounded(response.json()).await.unwrap();
                assert!(body.get("choices").is_none(), "{body}");
            }
        }
        let response = post_json(
            &svc,
            "/v1/chat/completions",
            chat_allowed_tools_request("auto", "lookup", true),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let body = bounded(response.text()).await.unwrap();
        let events = http_harness::parse_json_sse(&body).await.unwrap();
        let error_position = events
            .iter()
            .position(|event| event.data["error"].is_object())
            .unwrap_or_else(|| panic!("Missing changed-ID error: {body}"));
        let named_position = events
            .iter()
            .position(|event| {
                event.data["choices"][0]["delta"]["tool_calls"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|call| call["id"] == "call-1")
            })
            .unwrap_or_else(|| panic!("Missing approved tool-call ID: {body}"));
        assert!(named_position < error_position, "{body}");
        assert!(
            events.iter().all(|event| {
                event.event != "tool_call_dispatch"
                    && event.data["choices"][0]["delta"]["tool_calls"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .all(|call| call["id"] != "conflicting-id")
            }),
            "{body}"
        );
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn chat_completions_reject_empty_tools() {
    temp_env::async_with_vars(BASE_ENV, async {
        let svc = HarnessService::start(Vec::new()).await;

        let body = json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 10,
            "tools": []
        });
        let response = post_json(&svc, "/v1/chat/completions", body).await;
        assert_openai_error(
            response,
            ExpectedError::Validation,
            "tools array cannot be empty; omit the field entirely to disable tool use",
        )
        .await;

        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn anthropic_content_validation_applies_to_messages_and_count_tokens() {
    temp_env::async_with_vars(BASE_ENV, async {
        let svc = HarnessService::start(Vec::new()).await;

        for (path, body, expected, message) in [
            (
                "/v1/messages",
                json!({
                    "model": MODEL,
                    "max_tokens": 10,
                    "stream": true,
                    "messages": [{"role": "user", "content": ["hello"]}]
                }),
                ExpectedError::Validation,
                "content blocks must be objects",
            ),
            (
                "/v1/messages",
                json!({
                    "model": MODEL,
                    "max_tokens": 10,
                    "messages": [{"role": "user", "content": []}]
                }),
                ExpectedError::Validation,
                "must contain at least one content block",
            ),
            (
                "/v1/messages/count_tokens",
                json!({
                    "model": MODEL,
                    "messages": [{"role": "user", "content": ["hello"]}]
                }),
                ExpectedError::Validation,
                "content blocks must be objects",
            ),
            (
                "/v1/messages",
                json!({
                    "model": MODEL,
                    "max_tokens": 16,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "future_block_type", "value": 1},
                            {"type": "text", "text": "ping"}
                        ]
                    }]
                }),
                ExpectedError::UnsupportedContent,
                "content block type \"future_block_type\"",
            ),
        ] {
            let response = post_json(&svc, path, body).await;
            assert_anthropic_error(response, expected, message).await;
        }

        for request_type in [RequestType::Unary, RequestType::Stream] {
            let not_implemented = match &request_type {
                RequestType::Unary => 1,
                RequestType::Stream => 0,
            };
            assert_error_metrics(
                &svc,
                &Endpoint::AnthropicMessages,
                &request_type,
                &[
                    (ErrorType::Validation, 1),
                    (ErrorType::NotImplemented, not_implemented),
                    (ErrorType::Internal, 0),
                ],
            );
        }

        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn tool_name_limit_is_shared_across_protocols() {
    temp_env::async_with_vars(BASE_ENV, async {
        let valid_script = load_agent_fixture("text.sse").await.unwrap();
        let svc =
            HarnessService::start([valid_script.clone(), valid_script.clone(), valid_script]).await;

        let max_length_tool_name = "a".repeat(128);
        for (path, body, _) in tool_name_requests(&max_length_tool_name) {
            let response = post_json(&svc, path, body).await;
            assert_eq!(response.status(), reqwest::StatusCode::OK);
        }

        let too_long_tool_name = "a".repeat(129);
        for (path, body, anthropic) in tool_name_requests(&too_long_tool_name) {
            let response = post_json(&svc, path, body).await;
            if anthropic {
                assert_anthropic_error(response, ExpectedError::Validation, "128 character limit")
                    .await;
            } else {
                assert_openai_error(response, ExpectedError::Validation, "128 character limit")
                    .await;
            }
        }

        assert_eq!(svc.engine.take_requests().await.len(), 3);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn responses_rejects_custom_kind_mismatch_before_dispatch() {
    temp_env::async_with_vars(BASE_ENV, async {
        let svc=HarnessService::start([]).await;
        let function=json!({"type":"function","name":"run","parameters":{"type":"object"}});
        let custom=json!({"type":"custom","name":"run"});
        let search=json!({"type":"tool_search","execution":"client","parameters":{"type":"object","properties":{"query":{"type":"string"}}}});
        for stream in [false,true] {
            for (tools,choice) in [
                (json!([function.clone()]),json!({"type":"custom","name":"run"})),
                (json!([custom.clone()]),json!({"type":"function","name":"run"})),
                (json!([function.clone(),custom.clone()]),json!("auto")),
                (json!([custom.clone(),function.clone()]),json!("auto")),
                (json!([search.clone()]),json!({"type":"custom","name":"tool_search"})),
                (json!([search.clone()]),json!({"type":"allowed_tools","mode":"required","tools":[{"type":"custom","name":"tool_search"}]})),
                (json!([]),json!({"type":"custom","name":"missing"})),
                (json!([function.clone()]),json!({"type":"custom","name":"missing"}))
            ] {
                let response=post_json(&svc,"/v1/responses",json!({"model":MODEL,"input":"hi","tools":tools,"tool_choice":choice,"stream":stream})).await;
                assert_eq!(response.status(),reqwest::StatusCode::BAD_REQUEST,"kind mismatch dispatched");
            }
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    }).await;
}

#[tokio::test]
#[serial]
async fn compatibility_streaming_tool_argument_admission_matches_selected_parser() {
    const TEST_NAME: &str =
        "compatibility_streaming_tool_argument_admission_matches_selected_parser";
    if run_compatibility_subprocess(TEST_NAME).await {
        return;
    }

    let env = [
        (DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("0")),
        (DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS, None),
        (DYN_DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION, Some("1")),
    ];
    temp_env::async_with_vars(env, async {
        let depth = dynamo_frontend_protocols::openai::validate::JSON_NESTING_ADMISSION_LIMIT;
        let overdeep = "[".repeat(depth + 1) + "1" + &"]".repeat(depth + 1);
        for (parser, arguments, expect_ok) in [
            ("glm47", overdeep.clone(), false),
            ("hermes", overdeep.clone(), false),
            ("kimi_k3", overdeep.clone(), true),
            ("glm47", "[1, 2, 3]".to_string(), false),
            ("hermes", "[1, 2, 3]".to_string(), true),
            ("hermes", "not-json".to_string(), true),
        ] {
            let script = load_agent_fixture("text.sse").await.unwrap();
            let mut card =
                dynamo_model_card::model_card::ModelDeploymentCard::with_name_only(MODEL);
            card.runtime_config.tool_call_parser = Some(parser.to_string());
            let engine = Arc::new(ScriptedChatEngine::new(
                std::iter::repeat_n(script, 1).map(Ok),
            ));
            let svc = HarnessService::start_with_engine_and_card(engine, card).await;
            let response = post_json(
                &svc,
                "/v1/chat/completions",
                json!({
                    "model": MODEL,
                    "stream": true,
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "tool_calls": [{
                            "id": "c1", "type": "function",
                            "function": {"name": "f", "arguments": arguments}
                        }]}
                    ],
                }),
            )
            .await;
            let status = response.status();
            if expect_ok {
                assert_eq!(
                    status,
                    reqwest::StatusCode::OK,
                    "parser={parser} args={arguments:?}"
                );
                assert_eq!(
                    svc.engine.take_requests().await.len(),
                    1,
                    "parser={parser} args={arguments:?}"
                );
            } else {
                assert_eq!(
                    status,
                    reqwest::StatusCode::BAD_REQUEST,
                    "parser={parser} args={arguments:?}"
                );
                assert!(
                    svc.engine.take_requests().await.is_empty(),
                    "parser={parser} args={arguments:?}"
                );
            }
            svc.shutdown().await;
        }
    })
    .await;
}
