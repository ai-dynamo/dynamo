// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Full-HTTP integration coverage for the OpenAI Responses compatibility surface.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use dynamo_metrics::request::{Endpoint, ErrorType, RequestType, Status};
use dynamo_model_card::local_model::runtime_config::RESPONSES_EMIT_RAW_REASONING_RUNTIME_KEY;
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_protocols::types::{
    ChatCompletionRequestMessage, ChatCompletionRequestToolMessageContent,
    ChatCompletionRequestToolMessageContentPart, ChatCompletionRequestUserMessageContent,
    ChatCompletionToolChoiceOption, ImageDetail,
};
use dynamo_runtime::config::environment_names::llm::DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS;
use dynamo_runtime::error::{BackendError, DynamoError, ErrorType as DynamoErrorType};
use futures::StreamExt;
use serde_json::{Value, json};
use serial_test::serial;

#[path = "common/http_harness.rs"]
mod http_harness;
#[path = "common/ports.rs"]
mod ports;
#[path = "common/scripted_chat_engine.rs"]
mod scripted_chat_engine;

use http_harness::{
    HarnessService, IncrementalSseParser, MODEL, canonicalize, load_agent_fixture,
    parse_responses_sse,
};

const ENV: [(&str, Option<&str>); 1] = [(DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("0"))];

#[tokio::test]
#[serial]
async fn selected_deployment_controls_late_plaintext_reasoning() {
    temp_env::async_with_vars(ENV, async {
        let mut script = load_agent_fixture("text.sse").await.unwrap();
        let terminal = &mut script[2].data.as_mut().unwrap().inner.choices[0];
        terminal.delta.reasoning_content = Some("late reasoning".into());

        for emit_raw_reasoning in [false, true] {
            let mut card = ModelDeploymentCard::with_name_only(MODEL);
            card.runtime_config.runtime_data.insert(
                RESPONSES_EMIT_RAW_REASONING_RUNTIME_KEY.into(),
                json!(emit_raw_reasoning),
            );
            let engine = Arc::new(scripted_chat_engine::ScriptedChatEngine::new([Ok(
                script.clone()
            )]));
            let svc = HarnessService::start_with_engine_and_card(engine, card).await;
            let response = post_responses(
                &svc,
                &json!({"model": MODEL, "input": "ping", "stream": true}),
            )
            .await;
            assert_eq!(response.status(), reqwest::StatusCode::OK);
            let body = response.text().await.unwrap();
            let events = parse_responses_sse(&body).await.unwrap();
            let output = events.last().unwrap().data["response"]["output"]
                .as_array()
                .unwrap();
            assert_eq!(output[0]["type"], "message");
            if emit_raw_reasoning {
                assert_eq!(output.len(), 2);
                assert_eq!(output[1]["type"], "reasoning");
                assert_eq!(output[1]["content"][0]["text"], "late reasoning");
                assert!(output[1].get("encrypted_content").is_none());
            } else {
                assert_eq!(output.len(), 1);
                assert!(!body.contains("late reasoning"));
            }
            svc.shutdown().await;
        }
    })
    .await;
}

#[tokio::test]
#[serial]
async fn duplicate_fields_fail_before_responses_dispatch() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let mut cases = Vec::new();
        for (field, value) in [
            ("model", json!("other-model")),
            ("input", json!("other-input")),
            ("tools", json!([])),
            ("stream", json!(true)),
        ] {
            cases.push(format!(
                r#"{{"model":"{MODEL}","input":"ping","tools":[],"stream":false,"{field}":{value}}}"#
            ));
        }
        cases.push(format!(r#"{{"model":"{MODEL}","input":"ping","nvext":{{"metadata_upload":{{"kind":"generation_artifact","contents":[],"mode":"object_store","destination":{{"kind":"presigned_http_put","url":"https://example.com/upload","required_headers":{{"X-Token":"private-a","X-Token":"private-b"}},"expires_at":"2030-01-01T00:00:00Z","max_bytes":100,"object_id":"object"}}}}}}}}"#));
        cases.push(format!(
            r#"{{"model":"{MODEL}","input":"ping","metadata":{{"private-key":"private-a","private-key":"private-b"}}}}"#
        ));
        for body in cases {
            let response = svc
                .client
                .post(format!("{}/v1/responses", svc.base_url))
                .header("content-type", "application/json")
                .body(body)
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
            let body: Value = response.json().await.unwrap();
            let message = body["message"].as_str().unwrap();
            assert!(message.contains("duplicate JSON object field at line "), "{message}");
            assert!(!message.contains("X-Token") && !message.contains("private-"), "{message}");
            assert!(!message.contains("other-model") && !message.contains("other-input"), "{message}");
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
async fn responses_sse_requires_terminal_event_without_trailers() {
    for terminal in [
        "response.completed",
        "response.incomplete",
        "response.failed",
    ] {
        let body = format!("event: {terminal}\ndata: {{\"type\":\"{terminal}\"}}\n\n");
        assert!(parse_responses_sse(&body).await.is_ok());
        for trailer in [
            "data: [DONE]\n\n",
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\"}\n\n",
        ] {
            assert!(
                parse_responses_sse(&format!("{body}{trailer}"))
                    .await
                    .is_err()
            );
        }
    }
    assert!(parse_responses_sse("").await.is_err());
    assert!(
        parse_responses_sse("event: response.created\ndata: {\"type\":\"response.created\"}\n\n")
            .await
            .is_err()
    );
}

/// Unsupported tool definitions return HTTP 400 before backend dispatch for both
/// unary and streaming requests, including mixed function/hosted tool lists.
#[tokio::test]
#[serial]
async fn unsupported_hosted_tools_fail_before_dispatch_or_streaming() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        for stream in [false, true] {
            for (tools, tool_type) in [
                (json!([{"type": "web_search"}]), "web_search"),
                (
                    json!([tool("read_file"), {"type": "web_search"}]),
                    "web_search",
                ),
            ] {
                let body = json!({
                    "model": MODEL,
                    "input": "ping",
                    "stream": stream,
                    "tools": tools,
                });
                let response = post_responses(&svc, &body).await;
                assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
                let error: Value = response.json().await.unwrap();
                assert!(error["message"].as_str().unwrap().contains(tool_type));
            }
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

/// Responses accepts custom grammar descriptors as advisory metadata, matching
/// TRT-LLM's freeform input adapter for top-level and namespaced declarations.
#[tokio::test]
#[serial]
async fn custom_tool_formats_are_accepted_and_echoed() {
    temp_env::async_with_vars(ENV, async {
        let formats = [
            json!({"type":"text"}),
            json!({"type":"grammar","syntax":"regex","definition":"[a-z]+"}),
            json!({"type":"grammar","syntax":"lark","definition":"start: \"patch\""}),
        ];
        let script = load_agent_fixture("text.sse").await.unwrap();
        let count = formats.len() * 4;
        let svc = HarnessService::start(std::iter::repeat_n(script, count)).await;
        for format in formats {
            for namespaced in [false, true] {
                for stream in [false, true] {
                    let custom = json!({"type":"custom","name":"run","format":format});
                    let tool = if namespaced {
                        json!({"type":"namespace","name":"custom","description":"Custom tools","tools":[custom]})
                    } else {
                        custom
                    };
                    let response = post_responses(&svc, &json!({
                        "model":MODEL,"input":"ping","stream":stream,"tools":[tool]
                    })).await;
                    let status = response.status();
                    let body = response.text().await.unwrap();
                    assert_eq!(status, reqwest::StatusCode::OK, "{format}: {body}");
                    let completed: Value = if stream {
                        let events = parse_responses_sse(&body).await.unwrap();
                        events.iter().find(|event| event.event == "response.completed")
                            .unwrap().data["response"].clone()
                    } else {
                        serde_json::from_str(&body).unwrap()
                    };
                    let echoed = if namespaced {
                        &completed["tools"][0]["tools"][0]
                    } else {
                        &completed["tools"][0]
                    };
                    assert_eq!(echoed["type"], "custom");
                    assert_eq!(echoed["format"], format);
                }
            }
        }
        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), count);
        for request in requests {
            let tool = &request.inner.tools.as_ref().unwrap()[0];
            assert_eq!(tool.function.parameters.as_ref().unwrap()["properties"]["input"]["type"], "string");
            assert_ne!(tool.function.strict, Some(true));
        }
        svc.shutdown().await;
    }).await;
}

#[tokio::test]
#[serial]
async fn unsupported_tool_choices_fail_before_dispatch_or_streaming() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        for stream in [false, true] {
            let body = json!({
                "model": MODEL,
                "input": "ping",
                "stream": stream,
                "tool_choice": {"type": "web_search_preview"},
                "tools": [tool("read_file")],
            });
            let response = post_responses(&svc, &body).await;
            assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
            let error: Value = response.json().await.unwrap();
            assert!(error["message"].as_str().unwrap().contains("tool_choice"));
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn allowed_function_tools_filter_before_dispatch() {
    temp_env::async_with_vars(ENV, async {
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start([script.clone(), script]).await;
        for (stream, mode) in [(false, "auto"), (true, "required")] {
            let body = json!({
                "model": MODEL,
                "input": "ping",
                "stream": stream,
                "tools": [tool("read_file"), tool("write_file")],
                "tool_choice": {
                    "type": "allowed_tools",
                    "mode": mode,
                    "tools": [{"type": "function", "name": "read_file"}]
                }
            });
            let response = post_responses(&svc, &body).await;
            assert_eq!(response.status(), reqwest::StatusCode::OK);
            let _ = response.bytes().await.unwrap();
        }

        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 2);
        for (request, expected_choice) in requests.iter().zip([
            ChatCompletionToolChoiceOption::Auto,
            ChatCompletionToolChoiceOption::Required,
        ]) {
            let tools = request.inner.tools.as_deref().unwrap();
            assert_eq!(tools.len(), 1);
            assert_eq!(tools[0].function.name, "read_file");
            assert_eq!(request.inner.tool_choice, Some(expected_choice));
        }
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn invalid_allowed_tools_fail_before_dispatch() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        for allowed in [
            json!([]),
            json!([{"type": "function", "name": "unknown"}]),
            json!([{"type": "web_search"}]),
        ] {
            let body = json!({
                "model": MODEL,
                "input": "ping",
                "tools": [tool("read_file")],
                "tool_choice": {
                    "type": "allowed_tools",
                    "mode": "auto",
                    "tools": allowed
                }
            });
            let response = post_responses(&svc, &body).await;
            assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn disallowed_streamed_function_call_kills_backend_context() {
    temp_env::async_with_vars(ENV, async {
        let svc =
            HarnessService::start([load_agent_fixture("fragmented-tool.sse").await.unwrap()]).await;
        let response = post_responses(
            &svc,
            &json!({
                "model": MODEL,
                "input": "List /tmp",
                "stream": true,
                "tools": [tool("read_file"), tool("list_directory")],
                "tool_choice": {
                    "type": "allowed_tools",
                    "mode": "auto",
                    "tools": [{"type": "function", "name": "read_file"}]
                }
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let events = parse_responses_sse(&response.text().await.unwrap())
            .await
            .unwrap();
        assert!(events.iter().any(|event| event.event == "response.failed"));

        let contexts = svc.engine.take_contexts().await;
        assert_eq!(contexts.len(), 1);
        assert!(contexts[0].is_killed());
        svc.shutdown().await;
    })
    .await;
}

/// `allowed_tools` restricts calls, not context: every declared definition
/// reaches the prompt renderer while the backend sees only the allowed subset,
/// and calls outside that subset fail in both transports.
#[tokio::test]
#[serial]
async fn allowed_tools_keep_declared_catalog_and_enforce_calls() {
    use dynamo_renderer::OAIChatLikeRequest;

    fn sentinel_tool(name: &str, sentinel: &str) -> Value {
        json!({
            "type": "function",
            "name": name,
            "description": format!("Return the current value for a city. {sentinel}"),
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": false
            },
            "strict": true
        })
    }
    let allowed = |names: &[&str]| {
        let tools: Vec<_> = names
            .iter()
            .map(|name| json!({"type": "function", "name": name}))
            .collect();
        json!({"type": "allowed_tools", "mode": "auto", "tools": tools})
    };
    let both = ["get_weather", "get_time"];
    let choices = [
        (json!("auto"), &both[..]),
        (allowed(&both), &both[..]),
        (allowed(&["get_weather"]), &both[..1]),
        (allowed(&["get_time"]), &both[1..]),
    ];
    let body = |stream: bool, choice: &Value| {
        json!({
            "model": MODEL,
            "input": "Reply only with OK.",
            "stream": stream,
            "tools": [
                sentinel_tool("get_weather", "WEATHER_CATALOG_SENTINEL"),
                sentinel_tool("get_time", "TIME_CATALOG_SENTINEL")
            ],
            "tool_choice": choice
        })
    };

    temp_env::async_with_vars(ENV, async {
        for stream in [false, true] {
            for (choice, names) in &choices {
                let svc =
                    HarnessService::start([load_agent_fixture("text.sse").await.unwrap()]).await;
                let response = post_responses(&svc, &body(stream, choice)).await;
                assert_eq!(response.status(), reqwest::StatusCode::OK);
                let _ = response.bytes().await.unwrap();
                let requests = svc.engine.take_requests().await;
                assert_eq!(requests.len(), 1);
                let backend: Vec<_> = requests[0]
                    .inner
                    .tools
                    .iter()
                    .flatten()
                    .map(|tool| tool.function.name.as_str())
                    .collect();
                assert_eq!(backend, *names, "stream={stream} choice={choice}");
                let rendered = requests[0].tools().unwrap().to_string();
                for sentinel in ["WEATHER_CATALOG_SENTINEL", "TIME_CATALOG_SENTINEL"] {
                    assert!(
                        rendered.contains(sentinel),
                        "stream={stream} choice={choice}: {sentinel} missing from {rendered}"
                    );
                }
                svc.shutdown().await;
            }

            for (choice, names) in &choices[2..] {
                let forbidden = both.into_iter().find(|name| *name != names[0]).unwrap();
                for (call, permitted) in [(names[0], true), (forbidden, false)] {
                    let svc = HarnessService::start([tool_call_script(call).await]).await;
                    let response = post_responses(&svc, &body(stream, choice)).await;
                    let context = format!("stream={stream} choice={choice} call={call}");
                    if stream {
                        assert_eq!(response.status(), reqwest::StatusCode::OK, "{context}");
                        let events = parse_responses_sse(&response.text().await.unwrap())
                            .await
                            .unwrap();
                        let called = events.iter().any(|event| {
                            event.event == "response.output_item.done"
                                && event.data["item"]["type"] == "function_call"
                                && event.data["item"]["name"] == call
                        });
                        let failed = events.iter().any(|event| event.event == "response.failed");
                        assert_eq!((called, failed), (permitted, !permitted), "{context}");
                    } else if permitted {
                        assert_eq!(response.status(), reqwest::StatusCode::OK, "{context}");
                        let body: Value = response.json().await.unwrap();
                        assert!(
                            body["output"].as_array().unwrap().iter().any(|item| {
                                item["type"] == "function_call" && item["name"] == call
                            }),
                            "{context}: {body}"
                        );
                    } else {
                        // Unary enforcement surfaces as a conversion failure.
                        assert_eq!(
                            response.status(),
                            reqwest::StatusCode::INTERNAL_SERVER_ERROR,
                            "{context}"
                        );
                    }
                    svc.shutdown().await;
                }
            }
        }
    })
    .await;
}

/// A one-call backend script that invokes `name`.
async fn tool_call_script(name: &str) -> scripted_chat_engine::Script {
    let mut script = load_agent_fixture("fragmented-tool.sse").await.unwrap();
    for call in script
        .iter_mut()
        .filter_map(|chunk| chunk.data.as_mut())
        .flat_map(|data| data.inner.choices.iter_mut())
        .flat_map(|choice| choice.delta.tool_calls.iter_mut().flatten())
    {
        if let Some(function) = call.function.as_mut().filter(|f| f.name.is_some()) {
            function.name = Some(name.to_owned());
        }
    }
    script
}

/// Exercise the production handler's shared name map, including historical
/// identities that are absent from the current tool definitions.
#[tokio::test]
#[serial]
async fn colliding_namespace_tools_round_trip_through_http() {
    use dynamo_frontend_protocols::openai::{
        chat_completions::NvCreateChatCompletionRequest, responses::NvCreateResponse,
    };

    temp_env::async_with_vars(ENV, async {
        for stream in [false, true] {
            for namespace in ["crm", "billing"] {
                let body = json!({
                    "model": MODEL,
                    "input": [
                        {"type": "function_call", "namespace": "archived", "name": "lookup",
                         "call_id": "previous", "arguments": "{}"},
                        {"type": "function_call_output", "call_id": "previous", "output": "ok"},
                        {"role": "user", "content": "Look up /tmp"}
                    ],
                    "stream": stream,
                    "tools": [
                        {"type": "namespace", "name": "crm", "description": "CRM", "tools": [tool("lookup")]},
                        {"type": "namespace", "name": "billing", "description": "Billing", "tools": [tool("lookup")]}
                    ],
                    "tool_choice": {"type": "allowed_tools", "mode": "required", "tools": [
                        {"type": "function", "namespace": namespace, "name": "lookup"}
                    ]}
                });
                let request: NvCreateResponse = serde_json::from_value(body.clone()).unwrap();
                let converted = NvCreateChatCompletionRequest::try_from(request).unwrap();
                let backend_name = &converted.inner.tools.as_ref().unwrap()[0].function.name;
                assert_ne!(backend_name, "lookup");
                let mut script = load_agent_fixture("fragmented-tool.sse").await.unwrap();
                for chunk in &mut script {
                    if let Some(data) = &mut chunk.data {
                        for choice in &mut data.inner.choices {
                            for call in choice.delta.tool_calls.iter_mut().flatten() {
                                if let Some(function) = &mut call.function
                                    && function.name.is_some()
                                {
                                    function.name = Some(backend_name.clone());
                                }
                            }
                        }
                    }
                }
                let svc = HarnessService::start([script]).await;
                let response = post_responses(&svc, &body).await;
                assert_eq!(response.status(), reqwest::StatusCode::OK);
                let response_body = if stream {
                    let events = parse_responses_sse(&response.text().await.unwrap()).await.unwrap();
                    for kind in ["response.output_item.added", "response.output_item.done"] {
                        let call = events.iter().find(|event| event.event == kind
                            && event.data["item"]["type"] == "function_call").unwrap();
                        assert_eq!(call.data["item"]["name"], "lookup");
                        assert_eq!(call.data["item"]["namespace"], namespace);
                    }
                    events.iter().find(|event| event.event == "response.completed")
                        .unwrap().data["response"].clone()
                } else {
                    response.json::<Value>().await.unwrap()
                };
                let call = response_body["output"].as_array().unwrap().iter()
                    .find(|item| item["type"] == "function_call").unwrap();
                assert_eq!(call["name"], "lookup");
                assert_eq!(call["namespace"], namespace);
                assert!(!call["call_id"].as_str().unwrap().is_empty());
                let observed = svc.engine.take_requests().await;
                assert_eq!(observed.len(), 1);
                assert_eq!(&observed[0].inner.tools.as_ref().unwrap()[0].function.name, backend_name);
                let ChatCompletionRequestMessage::Assistant(history) = &observed[0].inner.messages[0] else {
                    panic!("expected historical function call");
                };
                assert_ne!(&history.tool_calls.as_ref().unwrap()[0].function.name, backend_name);
                svc.shutdown().await;
            }
        }
    }).await;
}

#[tokio::test]
#[serial]
async fn sampling_extensions_reach_the_engine_and_are_echoed() {
    temp_env::async_with_vars(ENV, async {
        for stream in [false, true] {
            let script = load_agent_fixture("text.sse").await.unwrap();
            let svc = HarnessService::start([script]).await;
            let response = post_responses(
                &svc,
                &json!({"model": MODEL, "input": "ping", "stream": stream, "top_k": 1,
                    "seed": 7, "presence_penalty": 0.5, "frequency_penalty": 0.25}),
            )
            .await;
            assert_eq!(response.status(), reqwest::StatusCode::OK);
            let body = response.text().await.unwrap();
            let answer = if stream {
                let events = parse_responses_sse(&body).await.unwrap();
                events.last().unwrap().data["response"].clone()
            } else {
                serde_json::from_str(&body).unwrap()
            };
            assert_eq!(answer["presence_penalty"], 0.5);
            assert_eq!(answer["frequency_penalty"], 0.25);

            let requests = svc.engine.take_requests().await;
            assert_eq!(requests[0].common.top_k, Some(1));
            assert_eq!(requests[0].inner.seed, Some(7));
            assert_eq!(requests[0].inner.presence_penalty, Some(0.5));
            assert_eq!(requests[0].inner.frequency_penalty, Some(0.25));
            svc.shutdown().await;
        }
    })
    .await;
}

#[tokio::test]
#[serial]
async fn invalid_sampling_extensions_fail_before_dispatch() {
    temp_env::async_with_vars(ENV, async {
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start([script]).await;
        for (field, value) in [
            ("top_k", json!(-5)),
            ("min_p", json!(2)),
            ("repetition_penalty", json!(0)),
            ("presence_penalty", json!(3)),
            ("frequency_penalty", json!(-3)),
            ("logit_bias", json!({"abc": 1})),
            ("allowed_token_ids", json!("x")),
            ("prompt_logprobs", json!(1)),
            ("continue_final_message", json!(true)),
        ] {
            let mut body = json!({"model": MODEL, "input": "ping"});
            body[field] = value;
            let response = post_responses(&svc, &body).await;
            assert_eq!(
                response.status(),
                reqwest::StatusCode::BAD_REQUEST,
                "{field}"
            );
        }
        for (field, value) in [
            ("guided_json", json!({"type": "object"})),
            ("guided_regex", json!("[0-9]+")),
            ("guided_choice", json!(["yes", "no"])),
            ("guided_grammar", json!("root ::= \"a\"")),
        ] {
            let mut body = json!({"model": MODEL, "input": "ping",
                "text": {"format": {"type": "json_object"}}});
            body[field] = value;
            let response = post_responses(&svc, &body).await;
            assert_eq!(
                response.status(),
                reqwest::StatusCode::BAD_REQUEST,
                "{field}"
            );
            let error = response.text().await.unwrap();
            assert!(error.contains("`text.format` cannot be used"), "{error}");
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

async fn post_responses(svc: &HarnessService, body: &Value) -> reqwest::Response {
    svc.client
        .post(format!("{}/v1/responses", svc.base_url))
        .json(body)
        .send()
        .await
        .expect("POST /v1/responses failed")
}

fn tool(name: &str) -> Value {
    json!({
        "type": "function",
        "name": name,
        "description": "test tool",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"]
        }
    })
}

fn event_position(events: &[http_harness::JsonSseEvent], event_type: &str) -> usize {
    events
        .iter()
        .position(|event| event.event == event_type)
        .unwrap_or_else(|| panic!("missing {event_type} event"))
}

fn assert_streamed_response_metadata(events: &[http_harness::JsonSseEvent], expected: &Value) {
    let response_events: Vec<_> = events
        .iter()
        .filter_map(|event| {
            event
                .data
                .get("response")
                .map(|response| (event.event.as_str(), response))
        })
        .collect();
    assert!(
        !response_events.is_empty(),
        "stream did not contain any response objects"
    );
    for (event_type, response) in response_events {
        assert_eq!(
            &response["metadata"], expected,
            "unexpected metadata in {event_type}"
        );
    }
}

#[tokio::test]
#[serial]
async fn request_metadata_is_preserved_for_unary_and_streaming_responses() {
    temp_env::async_with_vars(ENV, async {
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start(vec![script; 6]).await;
        let metadata_cases = [
            (
                "populated",
                Some(json!({
                    "trace_id": "synthetic-123",
                    "tenant": "test"
                })),
            ),
            ("explicitly empty", Some(json!({}))),
            ("absent", None),
        ];

        for (case, request_metadata) in &metadata_cases {
            for stream in [false, true] {
                let mut body = json!({
                    "model": MODEL,
                    "input": "Say hi.",
                    "stream": stream,
                    "max_output_tokens": 20,
                });
                if let Some(metadata) = request_metadata {
                    body["metadata"] = metadata.clone();
                }

                let response = post_responses(&svc, &body).await;
                assert_eq!(
                    response.status(),
                    reqwest::StatusCode::OK,
                    "unexpected status for {case} metadata with stream={stream}"
                );
                let expected_response_metadata =
                    request_metadata.clone().unwrap_or_else(|| json!({}));
                if stream {
                    let events = parse_responses_sse(&response.text().await.unwrap())
                        .await
                        .unwrap();
                    assert_streamed_response_metadata(&events, &expected_response_metadata);
                } else {
                    let response_body: Value = response.json().await.unwrap();
                    assert_eq!(
                        response_body["metadata"], expected_response_metadata,
                        "unexpected metadata for {case} unary response"
                    );
                }
            }
        }

        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 6);
        for (request, (_, expected_metadata)) in requests.iter().zip(
            metadata_cases
                .iter()
                .flat_map(|metadata_case| [metadata_case, metadata_case]),
        ) {
            assert_eq!(
                request.inner.metadata.as_ref(),
                expected_metadata.as_ref(),
                "translated request did not preserve metadata presence"
            );
        }
        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn refusal_fragments_reach_responses_content_and_events() {
    temp_env::async_with_vars(ENV, async {
        for stream in [false, true] {
            for include_text in [false, true] {
                let mut script = load_agent_fixture("text.sse").await.unwrap();
                let chunk = script[1].data.as_mut().unwrap();
                if !include_text {
                    chunk.inner.choices[0].delta.content = None;
                }
                chunk.inner.choices[0].delta.refusal = Some("I cannot ".into());
                let mut tail = script[1].clone();
                let delta = &mut tail.data.as_mut().unwrap().inner.choices[0].delta;
                delta.content = None;
                delta.refusal = Some("help with that.".into());
                script.insert(2, tail);
                let svc = HarnessService::start([script]).await;
                let response = post_responses(
                    &svc,
                    &json!({
                        "model": MODEL, "input": "ping", "stream": stream
                    }),
                )
                .await;
                assert_eq!(response.status(), reqwest::StatusCode::OK);
                let body: Value = if stream {
                    let events = parse_responses_sse(&response.text().await.unwrap())
                        .await
                        .unwrap();
                    let refusal_events: Vec<_> = events
                        .iter()
                        .filter(|event| event.event == "response.refusal.delta")
                        .collect();
                    assert_eq!(refusal_events.len(), 2);
                    assert_eq!(
                        refusal_events
                            .iter()
                            .map(|event| event.data["delta"].as_str().unwrap())
                            .collect::<String>(),
                        "I cannot help with that."
                    );
                    for event in &refusal_events {
                        assert_eq!(event.data["content_index"], usize::from(include_text));
                    }
                    let done = events
                        .iter()
                        .find(|event| event.event == "response.refusal.done")
                        .unwrap();
                    assert_eq!(done.data["refusal"], "I cannot help with that.");
                    assert_eq!(done.data["content_index"], usize::from(include_text));
                    for event in &refusal_events {
                        assert_eq!(event.data["item_id"], done.data["item_id"]);
                        assert_eq!(event.data["output_index"], done.data["output_index"]);
                    }
                    let part = events
                        .iter()
                        .find(|event| {
                            event.event == "response.content_part.done"
                                && event.data["part"]["type"] == "refusal"
                        })
                        .unwrap();
                    assert_eq!(part.data["content_index"], done.data["content_index"]);
                    assert_eq!(
                        part.data["part"],
                        json!({"type":"refusal", "refusal":"I cannot help with that."})
                    );
                    events
                        .iter()
                        .find(|event| event.event == "response.completed")
                        .unwrap()
                        .data["response"]
                        .clone()
                } else {
                    response.json().await.unwrap()
                };
                let content = body["output"][0]["content"].as_array().unwrap();
                assert_eq!(content.len(), if include_text { 2 } else { 1 });
                if include_text {
                    assert_eq!(content[0]["type"], "output_text");
                    assert_eq!(content[0]["text"], "Pong.");
                }
                assert_eq!(
                    content.last().unwrap(),
                    &json!({"type":"refusal", "refusal":"I cannot help with that."})
                );
                assert_eq!(body["status"], "completed");
                assert_eq!(body["usage"]["total_tokens"], 7);
                svc.shutdown().await;
            }
        }
    })
    .await;
}

#[tokio::test]
#[serial]
async fn unary_text_baseline() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([load_agent_fixture("text.sse").await.unwrap()]).await;
        let response = post_responses(
            &svc,
            &json!({
                "model": MODEL,
                "input": "ping",
                "stream": false,
                "max_output_tokens": 64
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        insta::assert_json_snapshot!("responses_unary_text", canonicalize(body));

        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].inner.max_completion_tokens, Some(64));
        assert_eq!(requests[0].inner.stream, Some(true));
        match &requests[0].inner.messages[..] {
            [ChatCompletionRequestMessage::User(user)] => assert!(matches!(
                &user.content,
                ChatCompletionRequestUserMessageContent::Text(text) if text == "ping"
            )),
            other => panic!("unexpected translated request: {other:#?}"),
        }
        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn streaming_text_baseline() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([load_agent_fixture("text.sse").await.unwrap()]).await;
        let response = post_responses(
            &svc,
            &json!({
                "model": MODEL,
                "input": "ping",
                "stream": true,
                "max_output_tokens": 64
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let raw = response.text().await.unwrap();
        let events = parse_responses_sse(&raw).await.unwrap();
        insta::assert_json_snapshot!(
            "responses_streaming_text",
            canonicalize(serde_json::to_value(events).unwrap())
        );

        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    })
    .await;
}

fn logprob_tokens(logprobs: &Value) -> Vec<&str> {
    logprobs
        .as_array()
        .expect("logprobs is an array")
        .iter()
        .map(|entry| entry["token"].as_str().unwrap())
        .collect()
}

/// `include: message.output_text.logprobs` turns on backend scoring and puts every
/// chat token record, including the hidden EOS score on the finish chunk, on the
/// output text part; the response echoes the requested `top_logprobs`.
#[tokio::test]
#[serial]
async fn unary_text_logprobs_reach_output_text() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([
            load_agent_fixture("text-logprobs.sse").await.unwrap(),
            load_agent_fixture("text-logprobs.sse").await.unwrap(),
        ])
        .await;

        let response = post_responses(
            &svc,
            &json!({
                "model": MODEL,
                "input": "ping",
                "stream": false,
                "max_output_tokens": 64,
                "include": ["message.output_text.logprobs"],
                "top_logprobs": 2
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        let text = &body["output"][0]["content"][0];
        assert_eq!(text["text"], "Pong.");
        assert_eq!(logprob_tokens(&text["logprobs"]), ["Pong", ".", ""]);
        assert_eq!(text["logprobs"][0]["logprob"], -0.25);
        assert_eq!(text["logprobs"][0]["bytes"], json!([80, 111, 110, 103]));
        assert_eq!(text["logprobs"][0]["top_logprobs"][1]["token"], "Ping");
        assert_eq!(text["logprobs"][2]["bytes"], json!([]));
        assert_eq!(body["top_logprobs"], 2);

        // Without the include selector the arrays stay empty and nothing is
        // requested from the backend.
        let response = post_responses(
            &svc,
            &json!({
                "model": MODEL,
                "input": "ping",
                "stream": false,
                "max_output_tokens": 64,
                "top_logprobs": 2
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["output"][0]["content"][0]["logprobs"], json!([]));
        assert_eq!(body["top_logprobs"], 2);

        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].inner.logprobs, Some(true));
        assert_eq!(requests[0].inner.top_logprobs, Some(2));
        assert_eq!(requests[1].inner.logprobs, None);
        assert_eq!(requests[1].inner.top_logprobs, None);
        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    })
    .await;
}

/// Each text delta carries the scores received since the previous delta; the
/// EOS score on the finish chunk completes the record on `output_text.done`
/// and on the completed output.
#[tokio::test]
#[serial]
async fn streaming_text_logprobs_ride_on_deltas_and_done() {
    temp_env::async_with_vars(ENV, async {
        let svc =
            HarnessService::start([load_agent_fixture("text-logprobs.sse").await.unwrap()]).await;
        let response = post_responses(
            &svc,
            &json!({
                "model": MODEL,
                "input": "ping",
                "stream": true,
                "max_output_tokens": 64,
                "include": ["message.output_text.logprobs"],
                "top_logprobs": 2
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let raw = response.text().await.unwrap();
        let events = parse_responses_sse(&raw).await.unwrap();

        let deltas: Vec<_> = events
            .iter()
            .filter(|event| event.event == "response.output_text.delta")
            .collect();
        assert_eq!(deltas.len(), 2);
        assert_eq!(logprob_tokens(&deltas[0].data["logprobs"]), ["Pong"]);
        assert_eq!(
            deltas[0].data["logprobs"][0]["top_logprobs"][1]["token"],
            "Ping"
        );
        assert_eq!(logprob_tokens(&deltas[1].data["logprobs"]), ["."]);

        let done = events
            .iter()
            .find(|event| event.event == "response.output_text.done")
            .expect("output_text.done");
        assert_eq!(done.data["text"], "Pong.");
        assert_eq!(logprob_tokens(&done.data["logprobs"]), ["Pong", ".", ""]);

        let completed = events
            .iter()
            .find(|event| event.event == "response.completed")
            .expect("response.completed");
        let text = &completed.data["response"]["output"][0]["content"][0];
        assert_eq!(logprob_tokens(&text["logprobs"]), ["Pong", ".", ""]);
        assert_eq!(text["logprobs"][2]["bytes"], json!([]));
        assert_eq!(completed.data["response"]["top_logprobs"], 2);

        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    })
    .await;
}

#[rstest::rstest]
#[case::text(false)]
#[case::refusal(true)]
#[tokio::test]
#[serial]
async fn streaming_backend_error_closes_partial_output_and_counts_failure(#[case] refusal: bool) {
    temp_env::async_with_vars(ENV, async {
        const ERROR_MESSAGE: &str =
            "ValueError: Received multimodal data but multimodal processing is not enabled. Use --enable-multimodal flag to enable multimodal processing.";
        let mut script = load_agent_fixture("text.sse").await.unwrap();
        if refusal {
            let delta = &mut script[1].data.as_mut().unwrap().inner.choices[0].delta;
            delta.content = None;
            delta.refusal = Some("I cannot help.".into());
        }
        let finish_position = script
            .iter()
            .position(|chunk| {
                chunk.data.as_ref().is_some_and(|data| {
                    data.inner
                        .choices
                        .iter()
                        .any(|choice| choice.finish_reason.is_some())
                })
            })
            .expect("text fixture has no finish-reason chunk");
        script.truncate(finish_position);
        let error = DynamoError::builder()
            .error_type(DynamoErrorType::Backend(BackendError::InvalidArgument))
            .message(ERROR_MESSAGE)
            .build();
        let svc = HarnessService::start_with_backend_error(script, error).await;

        let response = post_responses(
            &svc,
            &json!({
                "model": MODEL,
                "input": [{
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "What is this?"},
                        {"type": "input_image", "image_url": "data:image/png;base64,abc"}
                    ]
                }],
                "tools": [{
                    "type": "function",
                    "name": "noop",
                    "description": "No-op tool",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": false
                    }
                }],
                "parallel_tool_calls": false,
                "stream": true
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let events = parse_responses_sse(&response.text().await.unwrap())
            .await
            .unwrap();
        let text_done_position = event_position(&events, if refusal { "response.refusal.done" } else { "response.output_text.done" });
        let part_done_position = event_position(&events, "response.content_part.done");
        let item_done_position = event_position(&events, "response.output_item.done");
        let failed_position = event_position(&events, "response.failed");
        assert!(text_done_position < part_done_position);
        assert!(part_done_position < item_done_position);
        assert!(item_done_position < failed_position);

        let completed_item = &events[item_done_position].data["item"];
        let failed = &events[failed_position];
        assert_eq!(completed_item["status"], "incomplete");
        if refusal {
            assert_eq!(completed_item["content"], json!([{"type":"refusal", "refusal":"I cannot help."}]));
        }
        assert_eq!(failed.data["response"]["status"], "failed");
        assert_eq!(failed.data["response"]["output"], json!([completed_item]));
        assert_eq!(
            failed.data["response"]["error"]["code"],
            "invalid_prompt"
        );
        assert_eq!(
            failed.data["response"]["error"]["message"],
            "Invalid request"
        );
        assert!(
            events
                .iter()
                .all(|event| event.event != "response.completed")
        );
        assert_eq!(
            svc.metrics.get_request_counter(
                MODEL,
                &Endpoint::Responses,
                &RequestType::Stream,
                &Status::Error,
                &ErrorType::Validation,
            ),
            1
        );
        assert_eq!(
            svc.metrics.get_request_counter(
                MODEL,
                &Endpoint::Responses,
                &RequestType::Stream,
                &Status::Success,
                &ErrorType::None,
            ),
            0
        );

        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn empty_first_arguments_do_not_finish_function_call_early() {
    temp_env::async_with_vars(ENV, async {
        let svc =
            HarnessService::start([load_agent_fixture("fragmented-tool.sse").await.unwrap()]).await;
        let response = post_responses(
            &svc,
            &json!({
                "model": MODEL,
                "input": "List /tmp",
                "stream": true,
                "max_output_tokens": 128,
                "tools": [tool("list_directory")]
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let events = parse_responses_sse(&response.text().await.unwrap())
            .await
            .unwrap();

        let added = events
            .iter()
            .find(|event| event.event == "response.output_item.added")
            .expect("missing function-call item");
        assert_eq!(added.data["item"]["call_id"], "call_list_directory");
        assert_eq!(added.data["item"]["name"], "list_directory");

        let deltas: Vec<_> = events
            .iter()
            .enumerate()
            .filter(|(_, event)| event.event == "response.function_call_arguments.delta")
            .map(|(index, event)| (index, event.data["delta"].as_str().unwrap()))
            .collect();
        assert_eq!(
            deltas.iter().map(|(_, part)| *part).collect::<String>(),
            r#"{"path":"/tmp"}"#
        );
        let args_done_position = event_position(&events, "response.function_call_arguments.done");
        let item_done_position = event_position(&events, "response.output_item.done");
        assert!(args_done_position > deltas.last().unwrap().0);
        assert!(item_done_position > args_done_position);

        let args_done = &events[args_done_position].data;
        assert_eq!(args_done["arguments"], r#"{"path":"/tmp"}"#);
        assert_eq!(args_done["name"], "list_directory");
        let item_done = &events[item_done_position].data["item"];
        assert_eq!(item_done["call_id"], "call_list_directory");
        assert_eq!(item_done["arguments"], r#"{"path":"/tmp"}"#);
        assert_eq!(item_done["id"], added.data["item"]["id"]);

        let completed = events
            .iter()
            .find(|event| event.event == "response.completed")
            .unwrap();
        let output = completed.data["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0]["id"], added.data["item"]["id"]);
        assert_eq!(output[0]["arguments"], r#"{"path":"/tmp"}"#);

        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn finish_signal_publishes_function_call_before_usage_tail() {
    temp_env::async_with_vars(ENV, async {
        let script = load_agent_fixture("fragmented-tool.sse").await.unwrap();
        let split_at = script
            .iter()
            .position(|chunk| {
                chunk
                    .data
                    .as_ref()
                    .is_some_and(|data| data.inner.usage.is_some())
            })
            .expect("fragmented-tool fixture has no usage chunk");
        let (svc, gate) = HarnessService::start_with_gated_tail(script, split_at).await;
        let response = post_responses(
            &svc,
            &json!({
                "model": MODEL,
                "input": "List /tmp",
                "stream": true,
                "max_output_tokens": 128,
                "tools": [tool("list_directory")]
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);

        let mut body = response.bytes_stream();
        let mut parser = IncrementalSseParser::default();
        let mut saw_arguments_done = false;
        let mut saw_item_done = false;
        let mut saw_response_completed = false;

        tokio::time::timeout(Duration::from_secs(2), async {
            while !(saw_arguments_done && saw_item_done) {
                let bytes = body
                    .next()
                    .await
                    .expect("response ended before function-call completion")
                    .expect("failed to read response SSE bytes");
                for event in parser.push(&bytes).expect("failed to parse response SSE") {
                    saw_arguments_done |= event == "response.function_call_arguments.done";
                    saw_item_done |= event == "response.output_item.done";
                    saw_response_completed |= event == "response.completed";
                }
            }
        })
        .await
        .expect("function-call completion did not arrive before the gated usage tail");

        assert!(!saw_response_completed);
        gate.release();
        while let Some(bytes) = body.next().await {
            let bytes = bytes.expect("failed to drain response SSE bytes");
            parser.push(&bytes).expect("failed to parse response SSE");
        }

        let raw = parser.into_body().expect("response SSE was not UTF-8");
        let events = parse_responses_sse(&raw).await.unwrap();
        assert_eq!(
            events
                .iter()
                .filter(|event| event.event == "response.function_call_arguments.done")
                .count(),
            1
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event.event == "response.output_item.done")
                .count(),
            1
        );
        assert!(
            events
                .iter()
                .any(|event| event.event == "response.completed")
        );

        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn parallel_function_calls_preserve_identity_and_arguments() {
    temp_env::async_with_vars(ENV, async {
        let svc =
            HarnessService::start([load_agent_fixture("parallel-tools.sse").await.unwrap()]).await;
        let response = post_responses(
            &svc,
            &json!({
                "model": MODEL,
                "input": "Read /a and /b",
                "stream": true,
                "max_output_tokens": 128,
                "parallel_tool_calls": true,
                "tools": [tool("read_file")]
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let events = parse_responses_sse(&response.text().await.unwrap())
            .await
            .unwrap();

        let mut calls = BTreeMap::<u64, (String, String, String, String)>::new();
        let mut last_delta_positions = BTreeMap::<u64, usize>::new();
        let mut completion_counts = BTreeMap::<u64, (usize, usize)>::new();
        for (position, event) in events.iter().enumerate() {
            match event.event.as_str() {
                "response.output_item.added" => {
                    let index = event.data["output_index"].as_u64().unwrap();
                    let item = &event.data["item"];
                    calls.insert(
                        index,
                        (
                            item["id"].as_str().unwrap().to_string(),
                            item["call_id"].as_str().unwrap().to_string(),
                            item["name"].as_str().unwrap().to_string(),
                            String::new(),
                        ),
                    );
                    completion_counts.insert(index, (0, 0));
                }
                "response.function_call_arguments.delta" => {
                    let index = event.data["output_index"].as_u64().unwrap();
                    calls
                        .get_mut(&index)
                        .unwrap()
                        .3
                        .push_str(event.data["delta"].as_str().expect("arguments delta"));
                    assert_eq!(event.data["item_id"], calls.get(&index).unwrap().0.as_str());
                    last_delta_positions.insert(index, position);
                }
                "response.function_call_arguments.done" => {
                    let index = event.data["output_index"].as_u64().unwrap();
                    assert_eq!(event.data["item_id"], calls.get(&index).unwrap().0.as_str());
                    assert!(position > last_delta_positions[&index]);
                    completion_counts.get_mut(&index).unwrap().0 += 1;
                }
                "response.output_item.done" => {
                    let index = event.data["output_index"].as_u64().unwrap();
                    assert_eq!(
                        event.data["item"]["id"],
                        calls.get(&index).unwrap().0.as_str()
                    );
                    assert!(position > last_delta_positions[&index]);
                    completion_counts.get_mut(&index).unwrap().1 += 1;
                }
                _ => {}
            }
        }
        assert_eq!(
            calls,
            BTreeMap::from([
                (
                    0,
                    (
                        calls[&0].0.clone(),
                        "call_read_a".into(),
                        "read_file".into(),
                        r#"{"path":"/a"}"#.into()
                    )
                ),
                (
                    1,
                    (
                        calls[&1].0.clone(),
                        "call_read_b".into(),
                        "read_file".into(),
                        r#"{"path":"/b"}"#.into()
                    )
                )
            ])
        );
        assert_eq!(
            completion_counts,
            BTreeMap::from([(0, (1, 1)), (1, (1, 1))])
        );

        let completed = events
            .iter()
            .find(|event| event.event == "response.completed")
            .expect("missing response.completed");
        let output = completed.data["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), 2);
        for (index, item) in output.iter().enumerate() {
            let call = &calls[&(index as u64)];
            assert_eq!(item["id"], call.0);
            assert_eq!(item["call_id"], call.1);
            assert_eq!(item["name"], call.2);
            assert_eq!(item["arguments"], call.3);
        }

        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn function_call_output_round_trip_reaches_the_chat_engine() {
    temp_env::async_with_vars(ENV, async {
        let first_script = load_agent_fixture("fragmented-tool.sse").await.unwrap();
        let second_script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start([first_script, second_script]).await;

        let first_response = post_responses(
            &svc,
            &json!({
                "model": MODEL,
                "input": "List /tmp",
                "stream": false,
                "max_output_tokens": 128,
                "tools": [tool("list_directory")]
            }),
        )
        .await;
        assert_eq!(first_response.status(), reqwest::StatusCode::OK);
        let first_body: Value = first_response.json().await.unwrap();
        let function_call = first_body["output"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "function_call")
            .expect("first response did not contain a function call")
            .clone();
        let call_id = function_call["call_id"]
            .as_str()
            .expect("function call missing call_id")
            .to_string();

        let second_response = post_responses(
            &svc,
            &json!({
                "model": MODEL,
                "stream": false,
                "max_output_tokens": 64,
                "tools": [tool("list_directory")],
                "input": [
                    {"role": "user", "content": "List /tmp"},
                    function_call,
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": "[\"a.txt\"]"
                    }
                ]
            }),
        )
        .await;
        assert_eq!(second_response.status(), reqwest::StatusCode::OK);
        let second_body: Value = second_response.json().await.unwrap();
        assert_eq!(second_body["output"][0]["content"][0]["text"], "Pong.");

        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 2);
        assert_eq!(svc.engine.remaining_scripts().await, 0);
        match &requests[1].inner.messages[..] {
            [
                ChatCompletionRequestMessage::User(user),
                ChatCompletionRequestMessage::Assistant(assistant),
                ChatCompletionRequestMessage::Tool(tool_result),
            ] => {
                assert!(matches!(
                    &user.content,
                    ChatCompletionRequestUserMessageContent::Text(text) if text == "List /tmp"
                ));
                assert!(assistant.content.is_none());
                let calls = assistant.tool_calls.as_deref().expect("tool calls missing");
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].id, "call_list_directory");
                assert_eq!(calls[0].function.name, "list_directory");
                assert_eq!(calls[0].function.arguments, r#"{"path":"/tmp"}"#);
                assert_eq!(tool_result.tool_call_id, "call_list_directory");
                assert!(matches!(
                    &tool_result.content,
                    ChatCompletionRequestToolMessageContent::Text(text)
                        if text == r#"["a.txt"]"#
                ));
            }
            other => panic!("unexpected translated round-trip messages: {other:#?}"),
        }

        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn function_call_output_image_without_detail_reaches_the_chat_engine() {
    temp_env::async_with_vars(ENV, async {
        let script = load_agent_fixture("text.sse").await.unwrap();
        let svc = HarnessService::start([script]).await;
        let image_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==";

        let response = post_responses(
            &svc,
            &json!({
                "model": MODEL,
                "max_output_tokens": 64,
                "input": [
                    {"role": "user", "content": "What is the dominant color?"},
                    {"type": "function_call", "call_id": "call_1", "name": "screenshot", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "call_1", "output": [
                        {"type": "input_image", "image_url": image_url}
                    ]}
                ],
                "tools": [tool("screenshot")]
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let _ = response.bytes().await.unwrap();

        let requests = svc.engine.take_requests().await;
        let [request] = &requests[..] else {
            panic!("expected one chat-engine request, got {}", requests.len());
        };
        let [
            ChatCompletionRequestMessage::User(_),
            ChatCompletionRequestMessage::Assistant(_),
            ChatCompletionRequestMessage::Tool(tool_result),
        ] = &request.inner.messages[..]
        else {
            panic!("unexpected translated messages: {:#?}", request.inner.messages);
        };
        assert_eq!(tool_result.tool_call_id, "call_1");
        let ChatCompletionRequestToolMessageContent::Array(parts) = &tool_result.content else {
            panic!("expected multimodal tool content");
        };
        assert_eq!(parts.len(), 1);
        let ChatCompletionRequestToolMessageContentPart::ImageUrl(image) = &parts[0] else {
            panic!("expected image part");
        };
        let image = image.image_url.as_ref().unwrap();
        assert_eq!(image.url.as_str(), image_url);
        assert_eq!(image.detail, Some(ImageDetail::Auto));
        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn invalid_image_url_returns_bad_request() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;

        let response = post_responses(
            &svc,
            &json!({
                "model": MODEL,
                "input": [
                    {"role": "user", "content": "What is in the screenshot?"},
                    {"type": "function_call", "call_id": "call_1", "name": "screenshot", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "call_1", "output": [
                        {"type": "input_image", "image_url": "not-a-url"}
                    ]}
                ]
            }),
        )
        .await;

        assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["code"], 400);
        assert_eq!(body["type"], "Bad Request");
        assert_eq!(
            body["message"],
            "Failed to convert responses request: Invalid image URL: relative URL without a base"
        );
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

// ---------------------------------------------------------------------------
// POST /v1/responses/input_tokens
// ---------------------------------------------------------------------------

async fn post_input_tokens(svc: &HarnessService, body: &Value) -> reqwest::Response {
    svc.client
        .post(format!("{}/v1/responses/input_tokens", svc.base_url))
        .json(body)
        .send()
        .await
        .expect("POST /v1/responses/input_tokens failed")
}

#[tokio::test]
#[serial]
async fn input_tokens_counts_input() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let response =
            post_input_tokens(&svc, &json!({"model": MODEL, "input": "Hello, world!"})).await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);

        let body: Value = response.json().await.unwrap();
        assert_eq!(body["object"], "response.input_tokens");
        assert!(
            body["input_tokens"].as_u64().unwrap() > 0,
            "expected a non-zero count, got {body}"
        );

        // Counting is pre-flight only; it must never reach a backend.
        assert_eq!(svc.engine.take_requests().await.len(), 0);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn input_tokens_uses_reasoning_replay_precedence() {
    use base64::{Engine, engine::general_purpose::STANDARD};

    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let encoded = format!("trtllm-reasoning-v1:{}", STANDARD.encode("x".repeat(3000)));
        let summary = json!([{ "type": "summary_text", "text": "fallback" }]);
        for (reasoning, expected) in [
            (
                json!({"type":"reasoning", "summary":[], "encrypted_content":encoded}),
                1003,
            ),
            (
                json!({"type":"reasoning", "summary":summary, "encrypted_content":encoded,
                       "content":[{"type":"reasoning_text", "text":"plain"}]}),
                4,
            ),
            (
                json!({"type":"reasoning", "summary":summary, "encrypted_content":"foreign"}),
                5,
            ),
        ] {
            let response =
                post_input_tokens(&svc, &json!({"model":MODEL, "input":[reasoning]})).await;
            assert_eq!(response.status(), reqwest::StatusCode::OK);
            assert_eq!(
                response.json::<Value>().await.unwrap()["input_tokens"],
                expected
            );
        }
        assert!(svc.engine.take_requests().await.is_empty());
        svc.shutdown().await;
    })
    .await;
}

/// The endpoint must answer for models this frontend does not serve.
///
#[tokio::test]
#[serial]
async fn input_tokens_does_not_gate_on_model() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let response = post_input_tokens(
            &svc,
            &json!({
                "model": "dynamo/deepseek-ai/deepseek-v4-pro-sglang",
                "input": "Hello, world!"
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        assert_eq!(
            response.json::<Value>().await.unwrap()["object"],
            "response.input_tokens"
        );

        // `model` is optional entirely.
        let response = post_input_tokens(&svc, &json!({"input": "Hello, world!"})).await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);

        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn input_tokens_counts_instructions_and_tools() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let input = json!({"model": MODEL, "input": "List /tmp"});
        let baseline = post_input_tokens(&svc, &input).await;
        assert_eq!(baseline.status(), reqwest::StatusCode::OK);
        let baseline = baseline.json::<Value>().await.unwrap()["input_tokens"]
            .as_u64()
            .unwrap();

        let augmented = post_input_tokens(
            &svc,
            &json!({
                "model": MODEL,
                "input": "List /tmp",
                "instructions": "You are a careful filesystem assistant.",
                "tools": [tool("list_directory")]
            }),
        )
        .await;
        assert_eq!(augmented.status(), reqwest::StatusCode::OK);
        let augmented = augmented.json::<Value>().await.unwrap()["input_tokens"]
            .as_u64()
            .unwrap();

        assert!(
            augmented > baseline,
            "instructions and tools should add tokens: {augmented} vs {baseline}"
        );
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
#[serial]
async fn input_tokens_rejects_malformed_json() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let response = svc
            .client
            .post(format!("{}/v1/responses/input_tokens", svc.base_url))
            .header("content-type", "application/json")
            .body("{\"input\": ")
            .send()
            .await
            .expect("POST /v1/responses/input_tokens failed");
        assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);

        // Same error envelope `/v1/responses` produces for a malformed body.
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["code"], 400);
        assert_eq!(body["type"], "Bad Request");
        assert!(
            body["message"]
                .as_str()
                .unwrap()
                .contains("Failed to deserialize the JSON body"),
            "unexpected error message: {body}"
        );
        svc.shutdown().await;
    })
    .await;
}

/// A tool-using conversation, in the exact item shapes a chat-to-Responses
/// converter emits: `function_call` / `function_call_output` items carrying
/// neither `id` nor `status`. Agent clients send these on every turn after the
/// first, so they need to survive the full HTTP path, not just the estimator's
/// own unit tests.
#[tokio::test]
#[serial]
async fn input_tokens_accepts_tool_call_conversation_items() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let response = post_input_tokens(
            &svc,
            &json!({
                "model": "dynamo/deepseek-ai/deepseek-v4-pro-sglang",
                "instructions": "You are a careful filesystem assistant.",
                "input": [
                    {"role": "user", "content": "List /tmp"},
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "list_directory",
                        "arguments": r#"{"path":"/tmp"}"#
                    },
                    {
                        "type": "function_call_output",
                        "call_id": "call_1",
                        "output": r#"["a.txt"]"#
                    }
                ],
                "tools": [tool("list_directory")]
            }),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);

        let body: Value = response.json().await.unwrap();
        assert_eq!(body["object"], "response.input_tokens");
        assert!(
            body["input_tokens"].as_u64().unwrap() > 0,
            "tool-call items should contribute to the count, got {body}"
        );

        let extended = json!({
            "model": "dynamo/deepseek-ai/deepseek-v4-pro-sglang",
            "instructions": "You are a careful filesystem assistant.",
            "input": [
                {"type": "additional_tools", "tools": [tool("list_directory")]},
                {"role": "user", "content": "List /tmp"},
                {"type": "function_call", "call_id": "call_1", "name": "list_directory",
                    "arguments": r#"{"path":"/tmp"}"#},
                {"type": "custom_tool_call_output", "call_id": "call_1", "output": r#"["a.txt"]"#}
            ]
        });
        let counted = post_input_tokens(&svc, &extended).await;
        assert_eq!(counted.status(), reqwest::StatusCode::OK);
        assert_eq!(counted.json::<Value>().await.unwrap(), body);
        svc.shutdown().await;
    })
    .await;
}

/// Pins the estimator's coalescing model against the converter that defines it.
///
/// `CountInputTokensRequest::estimate_tokens` charges one assistant role marker
/// per *flushed* pending assistant message, not one per assistant-side item,
/// because `convert_input_items_to_messages` accumulates them. That equivalence
/// is asserted here against the real converter: the same items go to both
/// endpoints, and the chat messages the engine actually receives are the ground
/// truth for how many role markers the count should have paid.
#[tokio::test]
#[serial]
async fn parallel_tool_calls_are_one_assistant_message_for_both_endpoints() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([load_agent_fixture("text.sse").await.unwrap()]).await;
        let input = json!([
            {"role": "user", "content": "List /tmp and /var"},
            {"type": "function_call", "call_id": "c1", "name": "ls", "arguments": "{\"p\":\"/tmp\"}"},
            {"type": "function_call", "call_id": "c2", "name": "ls", "arguments": "{\"p\":\"/var\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "a"},
            {"type": "function_call_output", "call_id": "c2", "output": "b"}
        ]);

        let counted = post_input_tokens(&svc, &json!({"model": MODEL, "input": input})).await;
        assert_eq!(counted.status(), reqwest::StatusCode::OK);
        assert!(counted.json::<Value>().await.unwrap()["input_tokens"].as_u64().unwrap() > 0);

        let generated = post_responses(
            &svc,
            &json!({"model": MODEL, "input": input, "stream": false}),
        )
        .await;
        assert_eq!(generated.status(), reqwest::StatusCode::OK);

        // Two parallel calls collapse into ONE assistant message; each output
        // is its own tool message. Four items, three messages — which is why
        // the estimate pays one assistant marker here, not two.
        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 1);
        match &requests[0].inner.messages[..] {
            [
                ChatCompletionRequestMessage::User(_),
                ChatCompletionRequestMessage::Assistant(assistant),
                ChatCompletionRequestMessage::Tool(_),
                ChatCompletionRequestMessage::Tool(_),
            ] => {
                assert_eq!(
                    assistant.tool_calls.as_deref().map(<[_]>::len),
                    Some(2),
                    "both calls should ride on the single assistant message"
                );
            }
            other => panic!("unexpected coalescing: {other:#?}"),
        }

        svc.shutdown().await;
    })
    .await;
}

/// A tool shape the pinned `async-openai` cannot model must not fail the count.
///
/// Callers forward tool definitions verbatim, including Chat-Completions-style
/// `custom` tools and types newer than the pin. Tools contribute almost nothing
/// to the estimate, so rejecting the body over one would hand back the very
/// error this endpoint exists to stop — and silently, since callers treat a
/// failed count as "fall back to a local tokenizer".
#[tokio::test]
#[serial]
async fn input_tokens_tolerates_tool_shapes_it_cannot_model() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        let count = async |body: Value| {
            let response = post_input_tokens(&svc, &body).await;
            assert_eq!(response.status(), reqwest::StatusCode::OK);
            response.json::<Value>().await.unwrap()["input_tokens"]
                .as_u64()
                .unwrap()
        };

        let baseline = count(json!({"model": "m", "input": "Hello, world!"})).await;

        // Unmodelled tools are dropped, so the count matches the same body with
        // no `tools` key at all — they were worth nothing either way.
        for tools in [
            json!([{"type": "custom", "custom": {"name": "x"}}]),
            json!([{"type": "totally_new_tool", "whatever": {"a": 1}}]),
            json!([42, "nonsense", null]),
        ] {
            assert_eq!(
                count(json!({"model": "m", "input": "Hello, world!", "tools": tools})).await,
                baseline
            );
        }

        // Dropping is per-entry: a usable function tool alongside an unusable
        // one still counts.
        assert!(
            count(json!({
                "model": "m",
                "input": "Hello, world!",
                "tools": [{"type": "custom", "custom": {"name": "x"}}, tool("list_directory")]
            }))
            .await
                > baseline
        );

        svc.shutdown().await;
    })
    .await;
}

/// A trailing slash on `DYN_HTTP_SVC_RESPONSES_PATH` must not leak into the
/// derived subroute.
///
/// `/custom/` is a working parent configuration — axum matches `POST /custom/`
/// — but appending naively would register `/custom//input_tokens`, which axum
/// does not treat as equivalent to the `/custom/input_tokens` a client calls.
#[tokio::test]
#[serial]
async fn input_tokens_path_normalizes_a_trailing_slash_parent() {
    temp_env::async_with_vars(
        [
            (DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("0")),
            ("DYN_HTTP_SVC_RESPONSES_PATH", Some("/custom/")),
        ],
        async {
            let svc = HarnessService::start([]).await;

            let response = svc
                .client
                .post(format!("{}/custom/input_tokens", svc.base_url))
                .json(&json!({"model": "m", "input": "Hello, world!"}))
                .send()
                .await
                .expect("POST /custom/input_tokens failed");
            assert_eq!(response.status(), reqwest::StatusCode::OK);
            assert_eq!(
                response.json::<Value>().await.unwrap()["object"],
                "response.input_tokens"
            );

            // The doubled-slash form is what the bug produced; it must not be
            // what got registered instead.
            let doubled = svc
                .client
                .post(format!("{}/custom//input_tokens", svc.base_url))
                .json(&json!({"model": "m", "input": "Hello, world!"}))
                .send()
                .await
                .expect("POST /custom//input_tokens failed");
            assert_eq!(doubled.status(), reqwest::StatusCode::NOT_FOUND);

            svc.shutdown().await;
        },
    )
    .await;
}

/// AIPerf multimodal `/v1/responses` payloads without and with `type: "message"` (#9468).
#[tokio::test]
#[serial]
async fn aiperf_multimodal_easy_and_explicit_message_payloads_succeed() {
    temp_env::async_with_vars(ENV, async {
        let svc =
            HarnessService::start(vec![load_agent_fixture("text.sse").await.unwrap(); 2]).await;
        let img = json!({"type": "input_image", "image_url": "data:image/png;base64,abc"});
        let easy = json!([
            {"role": "user", "content": [{"type": "input_text", "text": "Hi"}, img.clone()]},
            {"role": "user", "content": [{"type": "input_text", "text": "And another?"}]},
        ]);
        for input in [
            easy,
            json!([{"type": "message", "role": "user", "content": [img]}]),
        ] {
            let resp = post_responses(&svc, &json!({"model": MODEL, "input": input})).await;
            assert_eq!(resp.status(), reqwest::StatusCode::OK);
        }
        assert_eq!(svc.engine.take_requests().await.len(), 2);
        svc.shutdown().await;
    })
    .await;
}
