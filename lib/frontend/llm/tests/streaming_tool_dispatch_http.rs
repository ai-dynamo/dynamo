// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stream-level coverage for `event: tool_call_dispatch`.
//!
//! These tests drive the real chat-completions streaming handler over HTTP and
//! read the SSE frames a client actually receives, so they observe where the
//! handler places the dispatch event relative to the ordinary data frames
//! produced by `EventConverter`, and that no ordinary frame is lost.

use std::sync::Arc;
use std::time::Duration;

use dynamo_frontend_protocols::Annotated;
use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse;
use dynamo_llm::http::service::service_v2::HttpService;
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_protocols::types::{
    ChatChoiceStream, ChatCompletionMessageToolCallChunk, ChatCompletionStreamResponseDelta,
    CreateChatCompletionStreamResponse, FinishReason, FunctionCallStream, FunctionType,
};
use dynamo_runtime::CancellationToken;
use serde_json::json;

// The shared modules are included by several test binaries; this one does not
// use every helper they offer.
#[allow(dead_code)]
#[path = "common/ports.rs"]
mod ports;
#[allow(dead_code)]
#[path = "common/scripted_chat_engine.rs"]
mod scripted_chat_engine;

use ports::bind_random_port;
use scripted_chat_engine::ScriptedChatEngine;

const MODEL: &str = "tool-dispatch-model";

/// A delta carrying one tool-call fragment for choice 0, inner index 0.
fn fragment(
    id: Option<&str>,
    name: Option<&str>,
    arguments: Option<&str>,
) -> NvCreateChatCompletionStreamResponse {
    chunk(choice(
        Some(vec![ChatCompletionMessageToolCallChunk {
            index: 0,
            id: id.map(str::to_string),
            r#type: Some(FunctionType::Function),
            function: Some(FunctionCallStream {
                name: name.map(str::to_string),
                arguments: arguments.map(str::to_string),
            }),
            custom: None,
        }]),
        None,
    ))
}

/// A delta whose only content is the terminal `finish_reason`.
fn finish(reason: FinishReason) -> NvCreateChatCompletionStreamResponse {
    chunk(choice(None, Some(reason)))
}

#[allow(deprecated)]
fn choice(
    tool_calls: Option<Vec<ChatCompletionMessageToolCallChunk>>,
    finish_reason: Option<FinishReason>,
) -> ChatChoiceStream {
    ChatChoiceStream {
        token_ids: None,
        index: 0,
        delta: ChatCompletionStreamResponseDelta {
            content: None,
            function_call: None,
            tool_calls,
            role: None,
            refusal: None,
            reasoning_content: None,
        },
        finish_reason,
        logprobs: None,
    }
}

fn chunk(choice: ChatChoiceStream) -> NvCreateChatCompletionStreamResponse {
    NvCreateChatCompletionStreamResponse {
        message_boundary: None,
        inner: CreateChatCompletionStreamResponse {
            id: "tool-dispatch-stream".to_string(),
            choices: vec![choice],
            created: 1234567890,
            model: MODEL.to_string(),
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
    }
}

/// Run `script` through a real streaming request and label every SSE frame the
/// client receives, in wire order.
///
/// Ordinary frames are labelled by what the client can see in them, so a lost or
/// reordered frame changes the label sequence rather than only its length.
async fn wire_labels(
    script: Vec<NvCreateChatCompletionStreamResponse>,
    allowlisted_tool: Option<&str>,
) -> Vec<String> {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .host("127.0.0.1")
        .enable_chat_endpoints(true)
        .enable_streaming_tool_dispatch(true)
        .build()
        .expect("failed to build HTTP service");

    let card = ModelDeploymentCard::with_name_only(MODEL);
    service
        .model_manager()
        .add_chat_completions_model(
            MODEL,
            card.mdcsum(),
            Arc::new(ScriptedChatEngine::new([Ok(script
                .into_iter()
                .map(Annotated::from_data)
                .collect())])),
        )
        .expect("failed to register scripted model");

    let cancel = CancellationToken::new();
    let task = service.spawn_with_listener(cancel.clone(), listener).await;

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .no_proxy()
        .build()
        .expect("failed to build HTTP client");
    let base_url = format!("http://127.0.0.1:{port}");
    tokio::time::timeout(Duration::from_secs(5), async {
        while client
            .get(format!("{base_url}/health"))
            .send()
            .await
            .is_err()
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("HTTP service did not become ready");

    let mut request = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
    });
    if let Some(name) = allowlisted_tool {
        request["tools"] = json!([{"type": "function", "function": {"name": name}}]);
        request["parallel_tool_calls"] = json!(false);
        request["tool_choice"] = json!({
            "type": "allowed_tools",
            "allowed_tools": {
                "mode": "required",
                "tools": [{"type": "function", "function": {"name": name}}],
            },
        });
    }

    let response = client
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&request)
        .send()
        .await
        .expect("streaming request failed");
    assert!(response.status().is_success(), "{response:?}");
    let body = tokio::time::timeout(Duration::from_secs(10), response.text())
        .await
        .expect("stream did not finish")
        .expect("failed to read SSE body");

    cancel.cancel();
    let _ = tokio::time::timeout(Duration::from_secs(2), task).await;

    let labels = label_frames(&body);
    assert!(
        !labels.is_empty(),
        "no SSE frames were received. Body:\n{body}"
    );
    labels
}

fn label_frames(body: &str) -> Vec<String> {
    let mut labels = Vec::new();
    for raw in body.split("\n\n") {
        let mut event = None;
        let mut data: Option<String> = None;
        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix("event:") {
                event = Some(rest.trim().to_string());
            } else if let Some(rest) = line.strip_prefix("data:") {
                data.get_or_insert_with(String::new).push_str(rest.trim());
            }
        }
        // Keep-alive frames are bare `:` comments and carry no data.
        let Some(data) = data else { continue };
        labels.push(match event.as_deref() {
            Some(name) => format!("{name}:{}", dispatched_arguments(&data)),
            None if data == "[DONE]" => "done".to_string(),
            None => format!("data:{}", delta_summary(&data)),
        });
    }
    labels
}

/// The assembled argument string a dispatch event carries.
fn dispatched_arguments(data: &str) -> String {
    let json: serde_json::Value =
        serde_json::from_str(data).unwrap_or_else(|e| panic!("dispatch frame is not JSON: {e}"));
    json["tool_call"]["function"]["arguments"]
        .as_str()
        .unwrap_or("<missing>")
        .to_string()
}

/// What an ordinary chat-completion chunk shows the client.
fn delta_summary(data: &str) -> String {
    let json: serde_json::Value =
        serde_json::from_str(data).unwrap_or_else(|e| panic!("data frame is not JSON: {e}"));
    let choice = &json["choices"][0];
    let call = &choice["delta"]["tool_calls"][0];
    match (
        call["function"]["arguments"].as_str(),
        choice["finish_reason"].as_str(),
    ) {
        (Some(arguments), Some(reason)) => format!("args={arguments};finish={reason}"),
        (Some(arguments), None) => format!("args={arguments}"),
        (None, Some(reason)) => format!("finish={reason}"),
        (None, None) => format!("open={}", call["function"]["name"].as_str().unwrap_or("?")),
    }
}

/// Argument fragments that only become valid JSON on the last one. The dispatch
/// event must reach the client before the ordinary frame carrying that last
/// fragment, and every ordinary frame must still be delivered, in order.
#[tokio::test]
async fn dispatch_event_precedes_the_completing_frame_on_the_wire() {
    let labels = wire_labels(
        vec![
            fragment(Some("call_1"), Some("create_file"), None),
            fragment(None, None, Some(r#"{"path""#)),
            fragment(None, None, Some(r#":"/a/very"#)),
            fragment(None, None, Some(r#"/long/file"}"#)),
            finish(FinishReason::ToolCalls),
        ],
        None,
    )
    .await;

    assert_eq!(
        labels,
        vec![
            "data:open=create_file",
            r#"data:args={"path""#,
            r#"data:args=:"/a/very"#,
            r#"tool_call_dispatch:{"path":"/a/very/long/file"}"#,
            r#"data:args=/long/file"}"#,
            "data:finish=tool_calls",
            "done",
        ],
    );
}

/// Truncated arguments never become valid JSON, so no dispatch event may appear,
/// while the ordinary frames carrying the fragments are still all delivered.
#[tokio::test]
async fn truncated_arguments_never_dispatch_on_the_wire() {
    for allowlisted_tool in [None, Some("create_file")] {
        let labels = wire_labels(
            vec![
                fragment(Some("call_1"), Some("create_file"), None),
                fragment(None, None, Some(r#"{"path""#)),
                finish(FinishReason::Length),
            ],
            allowlisted_tool,
        )
        .await;

        assert_eq!(
            labels,
            vec![
                "data:open=create_file",
                r#"data:args={"path""#,
                "data:finish=length",
                "done",
            ],
        );
    }
}

#[tokio::test]
async fn length_finish_suppresses_dispatch_when_the_same_chunk_completes_the_call() {
    let mut terminal = fragment(None, Some("create_file"), Some(r#":"/file"}"#));
    terminal.inner.choices[0].finish_reason = Some(FinishReason::Length);
    let prefix = fragment(Some("call_1"), None, Some(r#"{"path""#));

    let ordinary = wire_labels(vec![prefix.clone(), terminal.clone()], None).await;
    assert_eq!(
        ordinary,
        [
            r#"data:args={"path""#,
            r#"data:args=:"/file"};finish=length"#,
            "done",
        ],
    );

    let allowlisted = wire_labels(vec![prefix, terminal], Some("create_file")).await;
    assert_eq!(
        allowlisted,
        [r#"data:args={"path":"/file"};finish=length"#, "done"],
    );
}

#[tokio::test]
async fn allowlisted_call_dispatches_after_delayed_identity_and_complete_arguments() {
    // The ID arrives while arguments are buffered, or only after the name.
    for (buffered_id, late_id) in [(Some("call_1"), None), (None, Some("call_1"))] {
        let mut completing_chunk = fragment(late_id, None, Some(r#"/long/file"}"#));
        completing_chunk.inner.choices[0]
            .delta
            .tool_calls
            .as_mut()
            .unwrap()
            .push(ChatCompletionMessageToolCallChunk {
                index: 1,
                id: Some("call_2".to_string()),
                r#type: Some(FunctionType::Function),
                function: Some(FunctionCallStream {
                    name: Some("create_file".to_string()),
                    arguments: Some(r#"{"path":"/ignored"}"#.to_string()),
                }),
                custom: None,
            });
        let labels = wire_labels(
            vec![
                fragment(buffered_id, None, Some(r#"{"path""#)),
                fragment(None, Some("create_file"), Some(r#":"/a/very"#)),
                completing_chunk,
                finish(FinishReason::ToolCalls),
            ],
            Some("create_file"),
        )
        .await;

        // With parallel_tool_calls: false, fragments are held until the call has
        // both an ID and a name, so a late ID releases the arguments in one delta.
        let expected: &[&str] = if late_id.is_some() {
            &[
                r#"tool_call_dispatch:{"path":"/a/very/long/file"}"#,
                r#"data:args={"path":"/a/very/long/file"}"#,
                "data:finish=tool_calls",
                "done",
            ]
        } else {
            &[
                r#"data:args={"path":"/a/very"#,
                r#"tool_call_dispatch:{"path":"/a/very/long/file"}"#,
                r#"data:args=/long/file"}"#,
                "data:finish=tool_calls",
                "done",
            ]
        };
        assert_eq!(labels, expected);
    }
}

fn tool_call(
    index: u32,
    id: Option<&str>,
    name: Option<&str>,
    arguments: Option<&str>,
) -> NvCreateChatCompletionStreamResponse {
    chunk(choice(
        Some(vec![ChatCompletionMessageToolCallChunk {
            index,
            id: id.map(str::to_string),
            r#type: Some(FunctionType::Function),
            function: Some(FunctionCallStream {
                name: name.map(str::to_string),
                arguments: arguments.map(str::to_string),
            }),
            custom: None,
        }]),
        None,
    ))
}

/// Stream `script` for a request with `parallel_tool_calls: false` and return
/// the tool calls the client receives, as `index:id:name:arguments` per frame.
async fn single_tool_wire_calls(script: Vec<NvCreateChatCompletionStreamResponse>) -> Vec<String> {
    single_tool_wire_calls_with_tools(
        script,
        json!([
            {"type": "function", "function": {"name": "get_weather"}},
            {"type": "function", "function": {"name": "get_time"}},
        ]),
    )
    .await
}

async fn single_tool_wire_calls_with_tools(
    script: Vec<NvCreateChatCompletionStreamResponse>,
    tools: serde_json::Value,
) -> Vec<String> {
    let (listener, port) = bind_random_port().await;
    let service = HttpService::builder()
        .port(port)
        .host("127.0.0.1")
        .enable_chat_endpoints(true)
        .build()
        .expect("failed to build HTTP service");
    let card = ModelDeploymentCard::with_name_only(MODEL);
    service
        .model_manager()
        .add_chat_completions_model(
            MODEL,
            card.mdcsum(),
            Arc::new(ScriptedChatEngine::new([Ok(script
                .into_iter()
                .map(Annotated::from_data)
                .collect())])),
        )
        .expect("failed to register scripted model");
    let cancel = CancellationToken::new();
    let task = service.spawn_with_listener(cancel.clone(), listener).await;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .no_proxy()
        .build()
        .expect("failed to build HTTP client");
    let base_url = format!("http://127.0.0.1:{port}");
    tokio::time::timeout(Duration::from_secs(5), async {
        while client
            .get(format!("{base_url}/health"))
            .send()
            .await
            .is_err()
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("HTTP service did not become ready");

    let request = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
        "tools": tools,
        "parallel_tool_calls": false,
    });
    let body = client
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&request)
        .send()
        .await
        .expect("streaming request failed")
        .text()
        .await
        .expect("failed to read SSE body");
    cancel.cancel();
    let _ = tokio::time::timeout(Duration::from_secs(2), task).await;

    let mut calls = Vec::new();
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let json: serde_json::Value = serde_json::from_str(data).expect("data frame is not JSON");
        for call in json["choices"][0]["delta"]["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
        {
            calls.push(format!(
                "{}:{}:{}:{}",
                call["index"],
                call["id"].as_str().unwrap_or("-"),
                call["function"]["name"]
                    .as_str()
                    .or(call["custom"]["name"].as_str())
                    .unwrap_or("-"),
                call["function"]["arguments"]
                    .as_str()
                    .or(call["custom"]["input"].as_str())
                    .unwrap_or("-"),
            ));
        }
    }
    calls
}

/// A call that never gets an id must not take the single slot from a
/// complete later call (#16212).
#[tokio::test]
async fn single_tool_call_falls_back_to_a_complete_later_call() {
    let calls = single_tool_wire_calls(vec![
        tool_call(0, None, None, Some(r#"{"city":"SF"}"#)),
        tool_call(1, Some("call_2"), Some("get_time"), Some(r#"{"tz":"PST"}"#)),
        finish(FinishReason::ToolCalls),
    ])
    .await;
    assert_eq!(calls, [r#"0:call_2:get_time:{"tz":"PST"}"#]);
}

#[tokio::test]
async fn single_tool_call_forwards_a_complete_first_call() {
    let calls = single_tool_wire_calls(vec![
        tool_call(
            0,
            Some("call_1"),
            Some("get_weather"),
            Some(r#"{"city":"SF"}"#),
        ),
        tool_call(1, Some("call_2"), Some("get_time"), Some(r#"{"tz":"PST"}"#)),
        finish(FinishReason::ToolCalls),
    ])
    .await;
    assert_eq!(calls, [r#"0:call_1:get_weather:{"city":"SF"}"#]);
}

#[tokio::test]
async fn single_tool_call_falls_back_when_the_stream_ends_without_a_finish_reason() {
    let calls = single_tool_wire_calls(vec![
        tool_call(0, Some("call_1"), None, Some("{}")),
        tool_call(1, Some("call_2"), Some("get_time"), Some("{}")),
    ])
    .await;
    assert_eq!(calls, ["0:call_2:get_time:{}"]);
}

/// Custom-tool calls reach the filter with their name in `custom.name`.
#[tokio::test]
async fn single_tool_call_forwards_a_custom_tool_call() {
    let calls = single_tool_wire_calls_with_tools(
        vec![
            tool_call(
                0,
                Some("call_1"),
                Some("run_python"),
                Some(r#"{"input":"print(1)"}"#),
            ),
            finish(FinishReason::ToolCalls),
        ],
        json!([{"type": "custom", "custom": {"name": "run_python", "format": {"type": "text"}}}]),
    )
    .await;
    assert_eq!(calls, ["0:call_1:run_python:print(1)"]);
}

/// Arguments that arrive before the id and name are released with them as one
/// entry: a client that adopts its first `tool_calls` array as-is (e.g. the
/// OpenAI Python SDK) must not see two calls.
#[tokio::test]
async fn single_tool_call_merges_fragments_buffered_before_identity() {
    let calls = single_tool_wire_calls(vec![
        tool_call(0, None, None, Some(r#"{"city":"#)),
        tool_call(0, Some("call_1"), Some("get_weather"), Some(r#""SF"}"#)),
        finish(FinishReason::ToolCalls),
    ])
    .await;
    assert_eq!(calls, [r#"0:call_1:get_weather:{"city":"SF"}"#]);
}

/// Fragments whose ids conflict are not merged into one valid-looking call, so
/// the dispatch assembler still sees the conflict and fails closed.
#[tokio::test]
async fn single_tool_call_keeps_an_identity_conflict_visible() {
    let calls = single_tool_wire_calls(vec![
        tool_call(0, Some("call_a"), None, Some("{")),
        tool_call(0, Some("call_b"), Some("get_time"), Some("}")),
        finish(FinishReason::ToolCalls),
    ])
    .await;
    assert_eq!(calls, ["0:call_a:-:{", "0:call_b:get_time:}"]);
}
