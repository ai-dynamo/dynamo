// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tool calls of the eight unified-parser families replayed through the HTTP service: the
//! preprocessor's replay engine behind a worker set, read back over SSE and unary responses.

use std::sync::Arc;

use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_runtime::config::environment_names as dynamo_env_names;
use futures::StreamExt;

use dynamo_preprocessor::OpenAIPreprocessor;
use dynamo_preprocessor::test_fixtures::UnifiedReplayEngine;

async fn start_unified_replay(
    family: &str,
    native: String,
    arguments: String,
    release: Option<Arc<tokio::sync::Semaphore>>,
    split_at: Option<usize>,
    pause_reached: Option<Arc<tokio::sync::Semaphore>>,
    chunk_sizes: Option<Vec<usize>>,
) -> (
    u16,
    dynamo_runtime::CancellationToken,
    tokio::task::JoinHandle<anyhow::Result<()>>,
) {
    use crate::http::service::service_v2::HttpService;
    let (tool, reason) = match family {
        "qwen3" => ("qwen3_coder", "qwen3"),
        "kimi_k2" => ("kimi_k2", "kimi_k25"),
        "glm47" => ("glm47", "glm45"),
        other => (other, other),
    };
    let mut card = ModelDeploymentCard::load_from_disk(
        "tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    card.runtime_config.tool_call_parser = Some(tool.into());
    card.runtime_config.reasoning_parser = Some(reason.into());
    card.worker_type = Some(dynamo_router_protocol::worker_type::WorkerType::Aggregated);
    card.needs.clear();
    let preprocessor = OpenAIPreprocessor::new(card.clone()).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let service = HttpService::builder()
        .host("127.0.0.1")
        .port(port)
        .enable_chat_endpoints(true)
        .enable_cmpl_endpoints(false)
        .build()
        .unwrap();
    // HTTP aggregation reads parser configuration from the selected worker
    // card, just as discovery does for a deployed model.
    let mut workers =
        dynamo_discovery::WorkerSet::new("replay-workers".into(), "replay-checksum".into(), card);
    workers.set_chat_engine(Arc::new(UnifiedReplayEngine {
        preprocessor,
        native,
        arguments,
        release,
        split_at,
        pause_reached,
        chunk_sizes,
    }));
    assert!(
        service
            .model_manager()
            .add_worker_set("replay", "replay-workers", workers)
    );
    let cancel = dynamo_runtime::CancellationToken::new();
    let join = service.spawn_with_listener(cancel.clone(), listener).await;
    (port, cancel, join)
}

// The backend cannot emit either continuation until the client releases it.
// This catches transport buffering even when the final aggregate is correct.
async fn paused_http_tool_progress(
    guided: bool,
    only_family: Option<&str>,
    require_keep_alive: bool,
) {
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser;
    assert!(
        unified_parser::parsers_v2_selected(),
        "run with DYN_PARSER_VERSION=2"
    );
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mut failures = Vec::new();
    for (shape, fields) in unified_parser::test_fixtures::write_file_progress_cases() {
        let expected_arguments: serde_json::Value =
            serde_json::from_str(&unified_parser::test_fixtures::ordered_arguments(&fields))
                .unwrap();
        for (family, native) in unified_parser::test_fixtures::native_write_file_calls(&fields) {
            if only_family.is_some_and(|only| family != only) {
                continue;
            }
            let glm_native = family == "glm47" && !guided;
            if glm_native {
                for marker in [" STAGE_TWO ", " END"] {
                    let (prefix, _) = native.split_once(marker).unwrap();
                    assert!(prefix.rfind("<arg_value>") > prefix.rfind("</arg_value>"));
                    assert!(!prefix.contains("</tool_call>"));
                }
            }
            for named in if guided {
                vec![false, true]
            } else {
                vec![false]
            } {
                let release = Arc::new(tokio::sync::Semaphore::new(0));
                let arguments = unified_parser::test_fixtures::ordered_arguments(&fields);
                let (port, cancel, join) = start_unified_replay(
                    family,
                    native.clone(),
                    arguments.clone(),
                    Some(release.clone()),
                    None,
                    None,
                    None,
                )
                .await;
                let choice = if !guided {
                    serde_json::json!("auto")
                } else if named {
                    serde_json::json!({"type":"function","function":{"name":"write_file"}})
                } else {
                    serde_json::json!("required")
                };
                let request = serde_json::json!({"model":"replay","messages":[{"role":"user","content":"write it"}],"stream":true,"tool_choice":choice,"tools":[{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"count":{"type":"integer"},"path":{"type":"string"},"content":{"type":"string"}}}}}]});
                let response = client
                    .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
                    .json(&request)
                    .send()
                    .await
                    .unwrap();
                assert!(response.status().is_success());
                let mut source = response.bytes_stream();
                let mut body = String::new();
                let mut pending = Vec::new();
                let mut arguments = String::new();
                let mut names = String::new();
                let mut ids = Vec::new();
                let mut finishes = Vec::new();
                let mut progress = Vec::new();
                let mut keep_alive_frames = 0;
                let buffered_kimi_native = family == "kimi_k3" && !guided;
                for expected in ["first content", "second content"] {
                    let reached = tokio::time::timeout(
                        if require_keep_alive && buffered_kimi_native && progress.is_empty() {
                            std::time::Duration::from_secs(17)
                        } else if buffered_kimi_native {
                            std::time::Duration::from_millis(100)
                        } else {
                            std::time::Duration::from_secs(2)
                        },
                        async {
                            while let Some(bytes) = source.next().await {
                                pending.extend_from_slice(&bytes.unwrap());
                                while let Some(end) = pending.iter().position(|byte| *byte == b'\n')
                                {
                                    let line =
                                        String::from_utf8(pending.drain(..=end).collect()).unwrap();
                                    body.push_str(&line);
                                    if line.starts_with(':') {
                                        keep_alive_frames += 1;
                                        continue;
                                    }
                                    read_replay_delta(
                                        &line,
                                        &mut names,
                                        &mut arguments,
                                        &mut ids,
                                        &mut finishes,
                                    );
                                }
                                if names == "write_file" && arguments.contains(expected) {
                                    return true;
                                }
                            }
                            false
                        },
                    )
                    .await
                    .unwrap_or(false);
                    progress.push(reached);
                    if glm_native && reached {
                        assert_eq!(ids.len(), 1, "{shape}: stable tool-call ID");
                        assert!(!ids[0].is_empty(), "{shape}: empty tool-call ID");
                        assert!(finishes.is_empty(), "{shape}: finished before closing tags");
                        assert!(serde_json::from_str::<serde_json::Value>(&arguments).is_err());
                    }
                    if buffered_kimi_native && !reached {
                        assert!(
                            names.is_empty(),
                            "{family}/{shape}: name escaped before completion"
                        );
                        assert!(
                            arguments.is_empty(),
                            "{family}/{shape}: arguments escaped before completion"
                        );
                        assert!(
                            ids.is_empty(),
                            "{family}/{shape}: ID escaped before completion"
                        );
                    }
                    if require_keep_alive && buffered_kimi_native && progress.len() == 1 {
                        assert!(
                            keep_alive_frames > 0,
                            "Kimi K3 response produced no SSE heartbeat while the call was buffered"
                        );
                        eprintln!(
                            "Kimi K3 paused HTTP fixture {shape}: native_bytes={} argument_bytes={} heartbeat_frames={keep_alive_frames}",
                            native.len(),
                            arguments.len()
                        );
                    }
                    release.add_permits(1);
                }
                tokio::time::timeout(std::time::Duration::from_secs(10), async {
                    while let Some(bytes) = source.next().await {
                        pending.extend_from_slice(&bytes.unwrap());
                        while let Some(end) = pending.iter().position(|byte| *byte == b'\n') {
                            let line = String::from_utf8(pending.drain(..=end).collect()).unwrap();
                            body.push_str(&line);
                            read_replay_delta(
                                &line,
                                &mut names,
                                &mut arguments,
                                &mut ids,
                                &mut finishes,
                            );
                        }
                    }
                })
                .await
                .unwrap();
                cancel.cancel();
                tokio::time::timeout(std::time::Duration::from_secs(5), join)
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap();
                assert!(body.contains("[DONE]"));
                assert_eq!(names, "write_file", "{family}/{choice}");
                assert_eq!(ids.len(), 1, "{family}/{choice}");
                assert_eq!(finishes, ["tool_calls"], "{family}/{choice}");
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(&arguments).unwrap(),
                    expected_arguments,
                    "{family}/{choice}"
                );
                eprintln!(
                    "paused HTTP {family}/{shape}/{choice}: first={} continued={} final=true",
                    progress[0], progress[1]
                );
                let expected_progress = if buffered_kimi_native {
                    [false, false]
                } else {
                    [true, true]
                };
                if progress != expected_progress {
                    failures.push(format!("{family}/{shape}/{choice}: {progress:?}"));
                }
                if require_keep_alive {
                    // The heartbeat check only needs one paused Kimi response. The
                    // progress replay tests own the full fixture and family sweep.
                    assert_eq!(progress, expected_progress, "{family}/{shape}/{choice}");
                    return;
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "paused HTTP progress failed: {failures:?}"
    );
}

fn read_replay_delta(
    line: &str,
    names: &mut String,
    arguments: &mut String,
    ids: &mut Vec<String>,
    finishes: &mut Vec<String>,
) {
    let Some(data) = line.trim_end().strip_prefix("data: ") else {
        return;
    };
    if data == "[DONE]" {
        return;
    }
    let event: serde_json::Value = serde_json::from_str(data).unwrap();
    for choice in event["choices"].as_array().unwrap() {
        if let Some(finish) = choice["finish_reason"].as_str() {
            finishes.push(finish.into());
        }
        if let Some(calls) = choice["delta"]["tool_calls"].as_array() {
            for call in calls {
                assert_eq!(call["index"], 0);
                if let Some(id) = call["id"].as_str() {
                    ids.push(id.into());
                }
                if let Some(name) = call["function"]["name"].as_str() {
                    names.push_str(name);
                }
                if let Some(value) = call["function"]["arguments"].as_str() {
                    arguments.push_str(value);
                }
            }
        }
    }
}

async fn replay_http_sse(
    family: &str,
    native: String,
    tool_name: &str,
    chunk_sizes: Option<Vec<usize>>,
) -> String {
    let (port, cancel, join) =
        start_unified_replay(family, native, "{}".into(), None, None, None, chunk_sizes).await;
    let response = reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model":"replay",
            "messages":[{"role":"user","content":"run the command"}],
            "stream":true,
            "tool_choice":"auto",
            "tools":[{"type":"function","function":{"name":tool_name,"parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"},"city":{"type":"string"}}}}}],
        }))
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success());
    let body = response.text().await.unwrap();
    cancel.cancel();
    tokio::time::timeout(std::time::Duration::from_secs(5), join)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    body
}

fn replay_tool_calls(body: &str) -> std::collections::BTreeMap<u32, (String, String)> {
    let mut calls = std::collections::BTreeMap::<u32, (String, String)>::new();
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let event: serde_json::Value = serde_json::from_str(data).unwrap();
        for choice in event["choices"].as_array().unwrap() {
            if let Some(tool_calls) = choice["delta"]["tool_calls"].as_array() {
                for call in tool_calls {
                    let index = call["index"].as_u64().unwrap() as u32;
                    let current = calls.entry(index).or_default();
                    if let Some(name) = call["function"]["name"].as_str() {
                        current.0.push_str(name);
                    }
                    if let Some(arguments) = call["function"]["arguments"].as_str() {
                        current.1.push_str(arguments);
                    }
                }
            }
        }
    }
    calls
}

fn replay_tool_frames(body: &str) -> Vec<serde_json::Value> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .flat_map(|data| {
            let event: serde_json::Value = serde_json::from_str(data).unwrap();
            event["choices"][0]["delta"]["tool_calls"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .collect()
}

#[tokio::test]
#[ignore = "Run explicitly with DYN_PARSER_VERSION=2; measures upstream native buffering"]
async fn eight_family_paused_native_http_progress() {
    paused_http_tool_progress(false, None, false).await;
}

#[tokio::test]
#[ignore = "Run explicitly with DYN_PARSER_VERSION=2; measures installed forced-tool modes"]
async fn eight_family_paused_forced_http_progress() {
    paused_http_tool_progress(true, None, false).await;
}

#[tokio::test]
async fn kimi_k3_buffered_http_call_receives_keep_alive() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::kimi_k3_buffered_http_call_receives_keep_alive"
        ),
        &[
            (dynamo_env_names::llm::DYN_PARSER_VERSION, "2"),
            (
                dynamo_env_names::llm::DYN_KIMI_K3_TOOL_CALL_STREAMING,
                "false",
            ),
            (
                dynamo_env_names::llm::DYN_HTTP_SSE_KEEP_ALIVE_INTERVAL_MS,
                "0",
            ),
        ],
    ) {
        return;
    }
    paused_http_tool_progress(false, Some("kimi_k3"), true).await;
}

#[tokio::test]
async fn eight_family_http_sse_replay() {
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser;
    // Run with the experiment enabled in a separate process: its flag is cached.
    if unified_parser::selected_family(Some("qwen3_coder"), Some("qwen3")).is_none() {
        return;
    }
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    for (family, native) in unified_parser::test_fixtures::eight_family_calls("é replay") {
        let (port, cancel, join) = start_unified_replay(
            family,
            native,
            serde_json::json!({"count":2,"content":"é replay"}).to_string(),
            None,
            None,
            None,
            None,
        )
        .await;
        for streaming in [false, true] {
            for choice in [
                serde_json::Value::Null,
                serde_json::json!("auto"),
                serde_json::json!("required"),
                serde_json::json!({"type":"function","function":{"name":"write_file"}}),
                serde_json::json!("none"),
            ] {
                let response = client.post(format!("http://127.0.0.1:{port}/v1/chat/completions")).json(&serde_json::json!({"model":"replay","messages":[{"role":"user","content":"write it"}],"stream":streaming,"tool_choice":choice,"tools":[{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"count":{"type":"integer"},"content":{"type":"string"}}}}}]})).send().await.unwrap();
                let status = response.status();
                let body = response.text().await.unwrap();
                assert!(status.is_success(), "{family} {choice} {status}: {body}");
                let mut arguments = String::new();
                if streaming {
                    assert!(body.contains("[DONE]"), "{family}");
                    for line in body
                        .lines()
                        .filter_map(|line| line.strip_prefix("data: "))
                        .filter(|line| *line != "[DONE]")
                    {
                        let event: serde_json::Value = serde_json::from_str(line).unwrap();
                        if let Some(calls) = event["choices"][0]["delta"]["tool_calls"].as_array() {
                            for call in calls {
                                arguments
                                    .push_str(call["function"]["arguments"].as_str().unwrap_or(""));
                            }
                        }
                    }
                } else {
                    let result: serde_json::Value = serde_json::from_str(&body).unwrap();
                    if let Some(calls) = result["choices"][0]["message"]["tool_calls"].as_array() {
                        assert_eq!(calls.len(), 1, "{family}");
                        arguments.push_str(calls[0]["function"]["arguments"].as_str().unwrap());
                    }
                }
                if choice == "none" {
                    assert!(arguments.is_empty(), "{family}");
                } else {
                    assert_eq!(
                        serde_json::from_str::<serde_json::Value>(&arguments).unwrap_or_else(
                            |error| panic!(
                                "{family} {choice} stream={streaming}: {error}; body={body}"
                            )
                        ),
                        serde_json::json!({"count":2,"content":"é replay"}),
                        "{family} {choice}"
                    );
                }
            }
        }
        cancel.cancel();
        tokio::time::timeout(std::time::Duration::from_secs(5), join)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }
}

#[tokio::test]
async fn glm_native_arguments_stream_before_closing_tags_over_http_sse() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::glm_native_arguments_stream_before_closing_tags_over_http_sse"
        ),
        &[(dynamo_env_names::llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    paused_http_tool_progress(false, Some("glm47"), false).await;
}

#[tokio::test]
async fn glm_unclosed_opener_preserves_engine_stop_over_http() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::glm_unclosed_opener_preserves_engine_stop_over_http"
        ),
        &[(dynamo_env_names::llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    let (port, cancel, join) = start_unified_replay(
        "glm47",
        "The tag is <tool_call>shell".into(),
        "{}".into(),
        None,
        None,
        None,
        None,
    )
    .await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap();
    let body = client
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model":"replay",
            "messages":[{"role":"user","content":"explain the tag"}],
            "stream":true,
            "tools":[{"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{}}}}],
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .text()
        .await
        .unwrap();
    let response = client
        .post(format!("http://127.0.0.1:{port}/v1/responses"))
        .json(&serde_json::json!({
            "model":"replay",
            "input":"explain the tag",
            "store":false,
            "tools":[{"type":"function","name":"shell","parameters":{"type":"object","properties":{}}}],
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    cancel.cancel();
    tokio::time::timeout(std::time::Duration::from_secs(5), join)
        .await
        .unwrap()
        .unwrap()
        .unwrap();

    let mut events = body.lines().filter_map(|line| line.strip_prefix("data: "));
    assert_eq!(events.next_back(), Some("[DONE]"));
    let mut text = String::new();
    let mut finishes = Vec::new();
    for data in events {
        let event: serde_json::Value = serde_json::from_str(data).unwrap();
        for choice in event["choices"].as_array().unwrap() {
            assert!(choice["delta"]["tool_calls"].is_null(), "{choice}");
            text.push_str(choice["delta"]["content"].as_str().unwrap_or_default());
            if let Some(finish) = choice["finish_reason"].as_str() {
                finishes.push(finish.to_owned());
            }
        }
    }
    assert_eq!(text, "The tag is ");
    assert_eq!(finishes, ["stop"], "{body}");
    assert_eq!(response["status"], "completed", "{response}");
    assert!(response["incomplete_details"].is_null(), "{response}");
}

#[tokio::test]
async fn kimi_k3_abandoned_call_is_hidden_and_retry_is_emitted_once_over_http_sse() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::kimi_k3_abandoned_call_is_hidden_and_retry_is_emitted_once_over_http_sse"
        ),
        &[
            (dynamo_env_names::llm::DYN_PARSER_VERSION, "2"),
            (
                dynamo_env_names::llm::DYN_KIMI_K3_TOOL_CALL_STREAMING,
                "false",
            ),
        ],
    ) {
        return;
    }
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser;
    assert!(unified_parser::parsers_v2_selected());

    let first = concat!(
        "<|open|>response<|sep|>Visible text<|close|>response<|sep|>",
        "<|open|>tools<|sep|>",
        "<|open|>call tool=\"bash\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo first",
    );
    let rest = concat!(
        "<|close|>response<|sep|><|open|>tools<|sep|>",
        "<|open|>call tool=\"bash\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo retry </call> literal",
        "<|close|>argument<|sep|><|close|>call<|sep|>",
        "<|close|>tools<|sep|><|close|>message<|sep|>",
    );
    let native = format!("{first}{rest}");
    let release = Arc::new(tokio::sync::Semaphore::new(0));
    let pause_reached = Arc::new(tokio::sync::Semaphore::new(0));
    let (port, cancel, join) = start_unified_replay(
        "kimi_k3",
        native,
        "{}".into(),
        Some(release.clone()),
        Some(first.len()),
        Some(pause_reached.clone()),
        None,
    )
    .await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let response = client
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model":"replay",
            "messages":[{"role":"user","content":"run the command"}],
            "stream":true,
            "tool_choice":"auto",
            "tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}],
        }))
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success());
    let mut source = response.bytes_stream();
    let mut pending = Vec::new();
    let mut body = String::new();
    let mut names = String::new();
    let mut arguments = String::new();
    let mut ids = Vec::new();
    let mut finishes = Vec::new();

    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        pause_reached.acquire().await.unwrap().forget();
    })
    .await
    .expect("backend did not reach the two-chunk boundary");
    let visible_text = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while let Some(bytes) = source.next().await {
            pending.extend_from_slice(&bytes.unwrap());
            while let Some(end) = pending.iter().position(|byte| *byte == b'\n') {
                let line = String::from_utf8(pending.drain(..=end).collect()).unwrap();
                body.push_str(&line);
                read_replay_delta(&line, &mut names, &mut arguments, &mut ids, &mut finishes);
            }
            if body.contains("Visible text") {
                return true;
            }
        }
        false
    })
    .await
    .unwrap_or(false);
    assert!(
        visible_text,
        "assistant text did not stream before the retry"
    );
    assert!(names.is_empty(), "provisional call name escaped: {names}");
    assert!(
        arguments.is_empty(),
        "provisional call arguments escaped: {arguments}"
    );
    assert!(ids.is_empty(), "provisional call ID escaped: {ids:?}");
    release.add_permits(1);

    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while let Some(bytes) = source.next().await {
            pending.extend_from_slice(&bytes.unwrap());
            while let Some(end) = pending.iter().position(|byte| *byte == b'\n') {
                let line = String::from_utf8(pending.drain(..=end).collect()).unwrap();
                body.push_str(&line);
                read_replay_delta(&line, &mut names, &mut arguments, &mut ids, &mut finishes);
            }
        }
    })
    .await
    .unwrap();
    cancel.cancel();
    tokio::time::timeout(std::time::Duration::from_secs(5), join)
        .await
        .unwrap()
        .unwrap()
        .unwrap();

    assert!(body.contains("[DONE]"));
    assert!(body.contains("Visible text"));
    assert!(!body.contains("echo first"), "abandoned arguments leaked");
    assert_eq!(names, "bash");
    assert_eq!(arguments, r#"{"command":"echo retry </call> literal"}"#);
    assert_eq!(ids.len(), 1);
    assert_eq!(
        replay_tool_frames(&body),
        [serde_json::json!({
            "index": 0,
            "id": ids[0],
            "type": "function",
            "function": {
                "name": "bash",
                "arguments": r#"{"command":"echo retry </call> literal"}"#
            }
        })]
    );
    assert_eq!(finishes, ["tool_calls"]);
    println!("Captured Kimi K3 two-chunk Chat Completions SSE:\n{body}");
}

#[tokio::test]
async fn kimi_k3_streamed_abandoned_call_retry_finishes_as_tool_calls_over_http_sse() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::kimi_k3_streamed_abandoned_call_retry_finishes_as_tool_calls_over_http_sse"
        ),
        &[
            (dynamo_env_names::llm::DYN_PARSER_VERSION, "2"),
            (
                dynamo_env_names::llm::DYN_KIMI_K3_TOOL_CALL_STREAMING,
                "true",
            ),
        ],
    ) {
        return;
    }
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser;
    assert!(unified_parser::parsers_v2_selected());

    let first = concat!(
        "<|open|>response<|sep|>Visible text<|close|>response<|sep|>",
        "<|open|>tools<|sep|>",
        "<|open|>call tool=\"bash\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo first",
    );
    let rest = concat!(
        "<|close|>response<|sep|><|open|>tools<|sep|>",
        "<|open|>call tool=\"bash\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo retry",
        "<|close|>argument<|sep|><|close|>call<|sep|>",
        "<|close|>tools<|sep|><|close|>message<|sep|>",
    );
    let body = replay_http_sse(
        "kimi_k3",
        format!("{first}{rest}"),
        "bash",
        Some(vec![first.len(), rest.len()]),
    )
    .await;
    let calls = replay_tool_calls(&body);
    assert_eq!(
        calls.get(&1),
        Some(&("bash".into(), r#"{"command":"echo retry"}"#.into()))
    );
    assert!(body.contains("\"finish_reason\":\"tool_calls\""));
    println!("Captured opted-in Kimi K3 retry Chat Completions SSE:\n{body}");
}

#[tokio::test]
async fn kimi_k3_http_keeps_completed_sibling_and_drops_abandoned_multifield_attempt() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::kimi_k3_http_keeps_completed_sibling_and_drops_abandoned_multifield_attempt"
        ),
        &[
            (dynamo_env_names::llm::DYN_PARSER_VERSION, "2"),
            (
                dynamo_env_names::llm::DYN_KIMI_K3_TOOL_CALL_STREAMING,
                "false",
            ),
        ],
    ) {
        return;
    }
    let native = concat!(
        "<|open|>tools<|sep|>",
        "<|open|>call tool=\"bash\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo sibling",
        "<|close|>argument<|sep|><|close|>call<|sep|>",
        "<|open|>call tool=\"bash\" index=\"2\"<|sep|>",
        "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo abandoned",
        "<|close|>response<|sep|><|open|>tools<|sep|>",
        "<|open|>call tool=\"bash\" index=\"3\"<|sep|>",
        "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo retry",
        "<|close|>argument<|sep|>",
        "<|open|>argument key=\"timeout\" type=\"number\"<|sep|>30",
        "<|close|>argument<|sep|><|close|>call<|sep|>",
        "<|close|>tools<|sep|><|close|>message<|sep|>",
    )
    .to_string();
    let body = replay_http_sse("kimi_k3", native, "bash", None).await;
    let calls = replay_tool_calls(&body);
    assert!(body.contains("[DONE]"));
    assert_eq!(
        calls,
        [
            (0, ("bash".into(), r#"{"command":"echo sibling"}"#.into())),
            (
                1,
                (
                    "bash".into(),
                    r#"{"command":"echo retry","timeout":30}"#.into()
                )
            ),
        ]
        .into()
    );
    assert!(!body.contains("echo abandoned"));
    assert!(body.contains("\"finish_reason\":\"tool_calls\""));
    println!("Captured Kimi K3 sibling/retry Chat Completions SSE:\n{body}");
}

#[tokio::test]
async fn kimi_k3_http_streams_text_then_completes_long_call_only_after_close() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::kimi_k3_http_streams_text_then_completes_long_call_only_after_close"
        ),
        &[
            (dynamo_env_names::llm::DYN_PARSER_VERSION, "2"),
            (
                dynamo_env_names::llm::DYN_KIMI_K3_TOOL_CALL_STREAMING,
                "false",
            ),
        ],
    ) {
        return;
    }
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser;
    assert!(unified_parser::parsers_v2_selected());
    let first = concat!(
        "<|open|>response<|sep|>Visible text<|close|>response<|sep|>",
        "<|open|>tools<|sep|>",
        "<|open|>call tool=\"bash\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"command\" type=\"string\"<|sep|>write a complete report",
    );
    let rest = concat!(
        "<|close|>argument<|sep|><|close|>call<|sep|>",
        "<|close|>tools<|sep|><|close|>message<|sep|>",
    );
    let native = format!("{first}{rest}");
    let release = Arc::new(tokio::sync::Semaphore::new(0));
    let pause_reached = Arc::new(tokio::sync::Semaphore::new(0));
    let (port, cancel, join) = start_unified_replay(
        "kimi_k3",
        native,
        "{}".into(),
        Some(release.clone()),
        Some(first.len()),
        Some(pause_reached.clone()),
        None,
    )
    .await;
    let response = reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model":"replay",
            "messages":[{"role":"user","content":"write a report"}],
            "stream":true,
            "tool_choice":"auto",
            "tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}],
        }))
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success());
    let mut source = response.bytes_stream();
    let mut pending = Vec::new();
    let mut body = String::new();
    let mut names = String::new();
    let mut arguments = String::new();
    let mut ids = Vec::new();
    let mut finishes = Vec::new();
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        pause_reached.acquire().await.unwrap().forget();
    })
    .await
    .expect("backend did not pause before the call closing markers");
    let visible_text = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while let Some(bytes) = source.next().await {
            pending.extend_from_slice(&bytes.unwrap());
            while let Some(end) = pending.iter().position(|byte| *byte == b'\n') {
                let line = String::from_utf8(pending.drain(..=end).collect()).unwrap();
                body.push_str(&line);
                read_replay_delta(&line, &mut names, &mut arguments, &mut ids, &mut finishes);
            }
            if body.contains("Visible text") {
                return true;
            }
        }
        false
    })
    .await
    .unwrap_or(false);
    assert!(
        visible_text,
        "assistant text did not stream before the call closed"
    );
    let pre_close_drain = tokio::time::timeout(std::time::Duration::from_millis(100), async {
        while let Some(bytes) = source.next().await {
            pending.extend_from_slice(&bytes.unwrap());
            while let Some(end) = pending.iter().position(|byte| *byte == b'\n') {
                let line = String::from_utf8(pending.drain(..=end).collect()).unwrap();
                body.push_str(&line);
                read_replay_delta(&line, &mut names, &mut arguments, &mut ids, &mut finishes);
            }
        }
    })
    .await;
    assert!(
        pre_close_drain.is_err(),
        "response stream ended while the replay backend was still paused"
    );
    let mut pre_close_line_started = pending.iter().any(|byte| !byte.is_ascii_whitespace());
    assert!(
        !String::from_utf8_lossy(&pending).contains("\"tool_calls\""),
        "tool-call SSE fragment arrived before call close"
    );
    assert!(names.is_empty());
    assert!(
        arguments.is_empty(),
        "tool arguments arrived before call close"
    );
    assert!(ids.is_empty(), "tool call ID arrived before call close");
    release.add_permits(1);
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while let Some(bytes) = source.next().await {
            pending.extend_from_slice(&bytes.unwrap());
            while let Some(end) = pending.iter().position(|byte| *byte == b'\n') {
                let line = String::from_utf8(pending.drain(..=end).collect()).unwrap();
                if pre_close_line_started {
                    assert!(
                        !line.contains("\"tool_calls\""),
                        "tool-call SSE line started before call close"
                    );
                    pre_close_line_started = false;
                }
                body.push_str(&line);
                read_replay_delta(&line, &mut names, &mut arguments, &mut ids, &mut finishes);
            }
        }
    })
    .await
    .unwrap();
    cancel.cancel();
    tokio::time::timeout(std::time::Duration::from_secs(5), join)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(body.contains("Visible text"));
    assert_eq!(names, "bash");
    assert_eq!(arguments, r#"{"command":"write a complete report"}"#);
    assert_eq!(finishes, ["tool_calls"]);
    println!("Captured Kimi K3 long-call Chat Completions SSE:\n{body}");
}

#[tokio::test]
async fn kimi_k3_http_recovers_missing_call_close_and_drops_truncated_call() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::kimi_k3_http_recovers_missing_call_close_and_drops_truncated_call"
        ),
        &[
            (dynamo_env_names::llm::DYN_PARSER_VERSION, "2"),
            (
                dynamo_env_names::llm::DYN_KIMI_K3_TOOL_CALL_STREAMING,
                "false",
            ),
        ],
    ) {
        return;
    }
    let recovered = concat!(
        "<|open|>tools<|sep|>",
        "<|open|>call tool=\"bash\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo recovered",
        "<|close|>argument<|sep|>",
        "<|open|>argument key=\"timeout\" type=\"number\"<|sep|>10",
        "<|close|>argument<|sep|><|close|>tools<|sep|><|close|>message<|sep|>",
    );
    let body = replay_http_sse("kimi_k3", recovered.to_string(), "bash", None).await;
    assert_eq!(
        replay_tool_calls(&body),
        [(
            0,
            (
                "bash".into(),
                r#"{"command":"echo recovered","timeout":10}"#.into()
            )
        )]
        .into()
    );
    assert!(body.contains("\"finish_reason\":\"tool_calls\""));
    println!("Captured Kimi K3 missing-close Chat Completions SSE:\n{body}");

    let truncated = concat!(
        "<|open|>tools<|sep|>",
        "<|open|>call tool=\"bash\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo partial",
    );
    let body = replay_http_sse("kimi_k3", truncated.to_string(), "bash", None).await;
    assert!(replay_tool_calls(&body).is_empty());
    assert!(!body.contains("echo partial"));
    assert!(!body.contains("\"finish_reason\":\"tool_calls\""));
    assert!(body.contains("\"finish_reason\":\"length\""));
    println!("Captured Kimi K3 truncated Chat Completions SSE:\n{body}");
}

#[tokio::test]
#[ignore = "Evidence only: capture the existing MiniMax M3 truncated-call behavior"]
async fn minimax_m3_truncated_tool_eof_http_sse_evidence_only() {
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser;
    assert!(unified_parser::parsers_v2_selected());
    let native = concat!(
        "<mm:think>ok</mm:think>]<]minimax[>[<tool_call>]<]minimax[>",
        "[<invoke name=\"get_weather\">]<]minimax[>[<city>Par",
    );
    let body = replay_http_sse(
        "minimax_m3",
        native.to_string(),
        "get_weather",
        Some(vec![10, 2, 11, 1, 11, 1, 11, 1, 11, 1, 27, 1, 11, 1, 6, 3]),
    )
    .await;
    println!("Captured MiniMax M3 UNIFIED.5-truncated_tool_eof Chat Completions SSE:\n{body}");
    assert!(replay_tool_calls(&body).is_empty());
    assert!(body.contains("reasoning_content\":\"ok\""));
    assert!(body.contains("\"finish_reason\":\"stop\""));
}

#[tokio::test]
#[ignore = "Requires the dynamo-parsers v1 Kimi K3 fix, which this PR does not ship (pinned at 12.0.2)"]
async fn kimi_k3_v1_jail_truncated_markup_does_not_leak_over_http_sse() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::kimi_k3_v1_jail_truncated_markup_does_not_leak_over_http_sse"
        ),
        &[
            (dynamo_env_names::llm::DYN_PARSER_VERSION, "1"),
            (
                dynamo_env_names::llm::DYN_KIMI_K3_TOOL_CALL_STREAMING,
                "false",
            ),
        ],
    ) {
        return;
    }
    let native = concat!(
        "<|open|>think<|sep|>ok<|close|>think<|sep|>",
        "<|open|>tools<|sep|><|open|>call tool=\"get_weather\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"city\" type=\"string\"<|sep|>Par",
    );
    let body = replay_http_sse("kimi_k3", native.to_string(), "get_weather", None).await;
    let mut reasoning = String::new();
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let event: serde_json::Value = serde_json::from_str(data).unwrap();
        for choice in event["choices"].as_array().unwrap() {
            if let Some(delta) = choice["delta"]["reasoning_content"].as_str() {
                reasoning.push_str(delta);
            }
        }
    }
    assert_eq!(reasoning, "ok");
    assert!(!body.contains("<|open|>"));
    assert!(!body.contains("<|sep|>"));
    assert!(!body.contains("get_weather"));
    assert!(!body.contains("Par"));
    println!("Captured Kimi K3 v1 jail Chat Completions SSE:\n{body}");

    let abandoned_then_retry = concat!(
        "Visible text<|close|>response<|sep|>",
        "<|open|>tools<|sep|>",
        "<|open|>call tool=\"bash\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo abandoned",
        "<|close|>response<|sep|><|open|>tools<|sep|>",
        "<|open|>call tool=\"bash\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo retry",
        "<|close|>argument<|sep|><|close|>call<|sep|>",
        "<|close|>tools<|sep|><|close|>message<|sep|>",
    );
    let body = replay_http_sse("kimi_k3", abandoned_then_retry.to_string(), "bash", None).await;
    let mut visible_text = String::new();
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let event: serde_json::Value = serde_json::from_str(data).unwrap();
        for choice in event["choices"].as_array().unwrap() {
            if let Some(text) = choice["delta"]["content"].as_str() {
                visible_text.push_str(text);
            }
        }
    }
    assert_eq!(visible_text, "Visible text");
    assert!(!body.contains("echo abandoned"));
    assert!(!body.contains("<|open|>"));
    assert_eq!(
        replay_tool_calls(&body)
            .into_values()
            .map(|(name, arguments)| (
                name,
                serde_json::from_str::<serde_json::Value>(&arguments).unwrap()
            ))
            .collect::<Vec<_>>(),
        [(
            "bash".to_string(),
            serde_json::json!({"command": "echo retry"})
        )]
    );
    assert!(body.contains("\"finish_reason\":\"tool_calls\""));
    println!("Captured Kimi K3 v1 abandoned/retry Chat Completions SSE:\n{body}");
}

/// `(content, reasoning_content)` of a chat completion whose backend output is `native`,
/// read from the unary response or summed over the SSE deltas.
async fn replay_http_message(
    family: &str,
    native: String,
    mut body: serde_json::Value,
    stream: bool,
) -> (String, String) {
    let (port, cancel, join) =
        start_unified_replay(family, native, "{}".into(), None, None, None, None).await;
    body["model"] = "replay".into();
    body["messages"] = serde_json::json!([{"role":"user","content":"answer in JSON"}]);
    body["stream"] = stream.into();
    let response = reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success());
    let body = response.text().await.unwrap();
    cancel.cancel();
    tokio::time::timeout(std::time::Duration::from_secs(5), join)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let text = |value: &serde_json::Value| value.as_str().unwrap_or_default().to_string();
    if !stream {
        let response: serde_json::Value = serde_json::from_str(&body).unwrap();
        let message = &response["choices"][0]["message"];
        return (
            text(&message["content"]),
            text(&message["reasoning_content"]),
        );
    }
    let mut message = (String::new(), String::new());
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        let Ok(chunk) = serde_json::from_str::<serde_json::Value>(data) else {
            continue;
        };
        let delta = &chunk["choices"][0]["delta"];
        message.0 += &text(&delta["content"]);
        message.1 += &text(&delta["reasoning_content"]);
    }
    message
}

#[tokio::test]
async fn json_answer_keeps_reasoning_markers_inside_its_strings_over_http() {
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser;
    if unified_parser::selected_family(Some("qwen3_coder"), Some("qwen3")).is_none() {
        return;
    }
    let forms = [
        (
            "guided_json",
            serde_json::json!({"guided_json": {"type": "object"}}),
        ),
        (
            "response_format",
            serde_json::json!({"response_format": {
                "type": "json_schema",
                "json_schema": {"name": "s", "schema": {"type": "object"}}
            }}),
        ),
    ];
    let harmony_thought =
        "<|channel|>analysis<|message|>Plan.<|end|><|start|>assistant<|channel|>final<|message|>";
    // (family, its reasoning closer, a thought it writes before the answer)
    let families = [
        ("minimax_m3", "</mm:think>", "<mm:think>Plan.</mm:think>"),
        ("qwen3", "</think>", "<think>Plan.</think>"),
        ("kimi_k2", "</think>", "<think>Plan.</think>"),
        ("glm47", "</think>", "<think>Plan.</think>"),
        ("deepseek_v4", "</think>", "<think>Plan.</think>"),
        ("deepseek_v41", "</think>", "<think>Plan.</think>"),
        ("hermes", "</think>", "<think>Plan.</think>"),
        ("nemotron_v3", "</think>", "<think>Plan.</think>"),
        ("kimi_k3", "<|close|>think<|sep|>", ""),
        ("gemma4", "<channel|>", "<|channel>thought\nPlan.<channel|>"),
        ("mistral_4", "[/THINK]", "[THINK]Plan.[/THINK]"),
        ("muse_spark", "<|eom|>", ""),
        (
            "muse_glimmer",
            "<|eom|>",
            "<|start|>assistant to=self<|message|>Plan.<|eom|><|start|>assistant<|message|>",
        ),
        ("solar_open2", "<|think:end|>", ""),
        ("gpt_oss", "<|end|>", harmony_thought),
        ("beam", "<|end|>", harmony_thought),
    ];
    let mut mismatched = Vec::new();
    for (family, closer, thought) in families {
        let answer = format!(r#"{{"note":"{closer}"}}"#);
        let cut_off = format!(r#"{{"note":"{closer} more"#);
        let harmony = matches!(family, "gpt_oss" | "beam");
        for (form, form_body) in &forms {
            // GPT-OSS and Beam answer inside a channel unless `guided_json` owns the output.
            let framed = harmony && *form == "response_format";
            let mut outputs = Vec::new();
            // Nemotron 3's prompt opens a thought. Only a `response_format` answer may
            // start at the first byte.
            if !framed && (family != "nemotron_v3" || *form == "response_format") {
                outputs.push((answer.clone(), answer.clone(), ""));
                if !harmony {
                    outputs.push((cut_off.clone(), cut_off.clone(), ""));
                }
            }
            if !thought.is_empty() && harmony == framed {
                let end = if family == "gpt_oss" {
                    "<|return|>"
                } else {
                    ""
                };
                outputs.push((format!("{thought}{answer}{end}"), answer.clone(), "Plan."));
            }
            for (native, content, reasoning) in outputs {
                for stream in [false, true] {
                    let mut body = form_body.clone();
                    if family == "minimax_m3" {
                        body["chat_template_kwargs"] =
                            serde_json::json!({"thinking_mode": "adaptive"});
                    }
                    let message = replay_http_message(family, native.clone(), body, stream).await;
                    if message != (content.clone(), reasoning.to_string()) {
                        mismatched.push((
                            format!("{family} {form} stream={stream}: {native}"),
                            message,
                        ));
                    }
                }
            }
        }
    }
    assert_eq!(
        mismatched,
        Vec::<(String, (String, String))>::new(),
        "rows whose (content, reasoning_content) was wrong"
    );
}
