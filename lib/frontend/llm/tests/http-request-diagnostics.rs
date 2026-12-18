// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;
use std::time::Duration;

use dynamo_model_card::local_model::runtime_config::SUPPORTED_INPUT_MODALITIES;
use dynamo_model_card::model_card::ModelDeploymentCard;

#[allow(dead_code)]
#[path = "common/http_harness.rs"]
mod http_harness;
#[path = "common/ports.rs"]
mod ports;
#[allow(dead_code)]
#[path = "common/scripted_chat_engine.rs"]
mod scripted_chat_engine;

#[tokio::test]
async fn trace_request_diagnostics_exclude_media_but_preserve_engine_input() {
    const SIGNED_URL: &str = "https://user:synthetic-password@images.example/image.png?sig=synthetic-signature#synthetic-fragment";
    const INLINE_DATA: &str = "c3ludGhldGljLWlubGluZS1pbWFnZQ==";
    const PROMPT: &str = "synthetic-private-prompt";
    let inline_url = format!("data:image/png;base64,{INLINE_DATA}");
    let mut output = tempfile::tempfile().unwrap();
    // This integration-test binary has one test so the subscriber also covers spawned tasks.
    tracing::subscriber::set_global_default(
        tracing_subscriber::fmt()
            .json()
            .without_time()
            .with_max_level(tracing::Level::TRACE)
            .with_writer(output.try_clone().unwrap())
            .finish(),
    )
    .unwrap();

    tokio::time::timeout(Duration::from_secs(15), async {
        let script = http_harness::load_agent_fixture("text.sse").await.unwrap();
        let engine = Arc::new(scripted_chat_engine::ScriptedChatEngine::new(
            [script.clone(), script.clone(), script].into_iter().map(Ok),
        ));
        let mut card = ModelDeploymentCard::with_name_only(http_harness::MODEL);
        card.runtime_config
            .set_engine_specific(SUPPORTED_INPUT_MODALITIES, vec!["text", "image"])
            .unwrap();
        let service = http_harness::HarnessService::start_with_engine_and_card(engine, card).await;

        for (path, mut body, expected_urls) in [
            (
                "/v1/chat/completions",
                serde_json::json!({"messages": [{"role": "user", "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": SIGNED_URL}},
                    {"type": "image_url", "image_url": {"url": inline_url}}
                ]}]}),
                vec![SIGNED_URL, inline_url.as_str()],
            ),
            (
                "/v1/responses",
                serde_json::json!({"input": [{"role": "user", "content": [
                    {"type": "input_text", "text": PROMPT},
                    {"type": "input_image", "image_url": SIGNED_URL},
                    {"type": "input_image", "image_url": inline_url}
                ]}]}),
                vec![SIGNED_URL, inline_url.as_str()],
            ),
            (
                "/v1/messages",
                serde_json::json!({"max_tokens": 16, "messages": [{"role": "user", "content": [
                    {"type": "text", "text": PROMPT},
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/png", "data": INLINE_DATA
                    }}
                ]}]}),
                vec![inline_url.as_str()],
            ),
        ] {
            body["model"] = serde_json::json!(http_harness::MODEL);
            let response = service
                .client
                .post(format!("{}{path}", service.base_url))
                .json(&body)
                .send()
                .await
                .unwrap();
            let status = response.status();
            let response_body = response.text().await.unwrap();
            assert_eq!(status, reqwest::StatusCode::OK, "{path}: {response_body}");
            let requests = service.engine.take_requests().await;
            assert_eq!(requests.len(), 1, "{path}");
            let messages = serde_json::to_value(&requests[0].inner.messages).unwrap();
            assert_eq!(messages[0]["content"][0]["text"], PROMPT, "{path}");
            let urls: Vec<_> = messages[0]["content"]
                .as_array()
                .unwrap()
                .iter()
                .skip(1)
                .map(|part| part["image_url"]["url"].as_str().unwrap())
                .collect();
            assert_eq!(urls, expected_urls, "{path}");
        }

        let response = service
            .client
            .post(format!("{}/v1/messages", service.base_url))
            .json(&serde_json::json!({
                "model": http_harness::MODEL, "max_tokens": 16,
                "messages": [{"role": "user", "content": [{
                    "type": "image", "source": {"type": "url", "url": SIGNED_URL}
                }]}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
        let body: serde_json::Value = response.json().await.unwrap();
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("only base64 is supported")
        );
        assert!(service.engine.take_requests().await.is_empty());
        service.shutdown().await;
    })
    .await
    .unwrap();

    output.seek(SeekFrom::Start(0)).unwrap();
    let mut logs = String::new();
    output.read_to_string(&mut logs).unwrap();
    assert!(!logs.contains("synthetic-"), "{logs}");
    assert!(!logs.contains(INLINE_DATA), "{logs}");
    let events: Vec<serde_json::Value> = logs
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    for message in [
        "Received chat completions request",
        "Received responses request",
        "Received Anthropic messages request",
    ] {
        let event = events
            .iter()
            .find(|event| event["fields"]["message"] == message)
            .unwrap_or_else(|| panic!("Missing TRACE event: {message}"));
        assert_eq!(event["level"], "TRACE");
        assert_eq!(event["fields"]["model"], http_harness::MODEL);
        assert_eq!(event["fields"]["streaming"], false);
    }
}
