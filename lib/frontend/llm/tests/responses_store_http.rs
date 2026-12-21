// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Full-HTTP coverage for server-side Responses storage: `store` and
//! `previous_response_id`.

use std::sync::Arc;
use std::time::Duration;

use dynamo_llm::http::service::responses_store::{
    MemoryResponseStore, ResponseStore, ResponseStoreError, StoredResponse,
};
use dynamo_metrics::request::{Endpoint, ErrorType, RequestType, Status};
use dynamo_protocols::types::responses::ItemResourceItem;
use dynamo_protocols::types::{
    ChatCompletionRequestAssistantMessageContent, ChatCompletionRequestMessage,
    ChatCompletionRequestToolMessageContent, ChatCompletionRequestUserMessageContent,
};
use dynamo_runtime::config::environment_names::llm::{
    DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, DYN_HTTP_RESPONSES_STORE,
};
use serde_json::{Value, json};

#[allow(dead_code)]
#[path = "common/http_harness.rs"]
mod http_harness;
#[path = "common/ports.rs"]
mod ports;
#[allow(dead_code)]
#[path = "common/scripted_chat_engine.rs"]
mod scripted_chat_engine;

use http_harness::{HarnessService, MODEL, load_agent_fixture, parse_responses_sse};

/// Storage is unset here, so that only the store a test passes in is used,
/// whatever the environment of the test run selects.
const ENV: [(&str, Option<&str>); 2] = [
    (DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS, Some("0")),
    (DYN_HTTP_RESPONSES_STORE, None),
];

fn memory_store() -> Arc<dyn ResponseStore> {
    Arc::new(MemoryResponseStore::new(Duration::from_secs(60), 16 * 1024 * 1024).unwrap())
}

/// A store that holds every `put` until the test opens the gate.
struct GatedStore {
    inner: Arc<dyn ResponseStore>,
    put_started: tokio::sync::Notify,
    gate: tokio::sync::Semaphore,
}

#[async_trait::async_trait]
impl ResponseStore for GatedStore {
    async fn put(&self, key: &str, record: StoredResponse) -> Result<(), ResponseStoreError> {
        self.put_started.notify_one();
        let _open = self.gate.acquire().await.expect("gate closed");
        self.inner.put(key, record).await
    }

    async fn get(&self, key: &str) -> Result<Option<StoredResponse>, ResponseStoreError> {
        self.inner.get(key).await
    }

    async fn delete(&self, key: &str) -> Result<bool, ResponseStoreError> {
        self.inner.delete(key).await
    }
}

async fn text_scripts(count: usize) -> Vec<scripted_chat_engine::Script> {
    let mut scripts = Vec::with_capacity(count);
    for _ in 0..count {
        scripts.push(load_agent_fixture("text.sse").await.unwrap());
    }
    scripts
}

async fn post(svc: &HarnessService, path: &str, body: &Value) -> reqwest::Response {
    svc.client
        .post(format!("{}{path}", svc.base_url))
        .json(body)
        .send()
        .await
        .unwrap_or_else(|error| panic!("POST {path} failed: {error}"))
}

async fn post_responses(svc: &HarnessService, body: &Value) -> reqwest::Response {
    post(svc, "/v1/responses", body).await
}

/// POST a unary request that must succeed and return its response object.
async fn respond(svc: &HarnessService, body: Value) -> Value {
    let response = post_responses(svc, &body).await;
    assert_eq!(response.status(), reqwest::StatusCode::OK, "{body}");
    response.json().await.unwrap()
}

fn id_of(response: &Value) -> String {
    response["id"].as_str().expect("response id").to_string()
}

fn assistant_text(message: &ChatCompletionRequestMessage) -> &str {
    match message {
        ChatCompletionRequestMessage::Assistant(assistant) => match &assistant.content {
            Some(ChatCompletionRequestAssistantMessageContent::Text(text)) => text,
            other => panic!("unexpected assistant content: {other:#?}"),
        },
        other => panic!("expected an assistant message, got {other:#?}"),
    }
}

fn user_text(message: &ChatCompletionRequestMessage) -> &str {
    match message {
        ChatCompletionRequestMessage::User(user) => match &user.content {
            ChatCompletionRequestUserMessageContent::Text(text) => text,
            other => panic!("unexpected user content: {other:#?}"),
        },
        other => panic!("expected a user message, got {other:#?}"),
    }
}

/// Names of the tools a chat request declares, in order.
fn declared_tools(request: &impl serde::Serialize) -> Vec<String> {
    let request = serde_json::to_value(request).unwrap();
    request["tools"]
        .as_array()
        .map(|tools| {
            tools
                .iter()
                .map(|tool| tool["function"]["name"].as_str().unwrap().to_string())
                .collect()
        })
        .unwrap_or_default()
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

#[tokio::test]
async fn without_storage_the_api_stays_stateless() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start(text_scripts(1).await).await;
        let first = respond(
            &svc,
            json!({"model": MODEL, "input": "ping", "store": true}),
        )
        .await;
        assert_eq!(first["store"], false, "nothing was stored: {first}");

        let continued = post_responses(
            &svc,
            &json!({"model": MODEL, "input": "again", "previous_response_id": id_of(&first)}),
        )
        .await;
        assert_eq!(continued.status(), reqwest::StatusCode::NOT_IMPLEMENTED);
        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
async fn stored_responses_continue_across_turns() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start_with_store(text_scripts(3).await, memory_store()).await;

        // A response is stored unless the request says otherwise.
        let first = respond(&svc, json!({"model": MODEL, "input": "ping"})).await;
        assert_eq!(first["store"], true, "{first}");
        assert_eq!(first["previous_response_id"], Value::Null);

        let second = respond(
            &svc,
            json!({"model": MODEL, "input": "again", "previous_response_id": id_of(&first)}),
        )
        .await;
        assert_eq!(second["store"], true);
        assert_eq!(second["previous_response_id"], first["id"]);
        assert_ne!(second["id"], first["id"]);

        // `store: false` still continues the conversation; it only keeps the
        // new response out of the store.
        let third = respond(
            &svc,
            json!({
                "model": MODEL,
                "input": [{"role": "user", "content": "third"}],
                "store": false,
                "previous_response_id": id_of(&second),
            }),
        )
        .await;
        assert_eq!(third["store"], false);

        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 3);
        let turns: Vec<Vec<&str>> = requests
            .iter()
            .map(|request| {
                request
                    .inner
                    .messages
                    .iter()
                    .map(|message| match message {
                        ChatCompletionRequestMessage::User(_) => user_text(message),
                        _ => assistant_text(message),
                    })
                    .collect()
            })
            .collect();
        assert_eq!(turns[0], ["ping"]);
        assert_eq!(turns[1], ["ping", "Pong.", "again"]);
        assert_eq!(turns[2], ["ping", "Pong.", "again", "Pong.", "third"]);

        // Neither the unstored response nor an unknown id can be continued.
        for previous in [id_of(&third), "resp_unknown".to_string()] {
            let missing = post_responses(
                &svc,
                &json!({"model": MODEL, "input": "x", "previous_response_id": previous}),
            )
            .await;
            assert_eq!(missing.status(), reqwest::StatusCode::NOT_FOUND);
            let error: Value = missing.json().await.unwrap();
            assert!(
                error["message"].as_str().unwrap().contains(&previous),
                "{error}"
            );
        }
        assert_eq!(
            svc.metrics.get_request_counter(
                MODEL,
                &Endpoint::Responses,
                &RequestType::Unary,
                &Status::Error,
                &ErrorType::NotFound,
            ),
            2,
            "a continuation of a missing response is a counted request"
        );
        assert_eq!(svc.engine.remaining_scripts().await, 0);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
async fn a_conversation_forks_from_any_stored_response() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start_with_store(text_scripts(3).await, memory_store()).await;
        let first = respond(&svc, json!({"model": MODEL, "input": "ping"})).await;
        for branch in ["left", "right"] {
            respond(
                &svc,
                json!({"model": MODEL, "input": branch, "previous_response_id": id_of(&first)}),
            )
            .await;
        }

        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 3);
        for (request, branch) in requests[1..].iter().zip(["left", "right"]) {
            let messages = &request.inner.messages;
            assert_eq!(messages.len(), 3, "{messages:#?}");
            assert_eq!(user_text(&messages[0]), "ping");
            assert_eq!(assistant_text(&messages[1]), "Pong.");
            assert_eq!(user_text(&messages[2]), branch);
        }
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
async fn a_streamed_response_is_stored_before_its_terminal_event() {
    temp_env::async_with_vars(ENV, async {
        let store = Arc::new(GatedStore {
            inner: memory_store(),
            put_started: tokio::sync::Notify::new(),
            gate: tokio::sync::Semaphore::new(0),
        });
        let svc = HarnessService::start_with_store(text_scripts(2).await, store.clone()).await;

        let mut response = post_responses(
            &svc,
            &json!({"model": MODEL, "input": "ping", "stream": true}),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);

        // While the store write is held, the stream delivers what it has and
        // then goes quiet without its terminal event.
        store.put_started.notified().await;
        let mut body = Vec::new();
        while let Ok(chunk) =
            tokio::time::timeout(Duration::from_millis(500), response.chunk()).await
        {
            let chunk = chunk
                .unwrap()
                .expect("the stream ended before the response was stored");
            body.extend_from_slice(&chunk);
        }
        let before_the_write = String::from_utf8_lossy(&body).into_owned();
        assert!(
            before_the_write.contains("response.output_text.delta"),
            "{before_the_write}"
        );
        assert!(
            !before_the_write.contains("response.completed"),
            "{before_the_write}"
        );

        store.gate.add_permits(1);
        while let Some(chunk) = response.chunk().await.unwrap() {
            body.extend_from_slice(&chunk);
        }
        let events = parse_responses_sse(std::str::from_utf8(&body).unwrap())
            .await
            .unwrap();
        let created = events
            .iter()
            .find(|event| event.event == "response.created")
            .expect("response.created");
        let completed = events
            .iter()
            .find(|event| event.event == "response.completed")
            .expect("response.completed");
        assert_eq!(completed.data["response"]["store"], true);
        // The id is fixed when the stream opens, so the first event names the
        // response the last one stores.
        assert_eq!(
            created.data["response"]["id"],
            completed.data["response"]["id"]
        );

        let second = respond(
            &svc,
            json!({
                "model": MODEL,
                "input": "again",
                "previous_response_id": completed.data["response"]["id"],
            }),
        )
        .await;
        assert_eq!(
            second["previous_response_id"],
            completed.data["response"]["id"]
        );

        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 2);
        let messages = &requests[1].inner.messages;
        assert_eq!(messages.len(), 3, "{messages:#?}");
        assert_eq!(user_text(&messages[0]), "ping");
        assert_eq!(assistant_text(&messages[1]), "Pong.");
        assert_eq!(user_text(&messages[2]), "again");
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
async fn tool_calls_and_their_results_continue_across_turns() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start_with_store(
            [
                load_agent_fixture("fragmented-tool.sse").await.unwrap(),
                load_agent_fixture("text.sse").await.unwrap(),
            ],
            memory_store(),
        )
        .await;

        let first = respond(
            &svc,
            json!({
                "model": MODEL,
                "input": "List /tmp",
                "max_output_tokens": 128,
                "tools": [tool("list_directory")],
            }),
        )
        .await;
        let call_id = first["output"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "function_call")
            .expect("first response did not contain a function call")["call_id"]
            .as_str()
            .unwrap()
            .to_string();

        // The client sends only the tool result. The user turn and the call
        // come from the stored response. Tools are not inherited.
        let second = respond(
            &svc,
            json!({
                "model": MODEL,
                "previous_response_id": id_of(&first),
                "tools": [tool("list_directory")],
                "input": [{
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": "[\"a.txt\"]",
                }],
            }),
        )
        .await;
        assert_eq!(second["output"][0]["content"][0]["text"], "Pong.");

        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 2);
        match &requests[1].inner.messages[..] {
            [
                ChatCompletionRequestMessage::User(_),
                ChatCompletionRequestMessage::Assistant(assistant),
                ChatCompletionRequestMessage::Tool(tool_result),
            ] => {
                assert_eq!(user_text(&requests[1].inner.messages[0]), "List /tmp");
                assert!(assistant.content.is_none());
                let calls = assistant.tool_calls.as_deref().expect("tool calls missing");
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].id, "call_list_directory");
                assert_eq!(calls[0].function.name, "list_directory");
                assert_eq!(calls[0].function.arguments, r#"{"path":"/tmp"}"#);
                assert_eq!(tool_result.tool_call_id, "call_list_directory");
                assert!(matches!(
                    &tool_result.content,
                    ChatCompletionRequestToolMessageContent::Text(text) if text == r#"["a.txt"]"#
                ));
            }
            other => panic!("unexpected continued messages: {other:#?}"),
        }
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
async fn tools_declared_in_an_input_item_stay_declared() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start_with_store(
            [
                load_agent_fixture("fragmented-tool.sse").await.unwrap(),
                load_agent_fixture("text.sse").await.unwrap(),
            ],
            memory_store(),
        )
        .await;

        let first = respond(
            &svc,
            json!({
                "model": MODEL,
                "max_output_tokens": 128,
                "tools": [tool("read_file")],
                "input": [
                    {"type": "additional_tools", "tools": [tool("list_directory")]},
                    {"role": "user", "content": "List /tmp"},
                ],
            }),
        )
        .await;
        let call_id = first["output"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "function_call")
            .expect("first response did not contain a function call")["call_id"]
            .as_str()
            .unwrap()
            .to_string();

        // The continuation sends no tools. `read_file` was a field of the
        // first request and is gone. `list_directory` was declared by an item
        // of the conversation, so it is replayed with the conversation, as it
        // is when a stateless client resends its history.
        respond(
            &svc,
            json!({
                "model": MODEL,
                "previous_response_id": id_of(&first),
                "input": [{
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": "[\"a.txt\"]",
                }],
            }),
        )
        .await;

        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 2);
        assert_eq!(
            declared_tools(&requests[0].inner),
            ["read_file", "list_directory"]
        );
        assert_eq!(declared_tools(&requests[1].inner), ["list_directory"]);
        assert_eq!(requests[1].inner.messages.len(), 3);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
async fn input_tokens_counts_the_stored_conversation() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start_with_store(text_scripts(1).await, memory_store()).await;
        let first = respond(
            &svc,
            json!({"model": MODEL, "input": "a first turn with enough text to be counted"}),
        )
        .await;

        let count = |body: Value| {
            let svc = &svc;
            async move {
                let response = post(svc, "/v1/responses/input_tokens", &body).await;
                assert_eq!(response.status(), reqwest::StatusCode::OK, "{body}");
                let counted: Value = response.json().await.unwrap();
                counted["input_tokens"].as_u64().unwrap()
            }
        };
        let alone = count(json!({"model": MODEL, "input": "again"})).await;
        let continued = count(json!({
            "model": MODEL,
            "input": "again",
            "previous_response_id": id_of(&first),
        }))
        .await;
        assert!(
            continued > alone,
            "a continuation counts its history: {continued} vs {alone}"
        );

        let missing = post(
            &svc,
            "/v1/responses/input_tokens",
            &json!({"model": MODEL, "input": "again", "previous_response_id": "resp_unknown"}),
        )
        .await;
        assert_eq!(missing.status(), reqwest::StatusCode::NOT_FOUND);
        // Counting never reaches a backend.
        assert_eq!(svc.engine.take_requests().await.len(), 1);
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
async fn a_response_the_store_refuses_is_returned_with_store_false() {
    temp_env::async_with_vars(ENV, async {
        // Too small for any response.
        let store: Arc<dyn ResponseStore> =
            Arc::new(MemoryResponseStore::new(Duration::from_secs(60), 16).unwrap());
        let svc = HarnessService::start_with_store(text_scripts(2).await, store).await;

        let unary = respond(&svc, json!({"model": MODEL, "input": "ping"})).await;
        assert_eq!(unary["store"], false, "{unary}");
        assert_eq!(unary["output"][0]["content"][0]["text"], "Pong.");

        let response = post_responses(
            &svc,
            &json!({"model": MODEL, "input": "ping", "stream": true}),
        )
        .await;
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let events = parse_responses_sse(&response.text().await.unwrap())
            .await
            .unwrap();
        let completed = events
            .iter()
            .find(|event| event.event == "response.completed")
            .expect("response.completed");
        assert_eq!(completed.data["response"]["store"], false);

        let continued = post_responses(
            &svc,
            &json!({"model": MODEL, "input": "again", "previous_response_id": id_of(&unary)}),
        )
        .await;
        assert_eq!(continued.status(), reqwest::StatusCode::NOT_FOUND);
        svc.shutdown().await;
    })
    .await;
}

async fn get(svc: &HarnessService, path: &str) -> reqwest::Response {
    svc.client
        .get(format!("{}{path}", svc.base_url))
        .send()
        .await
        .unwrap_or_else(|error| panic!("GET {path} failed: {error}"))
}

async fn delete(svc: &HarnessService, path: &str) -> reqwest::Response {
    svc.client
        .delete(format!("{}{path}", svc.base_url))
        .send()
        .await
        .unwrap_or_else(|error| panic!("DELETE {path} failed: {error}"))
}

/// GET a path that must succeed and return its JSON body.
async fn fetch(svc: &HarnessService, path: &str) -> Value {
    let response = get(svc, path).await;
    assert_eq!(response.status(), reqwest::StatusCode::OK, "{path}");
    response.json().await.unwrap()
}

/// A listed item has to parse as the item type the API returns, which is
/// stricter than what a request accepts: an id and a status are required, and
/// an assistant message holds annotated output text.
fn assert_complete_response_item(item: &Value) {
    if let Err(error) = serde_json::from_value::<ItemResourceItem>(item.clone()) {
        panic!("not a complete response item: {error}: {item}");
    }
}

#[tokio::test]
async fn stored_response_routes_are_absent_without_storage() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start([]).await;
        for response in [
            get(&svc, "/v1/responses/resp_x").await,
            delete(&svc, "/v1/responses/resp_x").await,
            get(&svc, "/v1/responses/resp_x/input_items").await,
        ] {
            assert_eq!(response.status(), reqwest::StatusCode::NOT_FOUND);
            let error: Value = response.json().await.unwrap();
            assert!(
                error["message"]
                    .as_str()
                    .unwrap()
                    .starts_with("Route not found"),
                "{error}"
            );
        }
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
async fn a_stored_response_is_retrieved_and_deleted() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start_with_store(text_scripts(3).await, memory_store()).await;
        let first = respond(&svc, json!({"model": MODEL, "input": "ping"})).await;
        let second = respond(
            &svc,
            json!({"model": MODEL, "input": "again", "previous_response_id": id_of(&first)}),
        )
        .await;
        let (first_path, second_path) = (
            format!("/v1/responses/{}", id_of(&first)),
            format!("/v1/responses/{}", id_of(&second)),
        );

        // A stored response reads back exactly as it was returned.
        assert_eq!(fetch(&svc, &first_path).await, first);
        assert_eq!(fetch(&svc, &second_path).await, second);

        let deleted = delete(&svc, &first_path).await;
        assert_eq!(deleted.status(), reqwest::StatusCode::OK);
        let deleted: Value = deleted.json().await.unwrap();
        assert_eq!(
            deleted,
            json!({"id": first["id"], "object": "response", "deleted": true})
        );

        // The deleted response is gone from every route.
        for response in [
            get(&svc, &first_path).await,
            delete(&svc, &first_path).await,
            get(&svc, &format!("{first_path}/input_items")).await,
            post_responses(
                &svc,
                &json!({"model": MODEL, "input": "x", "previous_response_id": first["id"]}),
            )
            .await,
        ] {
            assert_eq!(response.status(), reqwest::StatusCode::NOT_FOUND);
            let error: Value = response.json().await.unwrap();
            assert!(
                error["message"]
                    .as_str()
                    .unwrap()
                    .contains(first["id"].as_str().unwrap()),
                "{error}"
            );
        }

        // The response that continued it holds the conversation itself.
        assert_eq!(fetch(&svc, &second_path).await, second);
        respond(
            &svc,
            json!({"model": MODEL, "input": "third", "previous_response_id": id_of(&second)}),
        )
        .await;
        let requests = svc.engine.take_requests().await;
        assert_eq!(requests.len(), 3);
        let messages = &requests[2].inner.messages;
        assert_eq!(messages.len(), 5, "{messages:#?}");
        assert_eq!(user_text(&messages[0]), "ping");
        assert_eq!(user_text(&messages[4]), "third");
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
async fn input_items_list_the_conversation_a_response_was_generated_from() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start_with_store(text_scripts(2).await, memory_store()).await;
        let first = respond(&svc, json!({"model": MODEL, "input": "ping"})).await;
        let second = respond(
            &svc,
            json!({"model": MODEL, "input": "again", "previous_response_id": id_of(&first)}),
        )
        .await;
        let items_path = format!("/v1/responses/{}/input_items", id_of(&second));

        // Newest first by default: this turn's input, then the conversation it continued.
        let listed = fetch(&svc, &items_path).await;
        assert_eq!(listed["object"], "list");
        assert_eq!(listed["has_more"], false);
        let data = listed["data"].as_array().unwrap();
        assert_eq!(data.len(), 3, "{listed}");
        // A message the client sent as a bare string is listed as a typed
        // message with content parts, a status and an id.
        let user_message = |text: &str, id: &Value| {
            json!({
                "id": id,
                "type": "message",
                "role": "user",
                "status": "completed",
                "content": [{"type": "input_text", "text": text}],
            })
        };
        assert_eq!(data[0], user_message("again", &data[0]["id"]));
        assert_eq!(data[1], first["output"][0]);
        assert_eq!(data[2], user_message("ping", &data[2]["id"]));
        for item in data {
            assert!(
                item["id"].as_str().is_some_and(|id| !id.is_empty()),
                "{item}"
            );
            assert_complete_response_item(item);
        }
        assert_ne!(data[0]["id"], data[2]["id"]);
        assert_eq!(listed["first_id"], data[0]["id"]);
        assert_eq!(listed["last_id"], data[2]["id"]);

        // An item keeps its id on a second read and under the response that started the conversation.
        assert_eq!(fetch(&svc, &items_path).await, listed);
        let under_first = fetch(
            &svc,
            &format!("/v1/responses/{}/input_items", id_of(&first)),
        )
        .await;
        assert_eq!(under_first["data"], json!([data[2]]));

        let page = fetch(&svc, &format!("{items_path}?order=asc&limit=2")).await;
        assert_eq!(page["data"], json!([data[2], data[1]]));
        assert_eq!(page["has_more"], true);
        assert_eq!(page["last_id"], data[1]["id"]);
        let rest = fetch(
            &svc,
            &format!(
                "{items_path}?order=asc&limit=2&after={}",
                page["last_id"].as_str().unwrap()
            ),
        )
        .await;
        assert_eq!(rest["data"], json!([data[0]]));
        assert_eq!(rest["has_more"], false);

        for bad in ["?order=sideways", "?after=msg_unknown"] {
            let response = get(&svc, &format!("{items_path}{bad}")).await;
            assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST, "{bad}");
        }
        svc.shutdown().await;
    })
    .await;
}

#[tokio::test]
async fn history_a_client_sent_is_listed_as_complete_response_items() {
    temp_env::async_with_vars(ENV, async {
        let svc = HarnessService::start_with_store(text_scripts(1).await, memory_store()).await;
        let response = respond(
            &svc,
            json!({
                "model": MODEL,
                "tools": [tool("list_directory")],
                "input": [
                    {"role": "user", "content": "List /tmp"},
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "list_directory",
                        "arguments": "{\"path\":\"/tmp\"}",
                    },
                    {"type": "function_call_output", "call_id": "call_1", "output": "[]"},
                    {"role": "assistant", "content": "It is empty."},
                    {
                        "role": "assistant",
                        "content": [{"type": "input_text", "text": "Anything else?"}],
                    },
                    {"role": "user", "content": "ping"},
                ],
            }),
        )
        .await;

        let listed = fetch(
            &svc,
            &format!("/v1/responses/{}/input_items?order=asc", id_of(&response)),
        )
        .await;
        let data = listed["data"].as_array().unwrap();
        assert_eq!(data.len(), 6, "{listed}");
        for item in data {
            assert_complete_response_item(item);
        }
        for (assistant, text) in [(&data[3], "It is empty."), (&data[4], "Anything else?")] {
            assert_eq!(assistant["status"], "completed");
            assert_eq!(
                assistant["content"],
                json!([{"type": "output_text", "text": text, "annotations": []}])
            );
        }
        svc.shutdown().await;
    })
    .await;
}
