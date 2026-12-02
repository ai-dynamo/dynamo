// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashMap, path::Path, time::Duration};

use axum::{
    Json, Router,
    extract::{Query, State, WebSocketUpgrade, ws::Message},
    routing::get,
};
use base64::{Engine, prelude::BASE64_STANDARD};
use dynamo_frontend_protocols::types::generic::realtime::RealtimeServerEvent;
use dynamo_runtime::{
    DistributedRuntime, Runtime,
    component::Endpoint,
    distributed::{DiscoveryBackend, DistributedConfig},
    pipeline::network::{
        ResponsePlaneMode,
        egress::push_router::{PushRouter, RouterMode},
    },
    protocols::annotated::Annotated,
    storage::kv,
};
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};
use tokio_util::task::AbortOnDropHandle;

pub const MODEL: &str = "Qwen/Qwen3-ASR-0.6B";
pub const ALIAS: &str = "asr-local-alias";
pub const DEADLINE: Duration = Duration::from_secs(30);

type Committed = (String, oneshot::Sender<Finish>);

pub struct Upstream {
    pub url: String,
    pub commits: mpsc::Receiver<Committed>,
    _task: AbortOnDropHandle<()>,
}

#[derive(Clone, Copy, Debug)]
pub enum Finish {
    Complete,
    Disconnect,
}

pub async fn start_upstream(models: Value) -> Upstream {
    let (tx, commits) = mpsc::channel(1);
    let app = Router::new()
        .route(
            "/v1/models",
            get(move || async move { Json(json!({"data": models})) }),
        )
        .route("/v1/realtime", get(upstream))
        .with_state(tx);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let task = AbortOnDropHandle::new(tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    }));
    Upstream {
        url,
        commits,
        _task: task,
    }
}

async fn upstream(
    State(commits): State<mpsc::Sender<Committed>>,
    Query(query): Query<HashMap<String, String>>,
    ws: WebSocketUpgrade,
) -> axum::response::Response {
    let model = query["model"].clone();
    ws.on_upgrade(move |mut socket| async move {
        socket
            .send(Message::Text(
                json!({"type": "session.created", "id": "upstream"})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
        // vLLM starts generation on a non-final commit after model selection.
        // It cannot produce a delta from an append alone.
        for (index, expected) in [
            json!({"type": "session.update", "model": model}),
            json!({"type": "input_audio_buffer.commit", "final": false}),
        ]
        .into_iter()
        .enumerate()
        {
            let Some(Ok(Message::Text(text))) = socket.recv().await else {
                if index == 0 {
                    return;
                } // The startup probe only checks the greeting.
                panic!("expected upstream request {expected}");
            };
            assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), expected);
        }
        let mut pcm_bytes = 0;
        while let Some(Ok(Message::Text(text))) = socket.recv().await {
            let request: Value = serde_json::from_str(&text).unwrap();
            let event = match request["type"].as_str() {
                Some("input_audio_buffer.append") => {
                    let bytes = BASE64_STANDARD
                        .decode(request["audio"].as_str().unwrap())
                        .unwrap();
                    assert!(!bytes.is_empty());
                    pcm_bytes += bytes.len();
                    json!({"type": "transcription.delta", "delta": "hello"})
                }
                Some("input_audio_buffer.commit") if request["final"] == true => {
                    assert_eq!(pcm_bytes, 6_400, "200 ms of 16 kHz PCM16");
                    let (finish, outcome) = oneshot::channel();
                    commits.send((model.clone(), finish)).await.unwrap();
                    if !matches!(outcome.await, Ok(Finish::Complete)) {
                        return;
                    }
                    json!({"type": "transcription.done", "text": "hello"})
                }
                other => panic!("unexpected upstream request: {other:?}"),
            };
            socket
                .send(Message::Text(event.to_string().into()))
                .await
                .unwrap();
        }
    })
}

pub async fn runtime(discovery: &Path) -> (Runtime, DistributedRuntime) {
    let runtime = Runtime::from_current().unwrap();
    let mut config = DistributedConfig::process_local();
    config.discovery_backend = DiscoveryBackend::KvStore(kv::Selector::File(discovery.into()));
    config.response_plane = Some(ResponsePlaneMode::Tcp);
    let drt = DistributedRuntime::new(runtime.clone(), config)
        .await
        .unwrap();
    (runtime, drt)
}

pub fn endpoint(drt: &DistributedRuntime) -> Endpoint {
    drt.namespace("media-test")
        .unwrap()
        .component("asr")
        .unwrap()
        .endpoint("generate")
}

pub type RealtimeRouter = PushRouter<Value, Annotated<RealtimeServerEvent>>;

pub async fn router(endpoint: &Endpoint) -> RealtimeRouter {
    let client = endpoint.client().await.unwrap();
    tokio::time::timeout(DEADLINE, client.wait_for_instances())
        .await
        .unwrap()
        .unwrap();
    PushRouter::from_client_with_options(
        client,
        RouterMode::RoundRobin,
        dynamo_llm::kv_router::plugins::push_router_options(),
    )
    .await
    .unwrap()
}

pub fn session_update(model: &str) -> Value {
    json!({"type": "session.update", "session": {
        "type": "transcription", "audio": {"input": {
            "format": {"type": "audio/pcm", "rate": 24000},
            "transcription": {"model": model, "language": "en"}, "turn_detection": null
        }}
    }})
}
