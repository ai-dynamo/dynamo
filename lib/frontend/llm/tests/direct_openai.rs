// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct OpenAI requests through the shipped plugin, discovery, router and HTTP service.
//! Only the upstream OpenAI servers are simulated.

use std::{sync::Arc, time::Duration};

use axum::{
    Json, Router,
    body::Body,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
};
use dynamo_backend_common::{
    direct::{DirectEngineOptions, DirectEngineSpec, serve_direct_engines_with_shutdown_drain},
    plugins::{
        EngineHost, EngineParameters,
        host::{self, EnginePluginRegistryHostExt},
    },
};
use dynamo_discovery::ModelWatcher;
use dynamo_llm::http::service::service_v2::HttpService;
use dynamo_metrics::request::Metrics;
use dynamo_model_card::{
    endpoint_type::EndpointType, frontend_config::FrontendApiConfig, model_type::ModelType,
    router_config::RouterConfig,
};
use dynamo_runtime::{
    DistributedRuntime, Runtime, distributed::DistributedConfig, namespace::NamespaceFilter,
};
use serde_json::json;
use tokio::{sync::Notify, time::timeout};

#[path = "common/ports.rs"]
mod ports;

async fn with_frontend<const N: usize>(replicas: [Router; N], test: impl AsyncFnOnce(u16)) {
    const NS: &str = "direct-openai";
    timeout(Duration::from_secs(15), async {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let mut specs = Vec::new();
        for app in replicas {
            let (listener, port) = ports::bind_random_port().await;
            specs.push(DirectEngineSpec {
                url: format!("http://127.0.0.1:{port}"),
            });
            let app = app.route(
                "/v1/models",
                get(|| async { Json(json!({"data": [{"id":"speech"}]})) }),
            );
            let shutdown = drt.primary_token();
            tokio::spawn(async move {
                axum::serve(listener, app)
                    .with_graceful_shutdown(shutdown.cancelled_owned())
                    .await
                    .unwrap();
            });
        }
        let plugin = dynamo_engine_plugins::default_registry()
            .resolve(EngineHost::Direct, "openai", &EngineParameters::empty())
            .unwrap();
        let factory = host::direct_engine_factory(
            plugin,
            DirectEngineOptions {
                namespace: NS.into(),
                model_path: None,
            },
        );
        serve_direct_engines_with_shutdown_drain(&drt, specs, factory, Duration::ZERO)
            .await
            .unwrap();

        let (listener, port) = ports::bind_random_port().await;
        let mut config = FrontendApiConfig::default();
        config.enable_openai_relay();
        let service = HttpService::builder()
            .port(port)
            .frontend_api_config(config)
            .build()
            .unwrap();
        for endpoint in [
            EndpointType::Chat,
            EndpointType::Completion,
            EndpointType::Audios,
            EndpointType::Transcriptions,
            EndpointType::Realtime,
        ] {
            service.enable_model_endpoint(endpoint, true).unwrap();
        }
        let manager = service.state().manager_clone();
        let mut watcher = ModelWatcher::new(
            drt.clone(),
            manager.clone(),
            RouterConfig::default(),
            0,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        );
        let supported = ModelType::Audios
            | ModelType::Realtime
            | ModelType::Chat
            | ModelType::Completions
            | ModelType::Transcriptions;
        watcher.set_supported_frame_types(supported);
        let watcher = Arc::new(watcher);
        let filter = NamespaceFilter::Exact(NS.into());
        let models = drt
            .discovery()
            .list_and_watch(filter.model_query(), Some(drt.primary_token()))
            .await
            .unwrap();
        tokio::spawn(watcher.watch(models, filter));
        let server = service
            .spawn_with_listener(drt.primary_token(), listener)
            .await;
        while !service.state().is_ready()
            || manager
                .get_committed_model("speech")
                .is_none_or(|model| model.total_workers() != N)
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let model = manager.get_committed_model("speech").unwrap();
        assert_eq!(model.engine_model_types(), supported);
        assert!(!model.has_realtime_engine());
        assert!(!model.has_chat_engine());
        assert_eq!(manager.list_chat_completions_models(), ["speech"]);
        let ready = reqwest::Client::new()
            .get(format!("http://127.0.0.1:{port}/v1/models/speech/ready"))
            .send()
            .await
            .unwrap();
        assert_eq!(ready.status(), StatusCode::OK);
        test(port).await;
        drt.shutdown();
        server.await.unwrap().unwrap();
    })
    .await
    .expect("direct OpenAI test timed out");
}

mod websocket {
    use super::*;
    use axum::extract::{
        RawQuery,
        ws::{CloseFrame, Message as Upstream, WebSocketUpgrade},
    };
    use futures::{SinkExt, StreamExt};
    use tokio_tungstenite::{
        connect_async,
        tungstenite::{Error, Message, client::IntoClientRequest},
    };

    #[tokio::test]
    async fn realtime_routes_once_per_session_and_relays_the_server_greeting() {
        const QUERY: &str = "model=speech&tag=one%2Btwo&tag=three";
        let replicas = ["one", "two"].map(|id| {
            Router::new().route(
                "/v1/realtime",
                get(
                    move |ws: WebSocketUpgrade,
                          RawQuery(query): RawQuery,
                          headers: axum::http::HeaderMap| async move {
                        assert_eq!(headers["openai-beta"], "realtime=v1");
                        assert_eq!(query.as_deref(), Some(QUERY));
                        ws.on_upgrade(move |mut socket| async move {
                            let greeting = json!({"type":"session.created","replica":id});
                            socket
                                .send(Upstream::Text(greeting.to_string().into()))
                                .await
                                .unwrap();
                            while let Some(Ok(Upstream::Text(data))) = socket.recv().await {
                                let reply = format!("{id}:{data}");
                                socket.send(Upstream::Text(reply.into())).await.unwrap();
                            }
                        })
                    },
                ),
            )
        });
        with_frontend(replicas, async |port| {
            let url = format!("ws://127.0.0.1:{port}/v1/realtime?{QUERY}");
            let mut ids = Vec::new();
            for _ in 0..2 {
                let mut request = url.as_str().into_client_request().unwrap();
                request
                    .headers_mut()
                    .insert("openai-beta", "realtime=v1".parse().unwrap());
                let (mut client, _) = connect_async(request).await.unwrap();
                let first = client.next().await.unwrap().unwrap().into_text().unwrap();
                let event: serde_json::Value = serde_json::from_str(&first).unwrap();
                assert_eq!(event["type"], "session.created");
                let id = event["replica"].as_str().unwrap();
                for data in ["first", "next"] {
                    client.send(Message::Text(data.into())).await.unwrap();
                    assert_eq!(
                        client.next().await.unwrap().unwrap(),
                        Message::Text(format!("{id}:{data}").into())
                    );
                }
                client.close(None).await.unwrap();
                ids.push(id.to_owned());
            }
            ids.sort();
            assert_eq!(ids, ["one", "two"]);
        })
        .await;
    }

    #[tokio::test]
    async fn speech_returns_binary_audio_before_text_input_finishes() {
        let upstream = Router::new().route(
            "/v1/audio/speech/stream",
            get(|ws: WebSocketUpgrade| async move {
                ws.on_upgrade(|mut socket| async move {
                    assert_eq!(
                        socket.recv().await.unwrap().unwrap(),
                        Upstream::Text("first".into())
                    );
                    socket
                        .send(Upstream::Binary(vec![0, 255, 1].into()))
                        .await
                        .unwrap();
                    assert_eq!(
                        socket.recv().await.unwrap().unwrap(),
                        Upstream::Text("done".into())
                    );
                    socket
                        .send(Upstream::Close(Some(CloseFrame {
                            code: 1000,
                            reason: "finished".into(),
                        })))
                        .await
                        .unwrap();
                })
            }),
        );
        with_frontend([upstream], async |port| {
            // One model is available. The client can leave it out of the URL.
            let (mut client, _) =
                connect_async(format!("ws://127.0.0.1:{port}/v1/audio/speech/stream"))
                    .await
                    .unwrap();
            client.send(Message::Text("first".into())).await.unwrap();
            assert_eq!(
                client.next().await.unwrap().unwrap(),
                Message::Binary(vec![0, 255, 1].into())
            );
            client.send(Message::Text("done".into())).await.unwrap();
            let Message::Close(Some(close)) = client.next().await.unwrap().unwrap() else {
                panic!("expected upstream close")
            };
            assert_eq!(u16::from(close.code), 1000);
            assert_eq!(close.reason.as_str(), "finished");
            client.flush().await.unwrap();
        })
        .await;
    }

    #[tokio::test]
    async fn rejects_unknown_model_and_upstream_refusal_before_upgrade() {
        let overload = dynamo_error::http::overload_status_code();
        let upstream = Router::new().route(
            "/v1/realtime",
            get(move |RawQuery(query): RawQuery| async move {
                if query.as_deref() == Some("model=speech&busy=true") {
                    overload
                } else {
                    StatusCode::TOO_MANY_REQUESTS
                }
            }),
        );
        with_frontend([upstream], async |port| {
            for (query, status) in [
                ("model=unknown", StatusCode::NOT_FOUND),
                ("model=speech", StatusCode::TOO_MANY_REQUESTS),
                ("model=speech&busy=true", overload),
            ] {
                let url = format!("ws://127.0.0.1:{port}/v1/realtime?{query}");
                let Err(Error::Http(reply)) = connect_async(url).await else {
                    panic!("expected HTTP refusal for {query}")
                };
                assert_eq!(reply.status(), status);
                let error: serde_json::Value =
                    serde_json::from_slice(reply.body().as_deref().unwrap()).unwrap();
                assert_eq!(error["code"], status.as_u16());
                assert!(error["message"].is_string());
                assert!(error["type"].is_string());
            }
            let url = format!("ws://127.0.0.1:{port}/v1/audio/speech/stream?model=speech");
            let Err(Error::Http(reply)) = connect_async(url).await else {
                panic!("expected rejection for unsupported streaming speech")
            };
            assert_eq!(reply.status(), StatusCode::NOT_FOUND);
            let error: serde_json::Value =
                serde_json::from_slice(reply.body().as_deref().unwrap()).unwrap();
            assert_eq!(error["message"], "Upstream WebSocket route is unavailable");
        })
        .await;
    }
}

#[tokio::test]
async fn preserves_unary_json_and_routes_each_request_to_one_replica() {
    const CHAT: &str = r#"{ "model":"speech", "stream":false, "vendor_flag":42,
        "messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}]}]}"#;
    let replicas = ["one", "two"].map(|id| {
        Router::new().route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap, body: String| async move {
                assert_eq!(body, CHAT);
                assert!(!headers.contains_key("authorization"));
                assert_eq!(headers["openai-beta"], "preview");
                (
                    [("content-type", "application/json")],
                    format!(r#"{{ "vendor_replica": "{id}" }}"#),
                )
            }),
        )
    });
    with_frontend(replicas, async |port| {
        let client = reqwest::Client::new();
        let mut results = Vec::new();
        for _ in 0..2 {
            let response = client
                .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
                .bearer_auth("client-only")
                .header("content-type", "application/json")
                .header("openai-beta", "preview")
                .body(CHAT)
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap();
            results.push(response.text().await.unwrap());
        }
        results.sort();
        assert_eq!(
            results,
            [
                r#"{ "vendor_replica": "one" }"#,
                r#"{ "vendor_replica": "two" }"#
            ]
        );
    })
    .await;
}

#[tokio::test]
async fn streams_native_events_unchanged_and_counts_the_request() {
    const FIRST: &str = "event: custom\ndata: {\"extra\":true}\n\n";
    const LAST: &str =
        "data: {\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n";
    let release = Arc::new(Notify::new());
    let gate = release.clone();
    let upstream = Router::new().route(
        "/v1/completions",
        post(move || async move {
            let stream = async_stream::stream! {
                yield Ok::<_, std::io::Error>(FIRST);
                gate.notified().await;
                yield Ok(LAST);
            };
            (
                [("content-type", "text/event-stream")],
                Body::from_stream(stream),
            )
        }),
    );
    with_frontend([upstream], async |port| {
        let mut response = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/completions"))
            .json(&json!({
                "model": "speech",
                "prompt": "hello",
                "stream": true,
                "stream_options": {"include_usage": true}
            }))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        let mut first = Vec::new();
        while first.len() < FIRST.len() {
            first.extend_from_slice(&response.chunk().await.unwrap().unwrap());
        }
        assert_eq!(first, FIRST.as_bytes());
        release.notify_one();
        assert_eq!(response.text().await.unwrap(), LAST);
        let metrics = reqwest::get(format!("http://127.0.0.1:{port}/metrics"))
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(metrics.contains(
            r#"requests_total{endpoint="completions",error_type="",model="speech",request_type="stream",status="success"} 1"#,
        ));
        assert!(!metrics.contains("input_tokens_total{model=\"speech\"} 4\n"));
        assert!(!metrics.contains("output_tokens_total{model=\"speech\"} 2\n"));
    })
    .await;
}

#[tokio::test]
async fn speech_streams_pcm_before_upstream_finishes() {
    let release = Arc::new(Notify::new());
    let gate = release.clone();
    let upstream = Router::new().route(
        "/v1/audio/speech",
        post(move || async move {
            let stream = async_stream::stream! {
                yield Ok::<_, std::io::Error>(&b"\x00\x01"[..]);
                gate.notified().await;
                yield Ok(&b"\xff\xfe"[..]);
            };
            ([("content-type", "audio/pcm")], Body::from_stream(stream))
        }),
    );
    with_frontend([upstream], async |port| {
        let mut response = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/audio/speech"))
            .json(&json!({"model":"speech","input":"hello","response_format":"pcm"}))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        assert_eq!(response.headers()["content-type"], "audio/pcm");
        let mut first = Vec::new();
        while first.len() < 2 {
            first.extend_from_slice(&response.chunk().await.unwrap().unwrap());
        }
        assert_eq!(first, b"\x00\x01");
        release.notify_one();
        assert_eq!(response.bytes().await.unwrap().as_ref(), b"\xff\xfe");
    })
    .await;
}

#[tokio::test]
async fn transcription_preserves_multipart_audio_and_streaming() {
    const TYPE: &str = "multipart/form-data; boundary=example";
    const FORM: &[u8] = b"--example\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n\x00\xff\r\n\
        --example\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nspeech\r\n--example\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n--example--\r\n";
    let upstream = Router::new().route(
        "/v1/audio/transcriptions",
        post(|headers: HeaderMap, body: axum::body::Bytes| async move {
            assert_eq!(headers["content-type"], TYPE);
            assert_eq!(body.as_ref(), FORM);
            ([("content-type", "text/event-stream")], "data: hello\n\n")
        }),
    );
    with_frontend([upstream], async |port| {
        let response = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/audio/transcriptions"))
            .header("content-type", TYPE)
            .body(FORM)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.text().await.unwrap(), "data: hello\n\n");
    })
    .await;
}

#[tokio::test]
async fn rejects_invalid_routing_metadata_locally() {
    let upstream = Router::new().fallback(|| async { StatusCode::IM_A_TEAPOT });
    with_frontend([upstream], async |port| {
        let client = reqwest::Client::new();
        for (body, expected) in [
            ("{", StatusCode::BAD_REQUEST),
            (r#"{"model":42}"#, StatusCode::BAD_REQUEST),
            (r#"{"model":"unregistered"}"#, StatusCode::NOT_FOUND),
        ] {
            let response = client
                .post(format!("http://127.0.0.1:{port}/v1/audio/speech"))
                .header("content-type", "application/json")
                .body(body)
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), expected);
        }
    })
    .await;
}

#[tokio::test]
async fn forwards_an_unsupported_chat_route_error_from_the_server() {
    let upstream = Router::new().route(
        "/v1/chat/completions",
        post(|| async { (StatusCode::NOT_FOUND, "chat unavailable for this model") }),
    );
    with_frontend([upstream], async |port| {
        let response = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .json(&json!({"model":"speech","messages":[]}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            response.text().await.unwrap(),
            "chat unavailable for this model"
        );
    })
    .await;
}

#[tokio::test]
async fn preserves_upstream_validation_errors() {
    let upstream = Router::new().route(
        "/v1/audio/speech",
        post(|| async {
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                [("retry-after", "4")],
                Json(json!({"error":{"message":"invalid voice"}})),
            )
        }),
    );
    with_frontend([upstream], async |port| {
        let response = reqwest::Client::new()
            .post(format!("http://127.0.0.1:{port}/v1/audio/speech"))
            .json(&json!({"model":"speech","input":"hello","voice":"unknown"}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(response.headers()["retry-after"], "4");
        assert_eq!(
            response.json::<serde_json::Value>().await.unwrap(),
            json!({"error":{"message":"invalid voice"}})
        );
    })
    .await;
}
