// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct OpenAI requests through the shipped plugin, discovery, router and HTTP service.
//! Only the upstream OpenAI servers are simulated.

use std::{sync::Arc, time::Duration};

use axum::{Json, Router, http::StatusCode, routing::get};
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
    endpoint_type::EndpointType, model_type::ModelType, router_config::RouterConfig,
};
use dynamo_runtime::{
    DistributedRuntime, Runtime, distributed::DistributedConfig, namespace::NamespaceFilter,
};
use serde_json::json;
use tokio::time::timeout;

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
        let mut api = dynamo_model_card::frontend_config::FrontendApiConfig::default();
        api.enable_native_websockets();
        let service = HttpService::builder()
            .frontend_api_config(api)
            .port(port)
            .build()
            .unwrap();
        for endpoint in [EndpointType::Audios, EndpointType::Realtime] {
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
        let supported = ModelType::Audios | ModelType::Realtime;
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
