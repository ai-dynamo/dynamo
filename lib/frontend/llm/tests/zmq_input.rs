// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The experimental ZMQ input: a ZMQ client's session reaches a directly hosted action
//! policy through the frontend's router, and the host still serves the system routes.

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use dynamo_backend_common::direct::{
    DirectEngineFactory, DirectEngineSpec, serve_direct_engines_with_shutdown_drain,
};
use dynamo_backend_common::experimental::actions::{
    ActionEngine, ActionFrame, ActionResponse, OPENPI_PREDICTION_CONTRACT, PolicyOperation,
};
use dynamo_backend_common::plugins::EngineBuild;
use dynamo_backend_common::{DynamoError, EngineConfig, EngineKind, WorkerConfig};
use dynamo_llm::entrypoint::EngineConfig as FrontendEngineConfig;
use dynamo_llm::entrypoint::input::{Input, run_input};
use dynamo_model_card::local_model::LocalModelBuilder;
use dynamo_runtime::distributed::DistributedConfig;
use dynamo_runtime::pipeline::{AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn};
use dynamo_runtime::{DistributedRuntime, Runtime};
use futures::FutureExt;

const NAMESPACE: &str = "zmq-input";
const POLICY: &str = "policy";

/// Echoes every prediction observation, after advertising a metadata frame.
struct EchoPolicy;

#[async_trait]
impl ActionEngine for EchoPolicy {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        let contract = vec![POLICY.to_string(), "metadata-contract".to_string()];
        Ok(EngineConfig {
            model: POLICY.to_string(),
            runtime_data: [(OPENPI_PREDICTION_CONTRACT.to_owned(), contract.into())].into(),
            ..EngineConfig::default()
        })
    }

    async fn generate(
        &self,
        input: SingleIn<PolicyOperation>,
    ) -> Result<ManyOut<ActionResponse>, DynamoError> {
        let (op, context) = input.into_parts();
        let frame = match op {
            PolicyOperation::Metadata => ActionFrame::binary(&b"metadata"[..]),
            PolicyOperation::Predict(obs) => {
                let is_busy = obs
                    .observation
                    .windows(b"test-text-error".len())
                    .any(|w| w == b"test-text-error");
                let is_close = obs
                    .observation
                    .windows(b"test-close".len())
                    .any(|w| w == b"test-close");
                if is_busy {
                    ActionFrame::text("policy scheduler: busy")
                } else if is_close {
                    ActionFrame::close(Some(1011), Some("worker failed".into()))
                } else {
                    ActionFrame::binary(obs.observation)
                }
            }
        };
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter([ActionResponse::from_data(frame)])),
            context.context(),
        ))
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }
}

fn free_tcp_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

async fn start_frontend(zmq_endpoint: String, http_port: u16) -> DistributedRuntime {
    let runtime = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
        .await
        .unwrap();
    let worker = WorkerConfig {
        namespace: NAMESPACE.to_string(),
        ..WorkerConfig::default()
    };
    let factory: DirectEngineFactory = Arc::new(move |_spec: &DirectEngineSpec| {
        let engine = EngineKind::Action(Arc::new(EchoPolicy));
        futures::future::ready(Ok(EngineBuild::one(engine, worker.clone()))).boxed()
    });
    let specs = vec![DirectEngineSpec {
        url: "http://127.0.0.1:50051".to_string(),
    }];
    serve_direct_engines_with_shutdown_drain(&drt, specs, factory, Duration::from_millis(200))
        .await
        .unwrap();

    let model = LocalModelBuilder::default()
        .namespace(Some(NAMESPACE.to_string()))
        .http_host(Some("127.0.0.1".to_string()))
        .http_port(http_port)
        .build()
        .await
        .unwrap();
    let config = FrontendEngineConfig::Dynamic {
        model: Box::new(model),
        chat_engine_factory: None,
        prefill_load_estimator: None,
    };
    tokio::spawn(run_input(drt.clone(), Input::Zmq(zmq_endpoint), config));
    drt
}

/// A blocking DEALER client speaking the input's `[kind, payload]` messages.
struct Client {
    socket: zmq::Socket,
}

impl Client {
    fn connect(endpoint: &str) -> Self {
        let socket = zmq::Context::new().socket(zmq::DEALER).unwrap();
        socket.set_rcvtimeo(5_000).unwrap();
        socket.set_linger(0).unwrap();
        socket.connect(endpoint).unwrap();
        Self { socket }
    }

    fn send(&self, kind: &str, payload: &[u8]) {
        self.socket
            .send_multipart([kind.as_bytes(), payload], 0)
            .unwrap();
    }

    fn recv(&self) -> (String, Vec<u8>) {
        let mut parts = self
            .socket
            .recv_multipart(0)
            .expect("a reply before the receive timeout");
        assert_eq!(parts.len(), 2, "a reply is [kind, payload]");
        let payload = parts.pop().unwrap();
        (String::from_utf8(parts.pop().unwrap()).unwrap(), payload)
    }
}

fn close_code(payload: &[u8]) -> u16 {
    u16::from_be_bytes([payload[0], payload[1]])
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_zmq_session_reaches_the_policy_through_the_router() {
    let endpoint = format!("tcp://127.0.0.1:{}", free_tcp_port());
    let http_port = free_tcp_port();
    let drt = start_frontend(endpoint.clone(), http_port).await;

    let client_endpoint = endpoint.clone();
    tokio::task::spawn_blocking(move || {
        let client = Client::connect(&client_endpoint);
        // Until discovery lists the policy, an open is refused with a close.
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            client.send("open", POLICY.as_bytes());
            match client.recv() {
                (kind, payload) if kind == "binary" => {
                    assert_eq!(payload, b"metadata");
                    break;
                }
                (kind, payload) if kind == "close" => {
                    assert!(Instant::now() < deadline, "the policy was never listed");
                    assert_eq!(close_code(&payload), 1008, "{payload:?}");
                    std::thread::sleep(Duration::from_millis(100));
                }
                other => panic!("unexpected reply {other:?}"),
            }
        }

        // Interleave a real REQ socket with the open DEALER session. A banner
        // or a multipart reply would break the first or subsequent exchanges.
        let req = zmq::Context::new().socket(zmq::REQ).unwrap();
        req.set_rcvtimeo(5_000).unwrap();
        req.set_linger(0).unwrap();
        req.connect(&client_endpoint).unwrap();
        for endpoint in ["ping", "get_modality_config", "get_action"] {
            let payload =
                rmp_serde::to_vec_named(&serde_json::json!({"endpoint": endpoint})).unwrap();
            req.send(&payload, 0).unwrap();
            assert_eq!(req.recv_multipart(0).unwrap(), [payload]);
        }

        let valid_obs =
            rmp_serde::to_vec_named(&serde_json::json!({"endpoint": "get_action"})).unwrap();
        client.send("binary", &valid_obs);
        assert_eq!(client.recv(), ("binary".to_string(), valid_obs.clone()));

        let mut close = 1000u16.to_be_bytes().to_vec();
        close.extend_from_slice(b"done");
        client.send("close", &close);
        // PolicySessions forwards the client's close frame back.
        assert_eq!(client.recv(), ("close".to_string(), close));

        // An unknown policy name is refused.
        client.send("open", b"no-such-policy");
        let (kind, payload) = client.recv();
        assert_eq!(kind, "close");
        assert_eq!(close_code(&payload), 1008);

        // A first data frame opens a session with the sole policy.
        let other = Client::connect(&client_endpoint);
        other.send("binary", &valid_obs);
        assert_eq!(other.recv(), ("binary".to_string(), b"metadata".to_vec()));
        assert_eq!(other.recv(), ("binary".to_string(), valid_obs));
    })
    .await
    .unwrap();

    let health = reqwest::get(format!("http://127.0.0.1:{http_port}/health"))
        .await
        .expect("the host serves the system routes beside the ZMQ socket");
    assert!(health.status().is_success(), "{}", health.status());

    drt.shutdown();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn req_receives_msgpack_errors_and_reopens_after_close() {
    let endpoint = format!("tcp://127.0.0.1:{}", free_tcp_port());
    let drt = start_frontend(endpoint.clone(), free_tcp_port()).await;
    tokio::task::spawn_blocking(move || {
        let req = zmq::Context::new().socket(zmq::REQ).unwrap();
        req.set_rcvtimeo(5_000).unwrap();
        req.set_linger(0).unwrap();
        req.connect(&endpoint).unwrap();
        let exchange = |payload: &[u8]| {
            req.send(payload, 0).unwrap();
            let mut frames = req.recv_multipart(0).unwrap();
            assert_eq!(frames.len(), 1);
            frames.pop().unwrap()
        };
        let ping = rmp_serde::to_vec_named(&serde_json::json!({"endpoint": "ping"})).unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let response = exchange(&ping);
            if response == ping {
                break;
            }
            // Discovery may still be pending. Even a failed implicit open
            // must reply with a single MessagePack error.
            let error: serde_json::Value = rmp_serde::from_slice(&response).unwrap();
            assert!(error["error"].is_string());
            assert!(Instant::now() < deadline, "the policy was never listed");
            std::thread::sleep(Duration::from_millis(100));
        }
        for (request, reason) in [
            ("test-text-error", "policy scheduler: busy"),
            ("test-close", "worker failed"),
        ] {
            let payload =
                rmp_serde::to_vec_named(&serde_json::json!({"endpoint": request})).unwrap();
            let error: serde_json::Value = rmp_serde::from_slice(&exchange(&payload)).unwrap();
            assert_eq!(error["error"], reason);
            assert_eq!(exchange(&ping), ping);
        }
    })
    .await
    .unwrap();
    drt.shutdown();
}
