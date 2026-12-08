// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A withdrawn worker can finish accepted handshakes and established streams.
//! Losing its request endpoint must cancel any remaining handshakes.

#[path = "common/selector.rs"]
mod selector;

use std::sync::Arc;
use std::time::Duration;

use anyhow::Error;
use async_trait::async_trait;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

use dynamo_runtime::pipeline::network::egress::push_router::{PushRouter, RouterMode};
use dynamo_runtime::{
    DistributedRuntime, Runtime,
    distributed::DistributedConfig,
    engine::{AsyncEngine, AsyncEngineContextProvider},
    error::{DynamoError, ErrorType, match_error_chain},
    pipeline::{
        ManyOut, ResponseStream, SingleIn,
        network::{Ingress, ResponsePlaneMode},
    },
    protocols::maybe_error::MaybeError,
};

#[derive(Clone, Debug, Deserialize, Serialize)]
struct TestResponse {
    #[serde(default)]
    error: Option<DynamoError>,
}

impl MaybeError for TestResponse {
    fn from_err(err: impl std::error::Error + 'static) -> Self {
        Self {
            error: Some(DynamoError::from(
                Box::new(err) as Box<dyn std::error::Error + 'static>
            )),
        }
    }

    fn err(&self) -> Option<DynamoError> {
        self.error.clone()
    }
}

struct StalledEngine {
    request_received: Arc<Notify>,
    release_request: Arc<Notify>,
}

struct HangingResponseEngine {
    release_stream: Arc<Notify>,
}

#[async_trait]
impl AsyncEngine<SingleIn<u64>, ManyOut<TestResponse>, Error> for HangingResponseEngine {
    async fn generate(&self, input: SingleIn<u64>) -> Result<ManyOut<TestResponse>, Error> {
        let (_request, context) = input.into_parts();
        let release_stream = self.release_stream.clone();
        let stream = futures::stream::once(async move {
            release_stream.notified().await;
            TestResponse { error: None }
        });
        Ok(ResponseStream::new(Box::pin(stream), context.context()))
    }
}

#[async_trait]
impl AsyncEngine<SingleIn<u64>, ManyOut<TestResponse>, Error> for StalledEngine {
    async fn generate(&self, input: SingleIn<u64>) -> Result<ManyOut<TestResponse>, Error> {
        self.request_received.notify_one();
        self.release_request.notified().await;
        let (_request, context) = input.into_parts();
        Ok(ResponseStream::new(
            Box::pin(futures::stream::empty()),
            context.context(),
        ))
    }
}

async fn assert_pending_handshakes_follow_worker_liveness(
    distributed: &DistributedRuntime,
    plane: ResponsePlaneMode,
) {
    let endpoint = distributed
        .namespace(format!("worker_removal_cancellation_{}", plane.name()))
        .unwrap()
        .component("backend".to_string())
        .unwrap()
        .endpoint("stalled_generate".to_string());

    let request_received = Arc::new(Notify::new());
    let release_request = Arc::new(Notify::new());
    let ingress = Ingress::for_engine(Arc::new(StalledEngine {
        request_received: request_received.clone(),
        release_request: release_request.clone(),
    }))
    .unwrap();
    let started = endpoint
        .clone()
        .endpoint_builder()
        .handler(ingress)
        .graceful_shutdown(false)
        .start_with_registration()
        .await
        .unwrap();

    let client = endpoint.client().await.unwrap();
    client.wait_for_instances().await.unwrap();
    let mut instance_updates = client.instance_source.as_ref().clone();
    let router = PushRouter::<u64, TestResponse>::from_client_with_options(
        client,
        RouterMode::RoundRobin,
        selector::options(),
    )
    .await
    .unwrap();

    let mut requests = tokio::task::JoinSet::new();
    for _ in 0..2 {
        let router = router.clone();
        requests.spawn(async move { router.generate(SingleIn::new(42)).await });
        tokio::time::timeout(Duration::from_secs(5), request_received.notified())
            .await
            .expect("worker did not receive the request");
    }

    endpoint.unregister_endpoint_instance().await.unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while !instance_updates.borrow_and_update().is_empty() {
            instance_updates.changed().await.unwrap();
        }
    })
    .await
    .expect("client did not observe the worker leaving discovery");

    // The worker left discovery but still answers liveness probes.
    release_request.notify_one();
    let mut response = tokio::time::timeout(Duration::from_secs(5), requests.join_next())
        .await
        .expect("live worker did not complete its pending handshake")
        .unwrap()
        .expect("request task panicked")
        .expect("withdrawal cancelled an accepted request on a live worker");
    assert!(
        tokio::time::timeout(Duration::from_secs(5), response.next())
            .await
            .expect("live worker did not finish its response")
            .is_none()
    );

    // Remove the request handler without draining so the next probe observes loss.
    distributed
        .request_plane_server()
        .await
        .unwrap()
        .unregister_endpoint_instance(&endpoint.id(), started.instance().id(), Duration::ZERO)
        .await
        .unwrap();
    let error = tokio::time::timeout(Duration::from_secs(5), requests.join_next())
        .await
        .expect("lost worker left a pending handshake blocked")
        .unwrap()
        .expect("request task panicked")
        .expect_err("request unexpectedly succeeded after its worker was lost");
    assert!(
        match_error_chain(error.as_ref(), &[ErrorType::Disconnected], &[]),
        "expected a disconnected error, got: {error:#}"
    );

    release_request.notify_one();
    tokio::time::timeout(Duration::from_secs(5), started.shutdown())
        .await
        .expect("worker endpoint did not shut down after releasing the request")
        .unwrap();
}

async fn assert_removal_drains_established_response_stream(
    distributed: &DistributedRuntime,
    plane: ResponsePlaneMode,
) {
    let endpoint = distributed
        .namespace(format!(
            "active_worker_removal_cancellation_{}",
            plane.name()
        ))
        .unwrap()
        .component("backend".to_string())
        .unwrap()
        .endpoint("active_generate".to_string());

    let release_stream = Arc::new(Notify::new());
    let ingress = Ingress::for_engine(Arc::new(HangingResponseEngine {
        release_stream: release_stream.clone(),
    }))
    .unwrap();
    let started = endpoint
        .clone()
        .endpoint_builder()
        .handler(ingress)
        .graceful_shutdown(false)
        .start_with_registration()
        .await
        .unwrap();

    let client = endpoint.client().await.unwrap();
    client.wait_for_instances().await.unwrap();
    let mut instance_updates = client.instance_source.as_ref().clone();
    let router = PushRouter::<u64, TestResponse>::from_client_with_options(
        client,
        RouterMode::RoundRobin,
        selector::options(),
    )
    .await
    .unwrap();
    let mut response =
        tokio::time::timeout(Duration::from_secs(5), router.generate(SingleIn::new(42)))
            .await
            .expect("worker did not establish its response stream")
            .unwrap();

    endpoint.unregister_endpoint_instance().await.unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while !instance_updates.borrow_and_update().is_empty() {
            instance_updates.changed().await.unwrap();
        }
    })
    .await
    .expect("client did not observe the worker leaving discovery");

    release_stream.notify_one();
    let item = tokio::time::timeout(Duration::from_secs(5), response.next())
        .await
        .expect("established response stream did not drain after worker removal")
        .expect("established response stream ended before yielding its response");
    assert!(
        item.err().is_none(),
        "established response stream unexpectedly failed: {:?}",
        item.err()
    );

    assert!(
        tokio::time::timeout(Duration::from_secs(5), response.next())
            .await
            .expect("established response stream did not finish")
            .is_none()
    );

    tokio::time::timeout(Duration::from_secs(5), started.shutdown())
        .await
        .expect("worker endpoint did not shut down after draining the stream")
        .unwrap();
}

#[tokio::test]
async fn worker_withdrawal_drains_live_requests_and_detects_worker_loss() {
    // The runtime's explicit response plane must also govern worker ingress,
    // even when the process environment selects a different transport.
    temp_env::async_with_vars(
        [
            ("DYN_RESPONSE_PLANE", Some("quic")),
            ("DYN_TCP_RESPONSE_STREAM_HOST", Some("127.0.0.1")),
        ],
        async {
            // Every scenario shares the process-wide request-plane listener and its runtime.
            let runtime = Runtime::from_current().unwrap();
            for plane in [
                ResponsePlaneMode::Tcp,
                ResponsePlaneMode::Quic,
                ResponsePlaneMode::Velo,
            ] {
                let config = DistributedConfig {
                    response_plane: Some(plane),
                    ..DistributedConfig::process_local()
                };
                let distributed = DistributedRuntime::new(runtime.clone(), config)
                    .await
                    .unwrap();

                assert_pending_handshakes_follow_worker_liveness(&distributed, plane).await;
                assert_removal_drains_established_response_stream(&distributed, plane).await;
            }

            runtime.shutdown();
        },
    )
    .await;
}
