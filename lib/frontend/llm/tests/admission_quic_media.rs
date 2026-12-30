// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A queued QUIC request must be cancellable while the frontend still owns its media.

use std::{sync::Arc, time::Duration};

use anyhow::Error;
use dynamo_backend_common::admission_gate::{BackendAdmissionGate, WorkerAdmissionGate};
use dynamo_frontend_protocols::{
    request_state::tracker::RequestPhase,
    worker::{
        decoded_media::DecodedMediaDescriptor,
        llm_backend::{LLMEngineOutput, PreprocessedRequest},
        preprocessor::MultimodalData,
    },
};
use dynamo_metrics::request::Metrics;
use dynamo_router_host::migration::Migration;
use dynamo_runtime::{
    CancellationToken, DistributedRuntime, Runtime,
    distributed::DistributedConfig,
    error::{DynamoError, ErrorType},
    pipeline::{
        AsyncEngine, AsyncEngineContextProvider, ManyOut, Operator, PushRouter, ResponseStream,
        RouterMode, SingleIn, async_trait,
        network::{Ingress, ResponsePlaneMode},
    },
    protocols::annotated::Annotated,
};
use tokio::{sync::Notify, time::timeout};

type Output = Annotated<LLMEngineOutput>;

struct Worker {
    gate: Arc<BackendAdmissionGate>,
    queued: Notify,
    cancelled: Notify,
    settle: Notify,
}

#[async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Output>, Error> for Worker {
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Output>, Error> {
        assert_eq!(request.phase(), RequestPhase::Aggregated);
        let context = request.context();
        let admission = self.gate.admit::<Output, _>(&context, None, async {
            panic!("the queued request reached the engine")
        });
        tokio::pin!(admission);
        // The gate enqueues on its first poll. Keep the only engine slot occupied.
        assert!(futures::poll!(&mut admission).is_pending());
        self.queued.notify_one();
        let error = admission.await.unwrap_err();
        assert_eq!(
            error.downcast_ref::<DynamoError>().unwrap().error_type(),
            ErrorType::Cancelled
        );
        assert!(context.is_killed());
        // Hold the error prologue so the test can check the detached lease.
        self.cancelled.notify_one();
        self.settle.notified().await;
        Err(error)
    }
}

#[tokio::test]
async fn quic_disconnect_cancels_queued_media_but_retains_storage_until_settlement() {
    let runtime = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(
        runtime.clone(),
        DistributedConfig {
            response_plane: Some(ResponsePlaneMode::Quic),
            ..DistributedConfig::process_local()
        },
    )
    .await
    .unwrap();
    assert_eq!(drt.response_plane(), ResponsePlaneMode::Quic);
    let endpoint = drt
        .namespace("media-admission")
        .unwrap()
        .component("worker")
        .unwrap()
        .endpoint("generate");
    let gate = temp_env::with_vars(
        [
            ("DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT", Some("1")),
            ("DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT", Some("1")),
        ],
        || {
            WorkerAdmissionGate::default()
                .get_or_create(endpoint.component())
                .unwrap()
        },
    );
    let busy = SingleIn::new(()).context();
    let held: ManyOut<Output> = gate
        .admit(&busy, None, async {
            Ok(
                ResponseStream::new(Box::pin(futures::stream::pending()), busy.clone())
                    as ManyOut<Output>,
            )
        })
        .await
        .unwrap();
    let worker = Arc::new(Worker {
        gate,
        queued: Notify::new(),
        cancelled: Notify::new(),
        settle: Notify::new(),
    });
    let client = endpoint.client().await.unwrap();
    let limit = Duration::from_secs(5);
    let started = endpoint
        .endpoint_builder()
        .handler(Ingress::for_engine(worker.clone()).unwrap())
        .graceful_shutdown(false)
        .start_with_registration()
        .await
        .unwrap();
    timeout(limit, client.wait_for_instances())
        .await
        .unwrap()
        .unwrap();
    let router = PushRouter::<PreprocessedRequest, Output>::from_client_with_options(
        client,
        RouterMode::RoundRobin,
        dynamo_router_host::plugins::push_router_options(),
    )
    .await
    .unwrap();

    // Migration attaches the frontend's registered storage to the dispatch.
    let released = CancellationToken::new();
    let mut image: DecodedMediaDescriptor = serde_json::from_value(serde_json::json!({
        "nixl_metadata": "",
        "nixl_descriptor": {"addr": 0, "size": 1, "mem_type": "Dram", "device_id": 0},
        "shape": [1], "dtype": "UINT8",
    }))
    .unwrap();
    image.source_storage = Some(Arc::new(released.clone().drop_guard()));
    let mut input: PreprocessedRequest = serde_json::from_value(serde_json::json!({
        "model": "m", "token_ids": [1],
    }))
    .unwrap();
    input.multi_modal_data = Some(Arc::new(
        [("image_url".into(), vec![MultimodalData::Decoded(image)])].into(),
    ));
    let request = SingleIn::new(input);
    let context = request.context();
    let migration = Migration::new(0, None, "m".into(), Arc::new(Metrics::new()));
    let mut dispatch = Box::pin(migration.generate(request, Arc::new(router)));
    tokio::select! {
        result = &mut dispatch => panic!("dispatch ended before admission: {result:?}"),
        result = timeout(limit, worker.queued.notified()) => result.unwrap(),
    }
    context.mark_client_disconnected();
    context.kill();
    drop(dispatch);
    timeout(limit, worker.cancelled.notified())
        .await
        .expect("QUIC did not cancel the queued request before the prologue");
    assert!(
        !released.is_cancelled(),
        "media released before the worker settled"
    );
    worker.settle.notify_one();
    timeout(limit, released.cancelled())
        .await
        .expect("media still held after the worker settled");
    drop(held);
    timeout(limit, started.shutdown()).await.unwrap().unwrap();
    runtime.shutdown();
}
