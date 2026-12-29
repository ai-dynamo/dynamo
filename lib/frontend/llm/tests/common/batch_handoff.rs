// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exercise HTTP cancellation through real prefill, session affinity and decode routing.

use super::*;
use dynamo_frontend_protocols::{
    nvext::{SESSION_AFFINITY_CONTEXT_KEY, SessionAffinityId},
    request_state::tracker::RequestPhase,
    worker::llm_backend::{LLMEngineOutput, PreprocessedRequest},
};
use dynamo_router_host::{
    LlmDispatch, PrefillRouter, RoutingHost,
    session_affinity::{AffinityCoordinator, SessionAffinityMode},
};
use dynamo_runtime::{
    DistributedRuntime, Runtime,
    component::Instance,
    distributed::DistributedConfig,
    pipeline::{AddressedRequest, ManyIn, Operator, RouterMode, StreamingDispatch},
};
use dynamo_state_sync::load::{LoadThresholdHandle, RouterLoadSource, RoutingLoadContext};
use std::{sync::atomic::AtomicUsize, time::Duration};
use tokio::sync::Notify;

#[derive(Default)]
struct Workers {
    staged: AtomicBool,
    released: Notify,
}

#[async_trait]
impl StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>> for Workers {
    async fn generate(
        &self,
        request: SingleIn<AddressedRequest<PreprocessedRequest>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let (addressed, ctx) = request.transfer(());
        let (input, _, _) = addressed.into_parts();
        let mut output = LLMEngineOutput::length();
        match input.phase() {
            RequestPhase::Prefill => {
                assert!(!self.staged.swap(true, Ordering::SeqCst));
                output.disaggregated_params =
                    Some(Box::new(serde_json::json!({"ctx_request_id": 7})));
            }
            RequestPhase::Decode => {
                assert!(input.staged_kv_cleanup);
                assert_eq!(
                    input.prefill_result.unwrap().disaggregated_params["ctx_request_id"],
                    7
                );
                assert!(ctx.context().is_killed());
                assert!(self.staged.swap(false, Ordering::SeqCst));
                self.released.notify_one();
            }
            RequestPhase::Aggregated => panic!("unexpected prefill bypass"),
        }
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter([Annotated::from_data(output)])),
            ctx.context(),
        ))
    }

    async fn generate_bidirectional(
        &self,
        _: Instance,
        _: String,
        _: ManyIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        unreachable!()
    }
}

struct BatchEngine {
    prompts: AtomicUsize,
    prefill: Arc<PrefillRouter>,
    decode: Arc<RoutingHost>,
    session: SessionAffinityId,
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateCompletionRequest>,
        ManyOut<Annotated<NvCreateCompletionResponse>>,
        Error,
    > for BatchEngine
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateCompletionResponse>>, Error> {
        self.prompts.fetch_add(1, Ordering::SeqCst);
        let input = PreprocessedRequest::builder()
            .model(BATCH_MODEL.into())
            .token_ids(vec![1])
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()?;
        let (_, mut request) = request.transfer(input);
        request.insert(SESSION_AFFINITY_CONTEXT_KEY, self.session.clone());
        let stream = self.prefill.generate(request, self.decode.clone()).await?;
        Ok(ResponseStream::new(
            Box::pin(futures::stream::empty()),
            stream.context(),
        ))
    }
}

#[tokio::test]
async fn test_batch_disconnect_during_decode_affinity_wait_releases_staged_kv() {
    let runtime = Runtime::from_current().unwrap();
    let distributed = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let endpoint = distributed
        .namespace("batch-handoff")
        .unwrap()
        .component("workers")
        .unwrap()
        .endpoint("generate");
    let client = endpoint.client().await.unwrap();
    endpoint.register_endpoint_instance().await.unwrap();
    let limit = Duration::from_secs(5);
    timeout(limit, client.wait_for_instances())
        .await
        .unwrap()
        .unwrap();
    let workers = Arc::new(Workers::default());
    let host = |source, affinity: Option<AffinityCoordinator>| {
        let client = client.clone();
        let dispatch = workers.clone() as LlmDispatch;
        let token = distributed.child_token();
        async move {
            let load = RoutingLoadContext::start(
                client.clone(),
                source,
                LoadThresholdHandle::new(Default::default()),
                &token,
                None,
            )
            .await
            .unwrap();
            Arc::new(
                RoutingHost::builder(client, RouterMode::RoundRobin)
                    .load_context(load)
                    .dispatch(dispatch)
                    .affinity_coordinator(affinity)
                    .build()
                    .await
                    .unwrap(),
            )
        }
    };
    let prefill = PrefillRouter::disabled(
        Arc::new(dynamo_discovery::ModelManager::new()),
        RouterMode::RoundRobin,
        None,
    );
    prefill.set_test_host(&endpoint, host(RouterLoadSource::Prefill, None).await);
    let affinity =
        AffinityCoordinator::new(Duration::from_secs(60), SessionAffinityMode::Hard).unwrap();
    let session = SessionAffinityId::new("batch-session");
    let holder = affinity.hold_initialization(&session).await;
    let engine = Arc::new(BatchEngine {
        prompts: AtomicUsize::new(0),
        prefill,
        decode: host(RouterLoadSource::Decode, Some(affinity.clone())).await,
        session,
    });
    let (port, metrics, token, task) = start_batch_service(engine.clone()).await;
    let request = reqwest::Client::new()
        .post(format!("http://localhost:{port}/v1/completions"))
        .json(&serde_json::json!({"model": BATCH_MODEL, "prompt": ["first", "second"]}))
        .send();

    // Drop the HTTP request only once decode is parked behind the other session owner.
    tokio::select! {
        result = request => panic!("request finished before disconnect: {result:?}"),
        result = timeout(limit, affinity.wait_for_initializing_waiter()) => result.unwrap(),
    }
    request_metrics::assert_cancelled(
        &metrics,
        BATCH_MODEL,
        Endpoint::Completions,
        RequestType::Unary,
    )
    .await;
    assert_eq!(metrics.get_client_disconnect_count(), 1);
    assert!(workers.staged.load(Ordering::SeqCst));
    drop(holder);
    timeout(limit, workers.released.notified())
        .await
        .expect("decode never received the staged KV handoff after HTTP cancellation");
    assert!(!workers.staged.load(Ordering::SeqCst));
    assert_eq!(engine.prompts.load(Ordering::SeqCst), 1);
    stop_http_service(token, task).await;
    runtime.shutdown();
}
