// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exercise HTTP cancellation through real prefill, session affinity and decode routing.

use super::*;
use dynamo_frontend_protocols::{
    nvext::{SESSION_AFFINITY_CONTEXT_KEY, SessionAffinityId},
    request_state::tracker::RequestPhase,
    worker::llm_backend::{LLMEngineOutput, PreprocessedRequest},
};
use dynamo_protocols::types::{CompletionUsage, PromptTokensDetails};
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

#[derive(Clone, Copy, PartialEq)]
enum DisconnectAt {
    PrefillError,
    Empty,
    Terminal,
    Dispatch,
    FirstFrame,
    BeforeEof,
    TailError,
    DecodeAffinity,
}

impl DisconnectAt {
    fn has_staged_kv(self) -> bool {
        !matches!(self, Self::PrefillError | Self::Empty | Self::Terminal)
    }
}

struct Prefill {
    disconnect_at: DisconnectAt,
    blocked: Notify,
    resume: Notify,
    dropped: CancellationToken,
    staged: AtomicBool,
}

impl Prefill {
    async fn pause_at(&self, point: DisconnectAt) {
        if self.disconnect_at == point {
            self.blocked.notify_one();
            self.resume.notified().await;
        }
    }
}

struct Workers {
    prefill: Arc<Prefill>,
    decodes: AtomicUsize,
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
                let prefill = self.prefill.clone();
                let point = prefill.disconnect_at;
                if !point.has_staged_kv() {
                    let frames = stream! {
                        let _dropped = prefill.dropped.clone().drop_guard();
                        prefill.pause_at(point).await;
                        if point == DisconnectAt::PrefillError {
                            yield Annotated::from_error("prefill failed before staging");
                        } else if point == DisconnectAt::Terminal {
                            yield Annotated::from_data(LLMEngineOutput::stop());
                        }
                    };
                    return Ok(ResponseStream::new(Box::pin(frames), ctx.context()));
                }
                // A worker can stage KV before the transport even returns a stream.
                assert!(!prefill.staged.swap(true, Ordering::SeqCst));
                output.disaggregated_params =
                    Some(Box::new(serde_json::json!({"ctx_request_id": 7})));
                prefill.pause_at(DisconnectAt::Dispatch).await;
                let frames = stream! {
                    // The transfer exists, but the router is still polling for its first frame.
                    prefill.pause_at(DisconnectAt::FirstFrame).await;
                    yield Annotated::from_data(output);

                    // The next poll proves the router has consumed the transfer frame.
                    prefill.pause_at(DisconnectAt::BeforeEof).await;
                    yield Annotated::from_data(LLMEngineOutput {
                        completion_usage: Some(CompletionUsage {
                            prompt_tokens: 1,
                            completion_tokens: 0,
                            total_tokens: 1,
                            prompt_tokens_details: Some(PromptTokensDetails {
                                cached_tokens: Some(1),
                                ..Default::default()
                            }),
                            completion_tokens_details: None,
                        }),
                        ..Default::default()
                    });
                    if prefill.disconnect_at == DisconnectAt::TailError {
                        prefill.pause_at(DisconnectAt::TailError).await;
                        yield Annotated::from_error("late prefill failure");
                    }
                };
                return Ok(ResponseStream::new(Box::pin(frames), ctx.context()));
            }
            RequestPhase::Decode => {
                self.decodes.fetch_add(1, Ordering::SeqCst);
                assert!(input.staged_kv_cleanup);
                let result = input.prefill_result.unwrap();
                assert_eq!(result.disaggregated_params["ctx_request_id"], 7);
                assert_eq!(result.prompt_tokens_details.unwrap().cached_tokens, Some(1));
                assert!(ctx.context().is_killed());
                assert!(self.prefill.staged.swap(false, Ordering::SeqCst));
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
    batch_disconnect(DisconnectAt::DecodeAffinity).await;
}

#[tokio::test]
async fn test_batch_disconnect_before_prefill_eof_releases_staged_kv() {
    batch_disconnect(DisconnectAt::BeforeEof).await;
}

#[tokio::test]
async fn test_batch_disconnect_before_prefill_error_releases_staged_kv() {
    batch_disconnect(DisconnectAt::TailError).await;
}

#[tokio::test]
async fn test_batch_disconnect_with_prefill_response_in_transit_releases_staged_kv() {
    batch_disconnect(DisconnectAt::FirstFrame).await;
}

#[tokio::test]
async fn test_batch_disconnect_during_prefill_dispatch_releases_staged_kv() {
    batch_disconnect(DisconnectAt::Dispatch).await;
}

#[rstest::rstest]
#[case::failed(DisconnectAt::PrefillError)]
#[case::empty(DisconnectAt::Empty)]
#[case::terminal(DisconnectAt::Terminal)]
#[tokio::test]
async fn test_batch_disconnect_before_prefill_transfer_skips_decode(#[case] point: DisconnectAt) {
    batch_disconnect(point).await;
}

async fn batch_disconnect(disconnect_at: DisconnectAt) {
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
    let prefill_stream = Arc::new(Prefill {
        disconnect_at,
        blocked: Notify::new(),
        resume: Notify::new(),
        dropped: CancellationToken::new(),
        staged: AtomicBool::new(false),
    });
    let workers = Arc::new(Workers {
        prefill: prefill_stream.clone(),
        decodes: AtomicUsize::new(0),
        released: Notify::new(),
    });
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
    let holder = if disconnect_at == DisconnectAt::DecodeAffinity {
        Some(affinity.hold_initialization(&session).await)
    } else {
        None
    };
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

    // Keep the producer blocked until the HTTP guard is gone, including the
    // last poll of generate that races the kill.
    let blocked = async {
        if holder.is_some() {
            affinity.wait_for_initializing_waiter().await;
        } else {
            prefill_stream.blocked.notified().await;
        }
    };
    tokio::select! {
        result = request => panic!("request finished before disconnect: {result:?}"),
        result = timeout(limit, blocked) => result.unwrap(),
    }
    request_metrics::assert_cancelled(
        &metrics,
        BATCH_MODEL,
        Endpoint::Completions,
        RequestType::Unary,
    )
    .await;
    assert_eq!(metrics.get_client_disconnect_count(), 1);
    assert_eq!(workers.decodes.load(Ordering::SeqCst), 0);
    assert_eq!(engine.prompts.load(Ordering::SeqCst), 1);
    if !disconnect_at.has_staged_kv() {
        // A worker that did not stage a transfer must never start decode.
        assert!(!prefill_stream.staged.load(Ordering::SeqCst));
        assert!(!prefill_stream.dropped.is_cancelled());
        prefill_stream.resume.notify_one();
        timeout(limit, prefill_stream.dropped.cancelled())
            .await
            .unwrap();
        assert_eq!(workers.decodes.load(Ordering::SeqCst), 0);
    } else {
        assert!(prefill_stream.staged.load(Ordering::SeqCst));
        drop(holder);
        prefill_stream.resume.notify_one();
        timeout(limit, workers.released.notified())
            .await
            .expect("decode never received the staged KV handoff after HTTP cancellation");
        assert_eq!(workers.decodes.load(Ordering::SeqCst), 1);
    }
    assert!(!prefill_stream.staged.load(Ordering::SeqCst));
    assert_eq!(engine.prompts.load(Ordering::SeqCst), 1);
    stop_http_service(token, task).await;
    runtime.shutdown();
}
