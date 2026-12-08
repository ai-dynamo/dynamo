// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_backend_common::testing::mock_context;
use dynamo_backend_common::{
    BackendError, DisaggregationMode, DynamoError, ErrorType, FinishReason, GenerateContext,
    LLMEngine, LLMEngineOutput, PreprocessedRequest,
};
use dynamo_frontend_protocols::worker::preprocessor::{PrefillResult, RoutingHints};
use dynamo_kv_indexer::host::KvStateProtocolVersion;
use dynamo_runtime::component::{Instance, TransportType};
use dynamo_runtime::discovery::{
    DiscoveryInstance, DiscoveryQuery, DiscoverySpec, EventScope, EventSourceQuery,
};
use dynamo_runtime::pipeline::AsyncEngine;
use dynamo_sidecar_testkit::assert::{failure, terminal};
use dynamo_sidecar_testkit::bounded;
use dynamo_sidecar_testkit::control::{
    Controller, Event, OpenAction, Protocol, RequestHandle, RequestPlan, StreamAction, StreamFault,
    StreamPoint,
};
use dynamo_sidecar_testkit::fixtures::{Outputs, collect, request};
use dynamo_state_sync::membership::kv_state_agent::{
    KV_STATE_ATTACHMENT_INTENT_TOPIC_V2, KV_STATE_HOST_TOPIC_V2, KvStateAttachmentIntent,
    KvStateHostAdvertisement,
};
use futures::{StreamExt, poll, stream::BoxStream};
use serde_json::json;

#[allow(dead_code)]
mod support;

#[path = "support/process.rs"]
#[allow(dead_code)]
mod process;

use support::sglang::{self as sglang_fixture, http};
use support::vllm as vllm_fixture;
use support::{
    DiscoveryFixture, FixtureConfig, GenerateOpening, ProcessFixture, Rejection, SidecarFixture,
    WireFixture,
};

fn after_token_responses(count: usize, action: StreamAction) -> RequestPlan {
    RequestPlan {
        stream: Some(StreamFault {
            at: StreamPoint::TokenResponse(count),
            action,
            pause: true,
        }),
        ..Default::default()
    }
}

#[tokio::test]
async fn vllm_worker_attaches_state_agent_and_forwards_lossless_fetch() {
    use dynamo_frontend_protocols::worker::preprocessor::{KvHint, KvHintAction};
    use dynamo_vllm::proto::{KvEventSource, kv_hint_action::PayloadEncoding};

    let env = process::Environment::new().await;
    let control = Controller::default();
    let mut fixture = vllm_fixture::Fixture::start(
        control.clone(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    let owner = "01010101010101010101010101010101:02020202020202020202020202020202/0303030303030303/00000000000000000000000000000000";
    let topic = "b63c8253127ddaf1";
    fixture.set_kv_event_sources(vec![KvEventSource {
        endpoint: "tcp://127.0.0.1:23084".into(),
        transport: "zmq".into(),
        topic: topic.into(),
        data_parallel_rank: Some(0),
        ..Default::default()
    }]);
    let host = Instance {
        namespace: env.namespace.clone(),
        component: "kv_state_agent".into(),
        endpoint: "control".into(),
        instance_id: 1,
        transport: TransportType::Tcp("tcp://127.0.0.1:28001".into()),
        device_type: None,
        request_plane_codec: None,
    };
    let discovery = env.runtime.discovery();
    discovery
        .register(DiscoverySpec::EventSource {
            scope: EventScope::Component {
                namespace: env.namespace.clone(),
                component: host.component.clone(),
            },
            topic: KV_STATE_HOST_TOPIC_V2.into(),
            publisher_id: host.instance_id,
            metadata: serde_json::to_value(KvStateHostAdvertisement {
                protocol_version: KvStateProtocolVersion::V2,
                host_instance: host.clone(),
                control_target: host.clone(),
                max_slots: 1,
            })
            .unwrap(),
        })
        .await
        .unwrap();
    let intents = DiscoveryQuery::EventSources(EventSourceQuery::topic(
        env.namespace.as_str(),
        host.component.as_str(),
        KV_STATE_ATTACHMENT_INTENT_TOPIC_V2,
    ));
    let transfer = json!({"kv_connector_extra_config": {
        "dynamo_state_agent": {"raw_advertise_host": "10.1.2.3", "cache_owner_ids": {"0": owner}},
        "secondary_tiers": [{"type": "kvcr", "router_capabilities": ["router_hint"],
            "secondary_g2_slots": 12, "control_advertise_host": "10.1.2.3", "control_ports": [17771]}]
    }}).to_string();
    let mut worker = env.spawn_with_args::<vllm_fixture::Fixture>(
        &fixture.endpoint(),
        DisaggregationMode::Aggregated,
        5,
        &["--vllm-kv-transfer-config", &transfer],
    );
    let router = env.ready("backend").await;
    let cards = env.cards().await;
    let [card] = cards.as_slice() else {
        panic!("expected one Worker card")
    };
    assert_eq!(
        card.runtime_config.kv_event_source_mode.as_deref(),
        Some("state_agent_v2")
    );
    assert_eq!(card.runtime_config.cache_owner_capacity_blocks, Some(12));
    assert!(
        !card
            .runtime_config
            .runtime_data
            .contains_key("router_hint_source_control_endpoints")
    );
    let published = discovery.list(intents.clone()).await.unwrap();
    let [DiscoveryInstance::EventSource { metadata, .. }] = published.as_slice() else {
        panic!("expected one state-agent attachment intent");
    };
    let intent: KvStateAttachmentIntent = serde_json::from_value(metadata.clone()).unwrap();
    assert_eq!(intent.cache_owner_id.to_string(), owner);
    assert_eq!(intent.target_host, host);
    assert_eq!(intent.raw_topic, topic);
    let endpoint = "tcp://10.1.2.3:17771";
    assert_eq!(
        intent.router_hint_source.unwrap().source_control_endpoint,
        endpoint
    );

    let id = "lossless-fetch";
    let handle = control.request(id, RequestPlan::default());
    let mut request = env.request(id, 3);
    let hash = (1_u64 << 53) + 1;
    let payload = json!({"source_control_endpoint": endpoint, "block_hashes": [hash]});
    request.kv_hint = Some(KvHint::new(
        id,
        vec![KvHintAction {
            action_id: id.into(),
            action_type: "kv.fetch".into(),
            action_version: "1.0".into(),
            payload: serde_json::from_value(payload.clone()).unwrap(),
        }],
    ));
    let stream = bounded("send fetch through Worker", router.generate(request))
        .await
        .unwrap();
    let result = process::outputs(stream).await;
    terminal(result, &handle.tokens(), 4, FinishReason::Length);
    let hints = handle.native_request().unwrap().kv_hints.unwrap();
    let [action] = hints.actions.as_slice() else {
        panic!("expected one native KV hint");
    };
    assert_eq!(action.action_type, "kv.fetch");
    let Some(PayloadEncoding::PayloadJson(json)) = &action.payload_encoding else {
        panic!("expected lossless JSON");
    };
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(json).unwrap(),
        payload
    );

    worker.shutdown().await;
    assert!(discovery.list(intents).await.unwrap().is_empty());
    fixture.shutdown().await;
}

async fn checkpoint_outputs<P: Protocol>(
    stream: &mut BoxStream<'static, Result<LLMEngineOutput, DynamoError>>,
    handle: &RequestHandle<P>,
) -> Outputs {
    bounded("consume native checkpoint prefix", async {
        let mut outputs = Vec::new();
        let mut tokens = Vec::new();
        let mut has_checkpoint = false;
        loop {
            if has_checkpoint {
                let expected = handle.tokens();
                assert!(!expected.is_empty());
                if tokens.len() >= expected.len() {
                    assert_eq!(tokens, expected);
                    return outputs;
                }
            }
            tokio::select! {
                _ = handle.wait(Event::Checkpoint), if !has_checkpoint => {
                    has_checkpoint = true;
                }
                output = stream.next() => {
                    let output = output.expect("stream ended before its checkpoint");
                    let chunk = output.as_ref().expect("checkpoint prefix must succeed");
                    assert!(chunk.finish_reason.is_none());
                    tokens.extend_from_slice(&chunk.token_ids);
                    outputs.push(output);
                }
            }
        }
    })
    .await
}

async fn healthy<F: SidecarFixture>(
    fixture: &F,
    engine: &F::Engine,
    control: &Controller<F::Protocol>,
) {
    let ctx = mock_context();
    let handle = control.request(ctx.id(), RequestPlan::default());
    let outputs = collect(
        engine,
        request("mocker-model", vec![11, 22, 33], 3),
        GenerateContext::new(ctx, None),
    )
    .await;
    terminal(outputs, &handle.tokens(), 3, FinishReason::Length);
    assert_eq!(handle.tokens().len(), 3);
    bounded("healthy remote drop", handle.wait(Event::Dropped)).await;
    fixture.scheduler_idle().await;
}

async fn finish<F: SidecarFixture>(fixture: &mut F, engine: &F::Engine) {
    bounded("sidecar cleanup", engine.cleanup()).await.unwrap();
    fixture.shutdown().await;
}

async fn streaming<F: SidecarFixture>() {
    let control = Controller::<F::Protocol>::default();
    let config = FixtureConfig {
        model: "alternate-mocker".into(),
        connections: 2,
        ..Default::default()
    };
    let mut fixture = F::start(control.clone(), config).await;
    let engine = fixture.engine().await;
    let metadata = engine.start(0).await.unwrap();
    assert_eq!(metadata.model, "alternate-mocker");
    let req = request("request-model", vec![10, 20, 30, 40, 50], 7);
    for plan in [
        RequestPlan::default(),
        RequestPlan {
            stream: Some(StreamFault {
                at: StreamPoint::Terminal,
                action: StreamAction::ReplayFirst,
                pause: false,
            }),
            ..Default::default()
        },
    ] {
        let ctx = mock_context();
        let handle = control.request(ctx.id(), plan);
        let outputs = collect(&engine, req.clone(), GenerateContext::new(ctx, None)).await;
        let native = handle.native_request().expect("native request");
        if let Some(model) = F::native_model(&native) {
            assert_eq!(model, metadata.model);
        }
        let tokens = handle.tokens();
        assert_eq!(
            tokens.len(),
            req.stop_conditions.max_tokens.unwrap() as usize
        );
        terminal(
            outputs,
            &tokens,
            req.token_ids.len() as u32,
            FinishReason::Length,
        );
        bounded("server stream drop", handle.wait(Event::Dropped)).await;
        assert_eq!(handle.reached(Event::Checkpoint), plan.stream.is_some());
        fixture.scheduler_idle().await;
    }
    finish(&mut fixture, &engine).await;
}

async fn failures<F: SidecarFixture>() {
    let control = Controller::<F::Protocol>::default();
    let mut fixture = F::start(control.clone(), FixtureConfig::default()).await;
    let engine = fixture.engine().await;
    engine.start(0).await.unwrap();
    for (plan, kind, is_injected) in [
        (
            RequestPlan {
                open: OpenAction::Fail,
                ..Default::default()
            },
            BackendError::CannotConnect,
            true,
        ),
        (
            after_token_responses(1, StreamAction::Close),
            F::eof_error(),
            false,
        ),
        (
            after_token_responses(1, StreamAction::Fail),
            F::read_error(),
            true,
        ),
    ] {
        let ctx = mock_context();
        let is_open_failure = matches!(plan.open, OpenAction::Fail);
        let handle = control.request(ctx.id(), plan);
        let req = request("mocker-model", vec![11, 22, 33], 6);
        let ctx = GenerateContext::new(ctx, None);
        let outputs = if is_open_failure {
            // The injected open failure is UNAVAILABLE.
            let opening = bounded("failed native opening", engine.generate(req, ctx)).await;
            match F::GENERATE_OPENING {
                GenerateOpening::WaitsForHeaders => vec![Err(opening
                    .err()
                    .expect("native UNAVAILABLE must fail before a response stream opens"))],
                GenerateOpening::OnStreamPoll => {
                    bounded(
                        "failed native opening",
                        opening.unwrap().collect::<Outputs>(),
                    )
                    .await
                }
            }
        } else {
            let mut stream = engine.generate(req, ctx).await.unwrap();
            let mut outputs = checkpoint_outputs(&mut stream, &handle).await;
            handle.release();
            outputs.extend(bounded("failed stream completion", stream.collect::<Outputs>()).await);
            outputs
        };
        let tokens = handle.tokens();
        assert_eq!(tokens.is_empty(), is_open_failure);
        let error = failure(outputs, &tokens, kind);
        if is_injected {
            assert!(error.to_string().contains("injected"));
            assert!(error.to_string().contains("Generate"));
        }
        bounded("failed remote drop", handle.wait(Event::Dropped)).await;
        fixture.scheduler_idle().await;
        healthy(&fixture, &engine, &control).await;
    }
    finish(&mut fixture, &engine).await;
}

async fn cancellation<F: SidecarFixture>() {
    let control = Controller::<F::Protocol>::default();
    let mut fixture = F::start(control.clone(), FixtureConfig::default()).await;
    let engine = fixture.engine().await;
    engine.start(0).await.unwrap();

    let ctx = mock_context();
    let handle = control.request(ctx.id(), RequestPlan::default());
    ctx.stop_generating();
    terminal(
        collect(
            &engine,
            request("mocker-model", vec![11, 22, 33], 3),
            GenerateContext::new(ctx, None),
        )
        .await,
        &[],
        3,
        FinishReason::Cancelled,
    );
    assert!(!handle.reached(Event::Received));
    fixture.scheduler_idle().await;

    {
        let ctx = mock_context();
        let handle = control.request(
            ctx.id(),
            RequestPlan {
                open: OpenAction::Hold,
                ..Default::default()
            },
        );
        let opening = engine.generate(
            request("mocker-model", vec![11, 22, 33], 3),
            GenerateContext::new(ctx.clone(), None),
        );
        tokio::pin!(opening);
        let outputs = match F::GENERATE_OPENING {
            GenerateOpening::WaitsForHeaders => {
                tokio::select! {
                    _ = bounded("pending native headers", handle.wait(Event::Received)) => {}
                    _ = &mut opening => panic!("generate returned before native headers"),
                }
                assert!(poll!(&mut opening).is_pending());
                ctx.stop_generating();
                bounded("cancel pending opening", async {
                    opening.await.unwrap().collect::<Outputs>().await
                })
                .await
            }
            GenerateOpening::OnStreamPoll => {
                let stream = bounded("lazy generation opening", opening).await.unwrap();
                assert!(!handle.reached(Event::Received));
                let outputs = stream.collect::<Outputs>();
                tokio::pin!(outputs);
                tokio::select! {
                    _ = bounded("lazy native opening", handle.wait(Event::Received)) => {}
                    _ = &mut outputs => panic!("generation finished before cancellation"),
                }
                ctx.stop_generating();
                bounded("cancel lazy opening", outputs).await
            }
        };
        terminal(outputs, &[], 3, FinishReason::Cancelled);
        bounded("opening drop", handle.wait(Event::Dropped)).await;
        fixture.scheduler_idle().await;
    }
    read_isolation(&fixture, &engine, &control, Cancellation::Explicit).await;
    healthy(&fixture, &engine, &control).await;
    finish(&mut fixture, &engine).await;
}

#[derive(Clone, Copy)]
enum Cancellation {
    Explicit,
    ConsumerDrop,
}

async fn read_isolation<F: SidecarFixture>(
    fixture: &F,
    engine: &F::Engine,
    control: &Controller<F::Protocol>,
    cancellation: Cancellation,
) {
    let ctx_a = mock_context();
    let handle_a = control.request(ctx_a.id(), after_token_responses(2, StreamAction::Continue));
    let mut stream_a = engine
        .generate(
            request("mocker-model", vec![11, 22, 33], 8),
            GenerateContext::new(ctx_a.clone(), None),
        )
        .await
        .unwrap();
    let mut outputs_a = checkpoint_outputs(&mut stream_a, &handle_a).await;
    let tokens_a = handle_a.tokens();

    let ctx_b = mock_context();
    let handle_b = control.request(ctx_b.id(), after_token_responses(1, StreamAction::Continue));
    let mut stream_b = engine
        .generate(
            request("mocker-model", vec![90, 80, 70, 60, 50], 5),
            GenerateContext::new(ctx_b, None),
        )
        .await
        .unwrap();
    let mut outputs_b = checkpoint_outputs(&mut stream_b, &handle_b).await;
    let tokens_b = handle_b.tokens();
    assert!(poll!(stream_a.next()).is_pending());
    assert!(poll!(stream_b.next()).is_pending());

    match cancellation {
        Cancellation::ConsumerDrop => drop(stream_a),
        Cancellation::Explicit => {
            ctx_a.stop_generating();
            outputs_a
                .extend(bounded("request A cancellation", stream_a.collect::<Outputs>()).await);
            terminal(outputs_a, &tokens_a, 3, FinishReason::Cancelled);
        }
    }
    bounded("request A drop", handle_a.wait(Event::Dropped)).await;
    assert_eq!(handle_a.tokens(), tokens_a);
    assert!(!handle_b.reached(Event::Dropped));
    assert_eq!(handle_b.tokens(), tokens_b);
    assert!(poll!(stream_b.next()).is_pending());
    handle_b.release();
    outputs_b.extend(bounded("request B completion", stream_b.collect::<Outputs>()).await);
    assert_eq!(handle_b.tokens().len(), 5);
    terminal(outputs_b, &handle_b.tokens(), 5, FinishReason::Length);
    bounded("request B drop", handle_b.wait(Event::Dropped)).await;
    fixture.scheduler_idle().await;
}

async fn cleanup<F: SidecarFixture>() {
    let control = Controller::<F::Protocol>::default();
    let mut fixture = F::start(control.clone(), FixtureConfig::default()).await;
    {
        let engine = fixture.engine().await;
        let ctx = mock_context();
        let handle = control.request(ctx.id(), RequestPlan::default());
        failure(
            collect(
                &engine,
                request("mocker-model", vec![11, 22, 33], 3),
                GenerateContext::new(ctx, None),
            )
            .await,
            &[],
            BackendError::EngineShutdown,
        );
        engine.cleanup().await.unwrap();
        engine.cleanup().await.unwrap();
        assert!(!handle.reached(Event::Received));
        fixture.scheduler_idle().await;
    }
    let engine = fixture.engine().await;
    engine.start(0).await.unwrap();
    let ctx = mock_context();
    let handle = control.request(ctx.id(), after_token_responses(1, StreamAction::Continue));
    let mut stream = engine
        .generate(
            request("mocker-model", vec![11, 22, 33], 6),
            GenerateContext::new(ctx, None),
        )
        .await
        .unwrap();
    let mut outputs = checkpoint_outputs(&mut stream, &handle).await;
    assert!(poll!(stream.next()).is_pending());
    engine.cleanup().await.unwrap();
    engine.cleanup().await.unwrap();
    outputs.extend(bounded("cleanup cancellation", stream.collect::<Outputs>()).await);
    terminal(outputs, &handle.tokens(), 3, FinishReason::Cancelled);
    bounded("cleanup remote drop", handle.wait(Event::Dropped)).await;

    let ctx = mock_context();
    let unsubmitted = control.request(ctx.id(), RequestPlan::default());
    terminal(
        collect(
            &engine,
            request("mocker-model", vec![11, 22, 33], 3),
            GenerateContext::new(ctx, None),
        )
        .await,
        &[],
        3,
        FinishReason::Cancelled,
    );
    assert!(!unsubmitted.reached(Event::Received));
    fixture.scheduler_idle().await;
    let recovered = fixture.engine().await;
    recovered.start(0).await.unwrap();
    healthy(&fixture, &recovered, &control).await;
    finish(&mut fixture, &recovered).await;
}

async fn active_work<F: WireFixture>(cancellation: Cancellation) {
    let control = Controller::<F::Protocol>::default();
    let mut fixture = F::start(
        control.clone(),
        FixtureConfig {
            speedup_ratio: 0.1,
            connections: 2,
            ..Default::default()
        },
    )
    .await;
    let engine = fixture.engine().await;
    engine.start(0).await.unwrap();
    let ctx = mock_context();
    let handle = control.request(ctx.id(), after_token_responses(1, StreamAction::Continue));
    let mut stream = engine
        .generate(
            request("mocker-model", vec![11, 22, 33], 10_000),
            GenerateContext::new(ctx.clone(), None),
        )
        .await
        .unwrap();
    let mut outputs = checkpoint_outputs(&mut stream, &handle).await;
    let tokens = handle.tokens();
    fixture.scheduler_active().await;
    if matches!(cancellation, Cancellation::Explicit) {
        ctx.stop_generating();
        outputs.extend(
            bounded(
                "active cancellation terminal",
                stream.by_ref().collect::<Outputs>(),
            )
            .await,
        );
        terminal(outputs, &tokens, 3, FinishReason::Cancelled);
    }
    drop(stream);
    bounded("active request remote drop", handle.wait(Event::Dropped)).await;
    assert_eq!(handle.tokens(), tokens);
    fixture.scheduler_idle().await;
    healthy(&fixture, &engine, &control).await;
    if matches!(cancellation, Cancellation::ConsumerDrop) {
        read_isolation(&fixture, &engine, &control, Cancellation::ConsumerDrop).await;
        healthy(&fixture, &engine, &control).await;
    }
    finish(&mut fixture, &engine).await;
}

async fn teardown_with_live_clients<F: WireFixture>() -> (Outputs, Vec<u32>) {
    let control = Controller::<F::Protocol>::default();
    let mut fixture = F::start(
        control.clone(),
        FixtureConfig {
            speedup_ratio: 0.1,
            ..Default::default()
        },
    )
    .await;
    let engine = fixture.engine().await;
    engine.start(0).await.unwrap();
    let ctx = mock_context();
    let handle = control.request(ctx.id(), after_token_responses(1, StreamAction::Continue));
    let mut stream = engine
        .generate(
            request("mocker-model", vec![11, 22, 33], 10_000),
            GenerateContext::new(ctx, None),
        )
        .await
        .unwrap();
    let mut outputs = checkpoint_outputs(&mut stream, &handle).await;
    fixture.scheduler_active().await;
    fixture.shutdown().await;
    bounded("owned RPC handler terminated", handle.wait(Event::Dropped)).await;
    fixture.scheduler_idle().await;
    outputs.extend(
        bounded(
            "client observes server termination",
            stream.collect::<Outputs>(),
        )
        .await,
    );
    engine.cleanup().await.unwrap();
    (outputs, handle.tokens())
}

#[tokio::test]
async fn sglang_shutdown_releases_pending_health_check() {
    use dynamo_sglang::proto::{HealthCheckRequest, sglang_service_client::SglangServiceClient};

    let mut fixture =
        support::sglang::Fixture::start(Controller::default(), FixtureConfig::default()).await;
    fixture.set_health(None);
    let mut client = bounded(
        "connect health client",
        SglangServiceClient::connect(fixture.endpoint()),
    )
    .await
    .unwrap();
    let health = client.health_check(HealthCheckRequest {});
    tokio::pin!(health);
    tokio::select! {
        result = &mut health => panic!("health check completed before shutdown: {result:?}"),
        _ = fixture.health_check_received() => {},
    }
    fixture.shutdown().await;
    assert!(
        bounded("pending health check terminated", health)
            .await
            .is_err()
    );
}

macro_rules! enroll_baseline {
    ($backend:ident, $fixture:ty) => {
        mod $backend {
            use super::*;

            #[tokio::test]
            async fn stream_tokens_terminal_and_usage() {
                bounded("streaming conformance", streaming::<$fixture>()).await;
            }

            #[tokio::test]
            async fn open_failure_early_eof_and_read_failure() {
                bounded("failure conformance", failures::<$fixture>()).await;
            }

            #[tokio::test]
            async fn cancellation_before_open_during_open_and_during_read() {
                bounded("cancellation conformance", cancellation::<$fixture>()).await;
            }

            #[tokio::test]
            async fn cleanup_before_start_during_read_and_after_shutdown() {
                bounded("cleanup conformance", cleanup::<$fixture>()).await;
            }

            #[tokio::test]
            async fn explicit_cancel_releases_active_scheduler_work() {
                bounded(
                    "active cancellation and recovery",
                    active_work::<$fixture>(Cancellation::Explicit),
                )
                .await;
            }

            #[tokio::test]
            async fn consumer_drop_releases_active_scheduler_work() {
                bounded(
                    "consumer drop and recovery",
                    active_work::<$fixture>(Cancellation::ConsumerDrop),
                )
                .await;
            }

            #[tokio::test]
            async fn request_fields_logprobs_and_usage() {
                bounded("request fields and responses", request_fields::<$fixture>()).await;
            }
        }
    };
}

enroll_baseline!(vllm, support::vllm::Fixture);
enroll_baseline!(sglang, support::sglang::Fixture);
enroll_baseline!(trtllm, support::trtllm::Fixture);
enroll_baseline!(lpx, support::lpx::Fixture);

#[tokio::test]
async fn vllm_teardown_terminates_handlers_with_clients_alive() {
    let (outputs, tokens) = bounded(
        "server teardown with live clients",
        teardown_with_live_clients::<vllm_fixture::Fixture>(),
    )
    .await;
    let error = failure(outputs, &tokens, BackendError::Disconnected);
    assert!(error.to_string().contains("GenerateStream"));
}

async fn request_fields<F: ProcessFixture>() {
    let control = Controller::<F::Protocol>::default();
    let mut fixture = F::start(control.clone(), FixtureConfig::default()).await;
    let engine = fixture.engine().await;
    engine.start(0).await.unwrap();
    let mut req = request("mocker-model", vec![10, 20, 30, 40, 50], 7);
    F::configure_request(&mut req);
    let ctx = mock_context();
    let handle = control.request(ctx.id(), RequestPlan::default());
    let outputs = collect(&engine, req.clone(), GenerateContext::new(ctx, None)).await;
    F::assert_stream(&handle, &req, &outputs);
    terminal(
        outputs,
        &handle.tokens(),
        req.token_ids.len() as u32,
        FinishReason::Length,
    );
    bounded("wire fields remote drop", handle.wait(Event::Dropped)).await;
    fixture.scheduler_idle().await;
    finish(&mut fixture, &engine).await;
}

async fn native_rejection<F: WireFixture>(max_tokens: u32) -> DynamoError {
    let control = Controller::<F::Protocol>::default();
    let mut fixture = F::start(control.clone(), FixtureConfig::default()).await;
    let engine = fixture.engine().await;
    engine.start(0).await.unwrap();
    let ctx = mock_context();
    let handle = control.request(ctx.id(), RequestPlan::default());
    let opening = engine
        .generate(
            request("mocker-model", vec![1, 2, 3], max_tokens),
            GenerateContext::new(ctx, None),
        )
        .await;
    let outputs = match (F::GENERATE_OPENING, F::REJECTION) {
        (GenerateOpening::WaitsForHeaders, Rejection::Returned) => vec![Err(opening
            .err()
            .expect("native rejection must fail before a response stream opens"))],
        (GenerateOpening::OnStreamPoll, _)
        | (GenerateOpening::WaitsForHeaders, Rejection::FirstStreamItem) => {
            bounded("native rejection", opening.unwrap().collect::<Outputs>()).await
        }
    };
    let error = failure(outputs, &[], BackendError::InvalidArgument);
    bounded("rejected request drop", handle.wait(Event::Dropped)).await;
    fixture.scheduler_idle().await;
    healthy(&fixture, &engine, &control).await;
    finish(&mut fixture, &engine).await;
    error
}

#[tokio::test]
async fn vllm_native_rejection_recovers_on_same_engine() {
    let error = bounded(
        "native rejection and recovery",
        native_rejection::<vllm_fixture::Fixture>(1_000_001),
    )
    .await;
    assert!(error.to_string().contains("GenerateStream"));
    assert!(
        error
            .to_string()
            .contains("max_new_tokens must not exceed 1000000")
    );
}

#[tokio::test]
async fn sglang_native_rejection_recovers_on_same_engine() {
    let error = bounded(
        "native rejection and recovery",
        native_rejection::<support::sglang::Fixture>(32_769),
    )
    .await;
    let message = error.to_string();
    assert!(message.contains("Generate"), "{message}");
    assert!(
        message.contains("maximum context length of 32768 tokens"),
        "{message}"
    );
    assert!(message.contains("(code 400)"), "{message}");
}

/// Another worker would refuse the request the same way, so the sidecar
/// delivers the refusal in the stream rather than as a migratable error.
#[tokio::test]
async fn lpx_native_rejection_is_the_first_stream_item() {
    let error = bounded(
        "native rejection and recovery",
        native_rejection::<support::lpx::Fixture>(1_000_001),
    )
    .await;
    assert!(error.to_string().contains("Generate"));
    assert!(
        error
            .to_string()
            .contains("max_tokens 1000001 exceeds the Mocker limit of 1000000")
    );
}

#[tokio::test]
async fn sglang_teardown_terminates_handlers_with_clients_alive() {
    let (outputs, tokens) = bounded(
        "server teardown with live clients",
        teardown_with_live_clients::<support::sglang::Fixture>(),
    )
    .await;
    let error = failure(outputs, &tokens, BackendError::Disconnected);
    assert!(error.to_string().contains("Generate"));
}

#[tokio::test]
async fn lpx_teardown_terminates_handlers_with_clients_alive() {
    let (outputs, tokens) = bounded(
        "server teardown with live clients",
        teardown_with_live_clients::<support::lpx::Fixture>(),
    )
    .await;
    let error = failure(outputs, &tokens, BackendError::Disconnected);
    assert!(error.to_string().contains("Generate"));
}

#[tokio::test]
async fn vllm_malformed_terminal_fails_then_recovers() {
    bounded("malformed terminal and recovery", async {
        use dynamo_vllm::proto as pb;
        let control = Controller::<vllm_fixture::Adapter>::default();
        let mut fixture =
            vllm_fixture::Fixture::start(control.clone(), FixtureConfig::default()).await;
        let engine = fixture.engine().await;
        engine.start(0).await.unwrap();
        let ctx = mock_context();
        let handle = control.request(ctx.id(), RequestPlan::default());
        fixture.respond(
            ctx.id(),
            vec![
                pb::GenerateResponse {
                    outputs: Some(pb::SequenceOutput {
                        token_ids: vec![101],
                        num_tokens: 1,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                pb::GenerateResponse {
                    outputs: Some(pb::SequenceOutput {
                        finish_info: Some(pb::FinishInfo {
                            num_output_tokens: 1,
                            finish_reason: 999,
                            ..Default::default()
                        }),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            ],
        );
        let error = failure(
            collect(
                &engine,
                request("mocker-model", vec![1, 2, 3], 3),
                GenerateContext::new(ctx, None),
            )
            .await,
            &[101],
            BackendError::Unknown,
        );
        assert!(error.to_string().contains("unknown finish reason 999"));
        bounded("malformed RPC released", handle.wait(Event::Dropped)).await;
        healthy(&fixture, &engine, &control).await;
        engine.cleanup().await.unwrap();
        fixture.shutdown().await;
    })
    .await;
}

/// vLLM reporting NOT_SERVING after startup resolves `engine_lost`; the
/// process test covers a dropped connection.
#[tokio::test]
async fn vllm_engine_lost_on_not_serving() {
    let mut fixture =
        vllm_fixture::Fixture::start(Controller::default(), FixtureConfig::default()).await;
    let engine = fixture.engine().await;
    engine.start(0).await.unwrap();
    let lost = engine.engine_lost();
    tokio::pin!(lost);
    tokio::time::timeout(std::time::Duration::from_millis(300), &mut lost)
        .await
        .expect_err("a SERVING engine is not lost");
    fixture.set_overall_serving(false).await;
    let error = bounded("engine lost on NOT_SERVING", lost).await;
    assert_eq!(
        error.error_type(),
        ErrorType::Backend(BackendError::EngineShutdown)
    );
    assert!(error.to_string().contains("vLLM engine lost"), "{error}");
    finish(&mut fixture, &engine).await;
}

#[tokio::test]
async fn sglang_malformed_terminal_fails_then_recovers() {
    bounded("malformed terminal and recovery", async {
        use sglang_fixture::token_frame;
        let control = Controller::<support::sglang::Adapter>::default();
        let mut fixture =
            support::sglang::Fixture::start(control.clone(), FixtureConfig::default()).await;
        let engine = fixture.engine().await;
        engine.start(0).await.unwrap();
        let ctx = mock_context();
        let handle = control.request(ctx.id(), RequestPlan::default());
        let mut terminal = token_frame(&[], None);
        if let Some(dynamo_sglang::proto::generate_stream_item::Item::Frame(frame)) =
            terminal.item.as_mut()
        {
            frame.meta_info.as_mut().unwrap().finish_reason =
                Some(dynamo_sglang::proto::FinishReason { kind: None });
        }
        fixture.respond(ctx.id(), vec![token_frame(&[101], None), terminal]);
        let error = failure(
            collect(
                &engine,
                request("mocker-model", vec![1, 2, 3], 3),
                GenerateContext::new(ctx, None),
            )
            .await,
            &[101],
            BackendError::Unknown,
        );
        assert!(
            error
                .to_string()
                .contains("finish_reason is missing a type")
        );
        bounded("malformed RPC released", handle.wait(Event::Dropped)).await;
        healthy(&fixture, &engine, &control).await;
        finish(&mut fixture, &engine).await;
    })
    .await;
}

// An abort the request did not ask for ends its stream with SGLang's 499
// item; Abort reports that it matched the running generation.
#[tokio::test]
async fn sglang_abort_rpc_reports_499_and_match_flag() {
    bounded("Abort RPC", async {
        let control = Controller::<sglang_fixture::Adapter>::default();
        let mut fixture = sglang_fixture::Fixture::start(
            control.clone(),
            FixtureConfig {
                speedup_ratio: 0.1,
                ..Default::default()
            },
        )
        .await;
        let engine = fixture.engine().await;
        engine.start(0).await.unwrap();
        let ctx = mock_context();
        let id = ctx.id().to_string();
        let handle = control.request(&id, after_token_responses(1, StreamAction::Continue));
        let mut stream = engine
            .generate(
                request("mocker-model", vec![11, 22, 33], 10_000),
                GenerateContext::new(ctx.clone(), None),
            )
            .await
            .unwrap();
        let mut outputs = checkpoint_outputs(&mut stream, &handle).await;
        fixture.scheduler_active().await;
        engine.abort(ctx.clone()).await;
        fixture.wait_aborts(1).await;
        let rid = sglang_fixture::rid(&handle.native_request().unwrap()).to_string();
        assert_eq!(fixture.aborts(), [(rid, true)]);
        handle.release();
        outputs.extend(bounded("aborted stream", stream.collect::<Outputs>()).await);
        let error = failure(outputs, &handle.tokens(), BackendError::Cancelled);
        assert!(error.to_string().contains("(code 499)"), "{error}");
        bounded("aborted RPC released", handle.wait(Event::Dropped)).await;
        fixture.scheduler_idle().await;

        // A finished request is not running, so there is nothing to abort.
        engine.abort(ctx).await;
        assert_eq!(fixture.aborts().len(), 1);
        healthy(&fixture, &engine, &control).await;
        finish(&mut fixture, &engine).await;
    })
    .await;
}

// A cancelled request's stream can end before the framework's abort runs,
// which then still reaches that dispatch while the stream exists.
#[tokio::test]
async fn sglang_abort_after_cancelled_stream_ends_reaches_its_dispatch() {
    bounded("abort after cancelled stream", async {
        let control = Controller::<sglang_fixture::Adapter>::default();
        let mut fixture = sglang_fixture::Fixture::start(
            control.clone(),
            FixtureConfig {
                speedup_ratio: 0.1,
                ..Default::default()
            },
        )
        .await;
        let engine = fixture.engine().await;
        engine.start(0).await.unwrap();
        let ctx = mock_context();
        let handle = control.request(ctx.id(), after_token_responses(1, StreamAction::Continue));
        let mut stream = engine
            .generate(
                request("mocker-model", vec![11, 22, 33], 10_000),
                GenerateContext::new(ctx.clone(), None),
            )
            .await
            .unwrap();
        let mut outputs = checkpoint_outputs(&mut stream, &handle).await;
        ctx.stop_generating();
        outputs.extend(bounded("cancelled stream", stream.by_ref().collect::<Outputs>()).await);
        terminal(outputs, &handle.tokens(), 3, FinishReason::Cancelled);
        engine.abort(ctx.clone()).await;
        fixture.wait_aborts(1).await;
        let rid = sglang_fixture::rid(&handle.native_request().unwrap()).to_string();
        assert_eq!(fixture.aborts()[0].0, rid);
        drop(stream);
        engine.abort(ctx).await;
        assert_eq!(fixture.aborts().len(), 1);
        bounded("cancelled RPC released", handle.wait(Event::Dropped)).await;
        fixture.scheduler_idle().await;
        healthy(&fixture, &engine, &control).await;
        finish(&mut fixture, &engine).await;
    })
    .await;
}

// A request runs on one listener, and its abort goes only there, by the rid
// of that dispatch, for gRPC and native /generate alike.
#[tokio::test]
async fn sglang_node_sidecar_aborts_on_the_owning_listener() {
    bounded("node abort", async {
        let control = Controller::<sglang_fixture::Adapter>::default();
        let http_control = Controller::<http::Adapter>::default();
        let mut node = sglang_fixture::Fixture::start_node(
            control.clone(),
            FixtureConfig {
                speedup_ratio: 0.1,
                ..Default::default()
            },
            sglang_fixture::NodeConfig::listeners(2),
        )
        .await;
        for listener in &mut node {
            listener.serve_http(http_control.clone()).await;
        }
        let engine = start_http_engine(&node[0]).await;
        let ctx = mock_context();
        let id = ctx.id().to_string();
        let handle = control.request(&id, after_token_responses(1, StreamAction::Continue));
        let mut req = request("mocker-model", vec![11, 22, 33], 10_000);
        req.routing = Some(RoutingHints {
            dp_rank: Some(1),
            ..Default::default()
        });
        let mut stream = engine
            .generate(req, GenerateContext::new(ctx.clone(), None))
            .await
            .unwrap();
        let mut outputs = checkpoint_outputs(&mut stream, &handle).await;
        engine.abort(ctx).await;
        node[1].wait_aborts(1).await;
        let rid = sglang_fixture::rid(&handle.native_request().unwrap()).to_string();
        assert_eq!(node[1].aborts(), [(rid, true)]);
        assert!(node[0].aborts().is_empty());
        handle.release();
        outputs.extend(bounded("aborted stream", stream.collect::<Outputs>()).await);
        let error = failure(outputs, &handle.tokens(), BackendError::Cancelled);
        assert!(error.to_string().contains("(code 499)"), "{error}");
        bounded("aborted RPC released", handle.wait(Event::Dropped)).await;

        // Native /generate: a dropped request is aborted through its
        // listener's Abort RPC only.
        let ctx = mock_context();
        let target =
            http_control.request(ctx.id(), after_token_responses(1, StreamAction::Continue));
        let mut req = http_request();
        req.routing = Some(RoutingHints {
            dp_rank: Some(1),
            ..Default::default()
        });
        let mut stream = engine
            .generate(req, GenerateContext::new(ctx.clone(), None))
            .await
            .unwrap();
        http_checkpoint(&mut stream, &target).await;
        let native_id = target.native_request().unwrap()["rid"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(http::logical_request_id(&native_id), ctx.id());
        drop(stream);
        node[1].http().wait_aborted(&native_id).await;
        bounded("HTTP target released", target.wait(Event::Dropped)).await;
        assert!(node[1].http().aborted_requests().contains(&native_id));
        assert!(node[0].aborts().is_empty());
        for listener in &node {
            listener.scheduler_idle().await;
        }
        bounded("sidecar cleanup", engine.cleanup()).await.unwrap();
        for listener in &mut node {
            listener.shutdown().await;
        }
    })
    .await;
}

#[tokio::test]
async fn trtllm_teardown_terminates_handlers_with_clients_alive() {
    let (outputs, tokens) = bounded(
        "server teardown with live clients",
        teardown_with_live_clients::<support::trtllm::Fixture>(),
    )
    .await;
    let error = failure(outputs, &tokens, BackendError::Disconnected);
    assert!(error.to_string().contains("Generate"));
}

#[tokio::test]
async fn trtllm_native_rejection_recovers_on_same_engine() {
    let error = bounded(
        "native rejection and recovery",
        native_rejection::<support::trtllm::Fixture>(1_000_001),
    )
    .await;
    assert!(
        error
            .to_string()
            .contains("exceeds the Mocker limit of 1000000"),
        "{error}"
    );
}

#[tokio::test]
async fn trtllm_malformed_terminal_fails_then_recovers() {
    bounded("malformed terminal and recovery", async {
        use dynamo_trtllm::proto as pb;
        let control = Controller::<support::trtllm::Adapter>::default();
        let mut fixture =
            support::trtllm::Fixture::start(control.clone(), FixtureConfig::default()).await;
        let engine = fixture.engine().await;
        engine.start(0).await.unwrap();
        let ctx = mock_context();
        let handle = control.request(ctx.id(), RequestPlan::default());
        fixture.respond(
            ctx.id(),
            vec![
                pb::GenerateResponse {
                    event: Some(pb::generate_response::Event::Token(pb::TokenOutput {
                        output_index: Some(0),
                        tokens: vec![pb::TokenInfo {
                            token_id: 101,
                            ..Default::default()
                        }],
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                pb::GenerateResponse {
                    event: Some(pb::generate_response::Event::Finished(
                        pb::GenerationFinished {
                            output_index: Some(0),
                            reason: pb::FinishReason::Unspecified as i32,
                            ..Default::default()
                        },
                    )),
                    ..Default::default()
                },
            ],
        );
        let error = failure(
            collect(
                &engine,
                request("mocker-model", vec![1, 2, 3], 3),
                GenerateContext::new(ctx, None),
            )
            .await,
            &[101],
            BackendError::Unknown,
        );
        assert!(error.to_string().contains("unspecified finish reason"));
        bounded("malformed RPC released", handle.wait(Event::Dropped)).await;
        healthy(&fixture, &engine, &control).await;
        finish(&mut fixture, &engine).await;
    })
    .await;
}

/// TensorRT-LLM reporting `liveness` NOT_SERVING after startup resolves
/// `engine_lost`; the process test covers a dropped connection.
#[tokio::test]
async fn trtllm_engine_lost_on_liveness_not_serving() {
    let mut fixture =
        support::trtllm::Fixture::start(Controller::default(), FixtureConfig::default()).await;
    let engine = fixture.engine().await;
    engine.start(0).await.unwrap();
    let lost = engine.engine_lost();
    tokio::pin!(lost);
    tokio::time::timeout(std::time::Duration::from_millis(300), &mut lost)
        .await
        .expect_err("a SERVING engine is not lost");
    fixture.set_liveness_serving(false).await;
    let error = bounded("engine lost on liveness NOT_SERVING", lost).await;
    assert_eq!(
        error.error_type(),
        dynamo_backend_common::ErrorType::Backend(BackendError::EngineShutdown)
    );
    assert!(
        error
            .to_string()
            .contains("TensorRT-LLM engine lost: liveness reported NOT_SERVING"),
        "{error}"
    );
    finish(&mut fixture, &engine).await;
}

fn http_request() -> PreprocessedRequest {
    let mut req = request("mocker-model", vec![11, 22, 33], 2);
    req.extra_args = Some(json!({"sglang_tito": {"sampling_params": {"max_new_tokens": 2}}}));
    req
}

fn assert_http_completed(outputs: Outputs, request_id: &str) {
    let outputs = outputs.into_iter().collect::<Result<Vec<_>, _>>().unwrap();
    assert_eq!(outputs.len(), 2);
    assert!(outputs[0].finish_reason.is_none());
    assert_eq!(outputs[1].finish_reason, Some(FinishReason::Length));
    let native_id = outputs[0].engine_data.as_ref().unwrap()["sglang_response"]["meta_info"]["id"]
        .as_str()
        .unwrap();
    assert_eq!(http::logical_request_id(native_id), request_id);
    for (output, expected) in outputs.iter().zip(http::responses(native_id)) {
        assert_eq!(
            output.engine_data,
            Some(Box::new(json!({"sglang_response": expected})))
        );
    }
}

async fn http_checkpoint(
    stream: &mut BoxStream<'static, Result<LLMEngineOutput, DynamoError>>,
    handle: &RequestHandle<http::Adapter>,
) -> Outputs {
    let first = bounded("HTTP first response", stream.next()).await.unwrap();
    assert!(first.as_ref().unwrap().finish_reason.is_none());
    bounded("HTTP checkpoint", handle.wait(Event::Checkpoint)).await;
    assert!(poll!(stream.next()).is_pending());
    vec![first]
}

// Native /generate readiness never fails startup: with an HTTP endpoint that
// never becomes ready, the worker warns, stays on gRPC and does not publish
// `sglang_generate`, and a native request fails. A multinode engine still
// publishes its worker group, whose lookup must not find the startup deadline
// already spent by the readiness wait.
#[tokio::test]
async fn sglang_inventory_preserves_legacy_event_sources_for_direct_mode() {
    use dynamo_sglang::proto::KvEventSource as NativeKvEventSource;

    let fixture =
        sglang_fixture::Fixture::start(Controller::default(), FixtureConfig::default()).await;
    fixture.override_discovery(
        None,
        vec![Box::new(|info| {
            let deployment = info.deployment_info.as_mut().unwrap();
            deployment.enable_hierarchical_cache = true;
            deployment.page_size = Some(64);
            deployment.kv_event_sources = vec![NativeKvEventSource {
                dp_rank: 0,
                block_size: 64,
                endpoint: "tcp://worker:23081".into(),
                topic: "legacy".into(),
            }];
            info.internal_states = vec![json!({
                "kv_hint_sources": [{"dp_rank":0,"source_control_endpoint":"tcp://worker:24100",
                    "capabilities":["router_hint","kvcr_inventory"],
                    "cache_owner_id":"01010101010101010101010101010101:02020202020202020202020202020202/0303030303030303/00000000000000000000000000000000"}],
                "kv_event_sources": [{"dp_rank":0,"endpoint":"tcp://worker:23080",
                    "block_size":64,"topic":"inventory","format":"dynamo"}],
            }).to_string()];
        })],
    );
    let engine = fixture.engine().await;
    engine.start(0).await.unwrap();
    assert_eq!(engine.inventory_sources().await.unwrap().len(), 1);
    let events = engine.kv_event_sources().await.unwrap();
    assert!(
        matches!(events.as_slice(), [dynamo_backend_common::KvEventSource::Zmq { topic, .. }] if topic == "legacy")
    );
    engine.cleanup().await.unwrap();
}

#[tokio::test]
async fn sglang_native_http_unready_degrades_to_grpc() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    bounded("unready native HTTP", async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let unready = tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                tokio::spawn(async move {
                    let mut request = [0_u8; 1024];
                    let _ = socket.read(&mut request).await;
                    let _ = socket
                        .write_all(
                            b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        )
                        .await;
                });
            }
        });
        let control = Controller::<sglang_fixture::Adapter>::default();
        let mut fixture =
            sglang_fixture::Fixture::start(control.clone(), FixtureConfig::default()).await;
        fixture.set_http_port(port);
        fixture.override_discovery(
            None,
            vec![Box::new(move |info| {
                let deployment = info.deployment_info.as_mut().unwrap();
                deployment.nnodes = 2;
                deployment.dist_init_addr = Some("127.0.0.1:29500".into());
            })],
        );
        let argv = vec![
            "dynamo-sglang-sidecar".to_string(),
            "--grpc-endpoint".to_string(),
            fixture.endpoint(),
            "--grpc-retry-interval-secs".to_string(),
            "1".to_string(),
            // The readiness wait spends what is left of it.
            "--grpc-startup-deadline-secs".to_string(),
            "3".to_string(),
        ];
        let args = <dynamo_sglang_sidecar::args::Args as clap::Parser>::try_parse_from(argv);
        let (engine, _) = dynamo_sglang::SglangEngine::connect(args.unwrap().engine_options())
            .await
            .unwrap();
        let config = engine.start(0).await.unwrap();
        assert!(!config.runtime_data.contains_key("sglang_generate"));
        assert_eq!(
            config.runtime_data.get("sglang_worker_group_id"),
            Some(&json!("dist_init:tcp://127.0.0.1:29500"))
        );

        healthy(&fixture, &engine, &control).await;
        let error = engine
            .generate(http_request(), GenerateContext::new(mock_context(), None))
            .await
            .err()
            .expect("a native request must fail without a ready HTTP endpoint");
        assert_eq!(
            error.error_type(),
            dynamo_backend_common::ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(
            error
                .to_string()
                .contains("native SGLang Generate is unavailable"),
            "{error}"
        );
        unready.abort();
        finish(&mut fixture, &engine).await;
    })
    .await;
}

async fn start_http_engine(fixture: &sglang_fixture::Fixture) -> dynamo_sglang::SglangEngine {
    let engine = fixture.engine().await;
    let config = engine.start(0).await.unwrap();
    assert_eq!(
        config.runtime_data.get("sglang_generate"),
        Some(&json!(true))
    );
    engine
}

#[tokio::test]
async fn sglang_http_cancellation_and_drop_abort_only_the_target() {
    bounded("HTTP cancellation phases and recovery", async {
        let control = Controller::<http::Adapter>::default();
        let mut fixture =
            sglang_fixture::Fixture::start_http(control.clone(), FixtureConfig::default()).await;
        let http = fixture.http();
        let engine = start_http_engine(&fixture).await;
        let mut aborted = Vec::new();
        for is_before_headers in [true, false] {
            for cancellation in [Cancellation::Explicit, Cancellation::ConsumerDrop] {
                let ctx = mock_context();
                let target = control.request(
                    ctx.id(),
                    if is_before_headers {
                        RequestPlan {
                            open: OpenAction::Hold,
                            ..Default::default()
                        }
                    } else {
                        after_token_responses(1, StreamAction::Continue)
                    },
                );
                let mut stream = engine
                    .generate(http_request(), GenerateContext::new(ctx.clone(), None))
                    .await
                    .unwrap();
                let mut outputs = if is_before_headers {
                    tokio::select! {
                        _ = target.wait(Event::Received) => {},
                        output = stream.next() => panic!("response arrived before headers: {output:?}"),
                    }
                    assert!(poll!(stream.next()).is_pending());
                    Vec::new()
                } else {
                    http_checkpoint(&mut stream, &target).await
                };
                let native_id = target.native_request().unwrap()["rid"].as_str().unwrap().to_string();
                assert_eq!(http::logical_request_id(&native_id), ctx.id());
                let tokens = target.tokens();
                let survivor_ctx = mock_context();
                let survivor_id = survivor_ctx.id().to_string();
                let survivor = control.request(
                    &survivor_id,
                    after_token_responses(1, StreamAction::Continue),
                );
                let mut survivor_stream = engine
                    .generate(http_request(), GenerateContext::new(survivor_ctx, None))
                    .await
                    .unwrap();
                let mut survivor_outputs = http_checkpoint(&mut survivor_stream, &survivor).await;

                if matches!(cancellation, Cancellation::Explicit) {
                    ctx.stop_generating();
                    outputs.push(bounded("HTTP cancelled response", stream.next()).await.unwrap());
                    failure(outputs, &tokens, BackendError::Cancelled);
                }
                drop(stream);
                http.wait_aborted(&native_id).await;
                bounded("HTTP target transport released", target.wait(Event::Dropped)).await;
                aborted.push(native_id.clone());
                assert_eq!(http.aborted_requests(), aborted);
                assert_eq!(target.tokens(), tokens);
                assert!(!survivor.reached(Event::Dropped));
                assert!(poll!(survivor_stream.next()).is_pending());
                survivor.release();
                survivor_outputs.extend(survivor_stream.collect::<Outputs>().await);
                assert_http_completed(survivor_outputs, &survivor_id);
                bounded("HTTP survivor released", survivor.wait(Event::Dropped)).await;

                let ctx = mock_context();
                let id = ctx.id().to_string();
                assert_http_completed(
                    collect(&engine, http_request(), GenerateContext::new(ctx, None)).await,
                    &id,
                );
                assert_eq!(http.aborted_requests(), aborted);
            }
        }
        finish(&mut fixture, &engine).await;
    })
    .await;
}

// Regression: the gate's false/zero values and exact forbidden sequences can
// disappear at the Dynamo-to-native protobuf boundary.
#[tokio::test]
async fn vllm_generation_controls_preserve_values_over_grpc() {
    bounded("vLLM engine generation controls", async {
        use dynamo_vllm::proto as pb;
        use serde_json::json;
        let controller = Controller::<vllm_fixture::Adapter>::default();
        let mut fixture =
            vllm_fixture::Fixture::start(controller.clone(), FixtureConfig::default()).await;
        fixture.set_reasoning_parser("deepseek_r1");
        let endpoint = fixture.server.endpoint();
        let args = <dynamo_vllm_sidecar::args::Args as clap::Parser>::try_parse_from([
            "sidecar",
            "--grpc-endpoint",
            &endpoint,
            "--dyn-reasoning-parser",
            "qwen3",
        ]);
        let (engine, _) = dynamo_vllm::VllmEngine::connect(args.unwrap().engine_options())
            .await
            .unwrap();
        let config = engine.start(0).await.unwrap();
        assert_eq!(
            config
                .runtime_data
                .get("tool_call_structural_tag_excludes_reasoning"),
            Some(&json!(true))
        );
        for control in [
            "default",
            "reasoning_parser_kwargs",
            "reasoning_ended",
            "thinking_token_budget",
            "bad_words_token_ids",
            "allowed_token_ids",
            "top_k",
            "min_p",
        ] {
            let mut req = request("mocker-model", vec![11, 22, 33], 1);
            match control {
                "reasoning_parser_kwargs" => {
                    req.extra_args = Some(json!({
                        "reasoning_parser_kwargs": {"chat_template_kwargs": {"enable_thinking": false}}
                    }))
                }
                "reasoning_ended" => req.extra_args = Some(json!({"reasoning_ended": false})),
                "thinking_token_budget" => req.stop_conditions.max_thinking_tokens = Some(0),
                "bad_words_token_ids" => {
                    req.extra_args =
                        Some(json!({"sampling_options": {"bad_words_token_ids": [[7, 11], [0]]}}))
                }
                "allowed_token_ids" => {
                    req.extra_args =
                        Some(json!({"sampling_options": {"allowed_token_ids": [7, 11]}}))
                }
                "top_k" => req.sampling_options.top_k = Some(-1),
                "min_p" => req.sampling_options.min_p = Some(0.0),
                _ => {}
            }
            let ctx = mock_context();
            let handle = controller.request(ctx.id(), RequestPlan::default());
            let outputs = collect(&engine, req, GenerateContext::new(ctx, None)).await;
            terminal(outputs, &handle.tokens(), 3, FinishReason::Length);
            let wire = handle.native_request().expect("native request");
            match control {
                "reasoning_parser_kwargs" => {
                    let Some(
                        pb::engine_reasoning_gate::ChatTemplateKwargsEncoding::ChatTemplateKwargs(
                            kwargs,
                        ),
                    ) = wire
                        .engine_reasoning_gate
                        .as_ref()
                        .unwrap()
                        .chat_template_kwargs_encoding
                        .as_ref()
                    else {
                        panic!("missing chat_template_kwargs");
                    };
                    assert_eq!(
                        kwargs.fields["enable_thinking"].kind,
                        Some(prost_types_v14::value::Kind::BoolValue(false)),
                    );
                }
                "reasoning_ended" => assert_eq!(
                    wire.engine_reasoning_gate.as_ref().unwrap().reasoning_ended,
                    Some(false)
                ),
                "thinking_token_budget" => assert_eq!(
                    wire.stopping.as_ref().unwrap().thinking_token_budget,
                    Some(0)
                ),
                "bad_words_token_ids" => assert_eq!(
                    wire.decoding.as_ref().unwrap().bad_words_token_ids,
                    vec![
                        pb::TokenIds { ids: vec![7, 11] },
                        pb::TokenIds { ids: vec![0] }
                    ]
                ),
                "allowed_token_ids" => assert_eq!(
                    wire.decoding.as_ref().unwrap().allowed_token_ids,
                    vec![7, 11]
                ),
                "top_k" => assert_eq!(wire.sampling.as_ref().unwrap().top_k, Some(0)),
                "min_p" => assert_eq!(wire.sampling.as_ref().unwrap().min_p, Some(0.0)),
                _ => {
                    assert!(wire.engine_reasoning_gate.is_none());
                    assert!(
                        wire.stopping
                            .as_ref()
                            .unwrap()
                            .thinking_token_budget
                            .is_none()
                    );
                    let sampling = wire.sampling.as_ref().unwrap();
                    assert_eq!(
                        (sampling.top_k, sampling.top_p, sampling.min_p),
                        (None, None, None)
                    );
                }
            }
        }
        engine.cleanup().await.unwrap();
        fixture.shutdown().await;
    })
    .await;
}

// Decode drains until KV transfer completes before its Abort RPC.
#[tokio::test]
async fn sglang_http_decode_cancellation_waits_for_transfer() {
    bounded("HTTP decode transfer-safe cancellation", async {
        let control = Controller::<http::Adapter>::default();
        let mut fixture = sglang_fixture::Fixture::start_http(
            control.clone(),
            FixtureConfig {
                disaggregation_mode: DisaggregationMode::Decode,
                ..Default::default()
            },
        )
        .await;
        let http = fixture.http();
        let engine = start_http_engine(&fixture).await;
        let mut aborted = Vec::new();
        for is_terminal_without_tokens in [false, true] {
            for cancellation in [Cancellation::Explicit, Cancellation::ConsumerDrop] {
                let ctx = mock_context();
                let target = control.request(
                    ctx.id(),
                    RequestPlan {
                        open: OpenAction::Hold,
                        ..after_token_responses(1, StreamAction::Continue)
                    },
                );
                let gate = http.hold_responses(
                    ctx.id(),
                    if is_terminal_without_tokens {
                        vec![json!({"output_ids": [], "text": "", "meta_info": {"id": ctx.id(), "finish_reason": {"type": "length"}}})]
                    } else {
                        http::responses(ctx.id()).into()
                    },
                );
                let mut req = http_request();
                req.prefill_result = Some(PrefillResult {
                    disaggregated_params: json!({
                        "bootstrap_host": "127.0.0.1",
                        "bootstrap_port": http.port(),
                        "bootstrap_room": 1,
                    }),
                    prompt_tokens_details: None,
                });
                let (first_token_tx, first_token) = tokio::sync::watch::channel(false);
                let mut stream = engine
                    .generate(req, GenerateContext::new(ctx.clone(), Some(first_token_tx)))
                    .await
                    .unwrap();
                tokio::select! {
                    _ = target.wait(Event::Received) => {},
                    output = stream.next() => panic!("response arrived before headers: {output:?}"),
                }
                assert!(poll!(stream.next()).is_pending());
                let native_id = target.native_request().unwrap()["rid"].as_str().unwrap().to_string();
                assert_eq!(http::logical_request_id(&native_id), ctx.id());
                if matches!(cancellation, Cancellation::Explicit) {
                    ctx.stop_generating();
                    failure(
                        vec![bounded("HTTP decode cancellation", stream.next()).await.unwrap()],
                        &[],
                        BackendError::Cancelled,
                    );
                }
                drop(stream);

                for is_before_headers in [true, false] {
                    if !is_before_headers {
                        target.release();
                        gate.wait_empty_response().await;
                    }
                    assert!(
                        tokio::time::timeout(std::time::Duration::from_millis(100), async {
                            tokio::select! {
                                _ = http.wait_aborted(&native_id) => panic!("decode aborted before transfer completed"),
                                _ = target.wait(Event::Dropped) => panic!("decode transport dropped before transfer completed"),
                            }
                        })
                        .await
                        .is_err()
                    );
                    assert!(!*first_token.borrow());
                }
                gate.release();
                if !is_terminal_without_tokens {
                    http.wait_aborted(&native_id).await;
                    assert!(*first_token.borrow());
                    assert_eq!(target.tokens(), vec![101]);
                    aborted.push(native_id.clone());
                }
                bounded("HTTP decode transport released", target.wait(Event::Dropped)).await;
                if is_terminal_without_tokens {
                    assert!(
                        tokio::time::timeout(
                            std::time::Duration::from_millis(100),
                            http.wait_aborted(&native_id),
                        )
                        .await
                        .is_err()
                    );
                }
                assert_eq!(http.aborted_requests(), aborted);
            }
        }
        finish(&mut fixture, &engine).await;
    })
    .await;
}

// Regression: native text strips tool-closing EOS tokens; exposing even empty
// text bypasses the frontend decoder and loses the tool delimiter.
#[tokio::test]
async fn vllm_visible_stop_tokens_preserve_tool_delimiters() {
    bounded("visible tool delimiter", async {
        use dynamo_vllm::proto as pb;
        let control = Controller::<vllm_fixture::Adapter>::default();
        let mut fixture =
            vllm_fixture::Fixture::start(control.clone(), FixtureConfig::default()).await;
        let engine = fixture.engine().await;
        engine.start(0).await.unwrap();
        let ctx = mock_context();
        let handle = control.request(ctx.id(), RequestPlan::default());
        fixture.respond(
            ctx.id(),
            vec![pb::GenerateResponse {
                outputs: Some(pb::SequenceOutput {
                    token_ids: vec![42],
                    num_tokens: 1,
                    finish_info: Some(pb::FinishInfo {
                        num_output_tokens: 1,
                        finish_reason: pb::finish_info::FinishReason::Stop as i32,
                        stop_reason: Some(pb::finish_info::StopReason::EosTokenId(42)),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            }],
        );
        let mut req = request("mocker-model", vec![11, 22, 33], 1);
        req.stop_conditions.stop_token_ids_visible = Some(vec![42]);
        req.stop_conditions.stop_token_ids_hidden = Some(vec![2]);
        req.output_options.skip_special_tokens = Some(false);
        let outputs = collect(&engine, req, GenerateContext::new(ctx, None)).await;
        assert!(
            outputs
                .iter()
                .all(|output| output.as_ref().unwrap().text.is_none())
        );
        terminal(outputs, &[42], 3, FinishReason::Stop);
        let wire = handle.native_request().unwrap();
        assert_eq!(wire.stopping.unwrap().stop_token_ids, [2, 42]);
        let response = wire.response.unwrap();
        assert_eq!(response.output_text, Some(false));
        assert!(response.output_token_ids);
        finish(&mut fixture, &engine).await;
    })
    .await;
}

// SGLang text trims the matched stop token, so the delimiter must arrive as an ID.
#[tokio::test]
async fn sglang_visible_stop_tokens_preserve_tool_delimiters() {
    bounded("visible tool delimiter", async {
        use dynamo_sglang::proto as pb;
        use sglang_fixture::token_frame;
        let control = Controller::<sglang_fixture::Adapter>::default();
        let mut fixture =
            sglang_fixture::Fixture::start(control.clone(), FixtureConfig::default()).await;
        let engine = fixture.engine().await;
        engine.start(0).await.unwrap();
        let ctx = mock_context();
        let handle = control.request(ctx.id(), RequestPlan::default());
        fixture.respond(
            ctx.id(),
            vec![token_frame(
                &[42],
                Some(pb::finish_reason::Kind::Stop(pb::FinishStop {
                    matched: Some(pb::Matched {
                        value: Some(pb::matched::Value::Token(42)),
                    }),
                })),
            )],
        );
        let mut req = request("mocker-model", vec![11, 22, 33], 1);
        req.stop_conditions.stop_token_ids_visible = Some(vec![42]);
        req.stop_conditions.stop_token_ids_hidden = Some(vec![2]);
        let outputs = collect(&engine, req, GenerateContext::new(ctx, None)).await;
        assert!(
            outputs
                .iter()
                .all(|output| output.as_ref().unwrap().text.is_none())
        );
        terminal(outputs, &[42], 3, FinishReason::Stop);
        let wire = handle.native_request().unwrap();
        let Some(pb::sampling_params_or_list::Value::One(sampling)) =
            wire.sampling_params.and_then(|params| params.value)
        else {
            panic!("expected one set of sampling params");
        };
        assert_eq!(sampling.stop_token_ids.unwrap().items, [2, 42]);
        assert!(wire.text.is_none());
        finish(&mut fixture, &engine).await;
    })
    .await;
}

/// SGLang's Rust server has no state stream, so the sidecar polls
/// GetModelInfo: `healthy=false` does not resolve `engine_lost`, but a server
/// that stops answering does.
#[tokio::test]
async fn sglang_engine_lost_when_model_info_polls_fail() {
    let mut fixture =
        sglang_fixture::Fixture::start(Controller::default(), FixtureConfig::default()).await;
    let engine = fixture.engine().await;
    engine.start(0).await.unwrap();
    let lost = engine.engine_lost();
    tokio::pin!(lost);
    fixture.set_health(Some(false));
    tokio::time::timeout(std::time::Duration::from_millis(1_500), &mut lost)
        .await
        .expect_err("an unhealthy engine is not lost");
    fixture.shutdown().await;
    let error = bounded("engine lost after shutdown", lost).await;
    assert_eq!(
        error.error_type(),
        dynamo_backend_common::ErrorType::Backend(BackendError::EngineShutdown)
    );
    assert!(error.to_string().contains("SGLang engine lost"), "{error}");
    finish(&mut fixture, &engine).await;
}

/// The sidecar polls each of the node's listeners: one that stops answering
/// loses the node, named by its DP rank.
#[tokio::test]
async fn sglang_node_engine_lost_names_the_lost_listener() {
    let mut node = sglang_fixture::Fixture::start_node(
        Controller::default(),
        FixtureConfig::default(),
        sglang_fixture::NodeConfig::listeners(2),
    )
    .await;
    let engine = node[0].engine().await;
    engine.start(0).await.unwrap();
    node[1].shutdown().await;
    let error = bounded("engine lost after listener shutdown", engine.engine_lost()).await;
    assert_eq!(
        error.error_type(),
        dynamo_backend_common::ErrorType::Backend(BackendError::EngineShutdown)
    );
    assert!(
        error
            .to_string()
            .contains("SGLang engine lost: listener for DP rank 1 at "),
        "{error}"
    );
    finish(&mut node[0], &engine).await;
}

// An LPX engine withholds the matched stop token, and the sidecar returns a
// visible one.
#[tokio::test]
async fn lpx_visible_stop_tokens_preserve_tool_delimiters() {
    bounded("visible tool delimiter", async {
        use dynamo_mocker::live::deterministic_token_id;
        use dynamo_runtime::pipeline::{AsyncEngineContextProvider, Context};
        use dynamo_trtllm::proto as pb;
        use dynamo_trtllm_mocker::MockerServerConfig;
        let control = Controller::<support::trtllm::Adapter>::default();
        let mut fixture =
            support::lpx::Fixture::start(control.clone(), FixtureConfig::default()).await;
        let engine = fixture.engine().await;
        engine.start(0).await.unwrap();
        // The Mocker's output follows from the request ID; its second token
        // is the visible stop.
        let ctx =
            Context::with_id_and_metadata((), "visible-stop".into(), Default::default()).context();
        let seed = MockerServerConfig::default().seed;
        let [first, stop] = [0, 1].map(|position| deterministic_token_id(seed, ctx.id(), position));
        let handle = control.request(ctx.id(), RequestPlan::default());
        let mut req = request("mocker-model", vec![11, 22, 33], 4);
        req.stop_conditions.stop_token_ids_visible = Some(vec![stop]);
        req.stop_conditions.stop_token_ids_hidden = Some(vec![2]);
        let outputs = collect(&engine, req, GenerateContext::new(ctx, None)).await;
        assert_eq!(handle.tokens(), [first], "the engine strips the match");
        terminal(outputs, &[first, stop], 3, FinishReason::Stop);
        let stopping = handle.native_request().unwrap().stopping.unwrap();
        assert_eq!(
            stopping.conditions,
            [2, stop].map(|id| pb::StopCondition {
                condition: Some(pb::stop_condition::Condition::StopTokenId(id)),
            })
        );
        assert_eq!(stopping.include_stop_in_output, Some(false));
        finish(&mut fixture, &engine).await;
    })
    .await;
}
