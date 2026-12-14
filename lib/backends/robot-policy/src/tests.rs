// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use bytes::Bytes;
use dynamo_backend_common::experimental::actions::{
    ActionFrameKind, PolicyObservation, policy_replies,
};
use futures::StreamExt;
use std::sync::Mutex;
use tokio::sync::watch;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Endpoint;
use tonic::{Request, Response, Status};
use wire::{
    Observation, Prediction,
    policy_scheduler_server::{PolicyScheduler, PolicySchedulerServer},
};

struct Scheduler {
    name: &'static [u8],
    model: Arc<Mutex<String>>,
    metadata: Arc<Mutex<Bytes>>,
    estimate: Arc<AtomicU64>,
    last_obs: watch::Sender<Option<Observation>>,
}
#[tonic::async_trait]
impl PolicyScheduler for Scheduler {
    async fn describe(&self, _: Request<DescribeRequest>) -> Result<Response<PolicyInfo>, Status> {
        if self.estimate.load(Ordering::Relaxed) == DOWN {
            return Err(Status::unavailable("down"));
        }
        Ok(Response::new(PolicyInfo {
            model: self.model.lock().unwrap().clone(),
            max_batch: 2,
            metadata: self.metadata.lock().unwrap().clone(),
            estimated_finish_ms: self.estimate.load(Ordering::Relaxed),
            ..Default::default()
        }))
    }
    async fn predict(&self, request: Request<Observation>) -> Result<Response<Prediction>, Status> {
        let request = request.into_inner();
        self.last_obs.send_replace(Some(request.clone()));
        // A test scripts the scheduler with the last word of its observation.
        let script = request.observation;
        let ends = |word: &[u8]| script.ends_with(word);
        if ends(b"hang") {
            std::future::pending::<()>().await;
        }
        if ends(b"slow") {
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        let failure = [
            (&b"busy"[..], tonic::Code::ResourceExhausted),
            (b"superseded", tonic::Code::Aborted),
            (b"invalid", tonic::Code::InvalidArgument),
            (b"late", tonic::Code::DeadlineExceeded),
            (b"broken", tonic::Code::Internal),
        ]
        .into_iter()
        .find(|(word, _)| ends(word));
        if let Some((_, code)) = failure {
            return Err(Status::new(code, "scripted"));
        }
        Ok(Response::new(Prediction {
            request_id: if ends(b"wrong-id") {
                "another-request".into()
            } else {
                request.request_id
            },
            // Echo an observation whose replies a test tells apart.
            action: if ends(b"slow") || ends(b"fast") {
                script
            } else {
                Bytes::from_static(self.name)
            },
        }))
    }
}

/// A stock observation map whose one value scripts the test scheduler.
fn stock(script: &str) -> ActionFrame {
    ActionFrame::binary(
        rmp_serde::to_vec(&std::collections::BTreeMap::from([("script", script)])).unwrap(),
    )
}

/// A `predict/1` request whose observation scripts the test scheduler.
fn tagged(request_id: &str, remaining_ms: Option<u32>, script: &str) -> ActionFrame {
    let observation = serde_bytes::Bytes::new(script.as_bytes());
    let envelope = (
        "predict/1",
        request_id,
        "arm",
        "episode",
        7,
        remaining_ms,
        observation,
    );
    ActionFrame::binary(rmp_serde::to_vec(&envelope).unwrap())
}

const BUDGET: Duration = Duration::from_secs(5);
/// An estimate that makes the test scheduler fail `Describe`.
const DOWN: u64 = u64::MAX;

struct TestServer {
    url: String,
    client: Channel,
    model: Arc<Mutex<String>>,
    metadata: Arc<Mutex<Bytes>>,
    estimate: Arc<AtomicU64>,
    last_obs: watch::Receiver<Option<Observation>>,
}

async fn spawn_server(name: &'static [u8], delay: u64) -> TestServer {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let model = Arc::new(Mutex::new("test".to_string()));
    let estimate = Arc::new(AtomicU64::new(delay));
    let metadata = Arc::new(Mutex::new(Bytes::from_static(name)));
    let (observed, last_obs) = watch::channel(None);
    let scheduler = Scheduler {
        name,
        model: model.clone(),
        metadata: metadata.clone(),
        estimate: estimate.clone(),
        last_obs: observed,
    };
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(PolicySchedulerServer::new(scheduler))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let url = format!("http://{address}");
    let client = Endpoint::from_shared(url.clone())
        .unwrap()
        .connect()
        .await
        .unwrap();
    TestServer {
        url,
        client,
        model,
        metadata,
        estimate,
        last_obs,
    }
}

async fn started_replica(server: &TestServer) -> PolicyReplica {
    let replica = PolicyReplica::new(server.url.clone(), server.client.clone());
    let cfg = replica.start(1).await.unwrap();
    assert_eq!(cfg.model, *server.model.lock().unwrap());
    replica
}

async fn one_reply(
    engine: &dyn ActionEngine,
    operation: PolicyOperation,
) -> Result<ActionFrame, DynamoError> {
    let input = SingleIn::new(operation);
    let id = input.context().id().to_owned();
    let mut replies = engine.generate(input).await?;
    assert_eq!(replies.context().id(), id);
    let frame = replies.next().await.unwrap().0.data.unwrap();
    assert!(replies.next().await.is_none());
    Ok(frame)
}

/// A client whose every connection attempt is refused: a call on it fails as unavailable.
fn down() -> Channel {
    let connector = tower::service_fn(|_: tonic::transport::Uri| async {
        let refused = std::io::Error::from(std::io::ErrorKind::ConnectionRefused);
        Err::<hyper_util::rt::TokioIo<tokio::net::TcpStream>, _>(refused)
    });
    Endpoint::from_static("http://replica").connect_with_connector_lazy(connector)
}

#[tokio::test]
async fn plugin_registers_and_builds_per_url_policy_engine_and_serves_metadata() {
    use dynamo_backend_common::{
        EngineKind, ModelInput, WorkerConfig,
        plugins::{
            EngineBuild, EngineHost, EngineParameters, EnginePluginRegistry, EngineTarget,
            host::EnginePluginRegistryHostExt,
        },
    };

    let mut registry = EnginePluginRegistry::default();
    plugin::register(&mut registry).unwrap();
    assert_eq!(
        registry.hosts(plugin::ENGINE_TYPE),
        Some(&[EngineHost::Direct][..])
    );
    let parameters = EngineParameters::from_json(r#"{"model": "robot-policy"}"#).unwrap();
    assert!(
        registry
            .resolve(EngineHost::Direct, plugin::ENGINE_TYPE, &parameters)
            .is_err()
    );

    let server = spawn_server(b"meta-a", 12).await;
    let factory = registry
        .resolve(
            EngineHost::Direct,
            plugin::ENGINE_TYPE,
            &EngineParameters::empty(),
        )
        .unwrap();
    let build = factory(EngineTarget::new(
        server.url.clone(),
        EngineHost::Direct,
        WorkerConfig {
            namespace: "robotics".to_string(),
            ..WorkerConfig::default()
        },
    ))
    .await
    .unwrap();
    let EngineBuild::Engines(mut engines) = build else {
        panic!("policy-scheduler must build a single engine");
    };
    assert_eq!(engines.len(), 1);
    let (kind, config) = engines.pop().unwrap();
    assert_eq!(config.namespace, "robotics");
    assert_eq!(config.component, plugin::ENGINE_TYPE);
    assert_eq!(config.model_input, ModelInput::Text);
    let EngineKind::Action(engine) = kind else {
        panic!("policy-scheduler must build an Action engine");
    };
    let engine_config = engine.start(42).await.unwrap();
    assert_eq!(engine_config.model, "test");

    let contract = engine_config.runtime_data[OPENPI_PREDICTION_CONTRACT]
        .as_array()
        .unwrap();
    assert_eq!(contract[0], "test");
    assert_eq!(contract[1], blake3::hash(b"meta-a").to_hex().as_str());

    let metadata = one_reply(engine.as_ref(), PolicyOperation::Metadata)
        .await
        .unwrap();
    assert_eq!(metadata.data.as_ref(), b"meta-a");
    let observation = PolicyObservation::decode(stock("observe"), "open-socket", 17).unwrap();
    let action = one_reply(engine.as_ref(), PolicyOperation::Predict(observation))
        .await
        .unwrap();
    assert_eq!(action.data.as_ref(), b"meta-a");
    let received = server.last_obs.borrow().clone().unwrap();
    assert_eq!(
        (
            received.robot.as_str(),
            received.episode.as_str(),
            received.tick
        ),
        ("open-socket", "open-socket", 17)
    );
}

#[tokio::test]
async fn cleanup_cancels_an_in_flight_prediction_and_refuses_new_work() {
    let mut server = spawn_server(b"a", 1).await;
    let replica = started_replica(&server).await;
    let observation = || {
        PolicyOperation::Predict(PolicyObservation::decode(stock("hang"), "episode", 0).unwrap())
    };
    let predict = one_reply(&replica, observation());
    tokio::pin!(predict);
    tokio::time::timeout(BUDGET, async {
        tokio::select! {
            result = &mut predict => panic!("prediction ended before cleanup: {result:?}"),
            result = server.last_obs.changed() => result.unwrap(),
        }
        replica.cleanup().await.unwrap();
        assert!(predict.await.is_err());
        assert!(one_reply(&replica, observation()).await.is_err());
        assert!(
            one_reply(&replica, PolicyOperation::Metadata)
                .await
                .is_err()
        );
    })
    .await
    .expect("cleanup did not cancel the pending prediction");
}

#[tokio::test(start_paused = true)]
async fn the_replica_is_lost_after_consecutive_failed_health_rounds_only() {
    let mut served = [false, true, true]
        .into_iter()
        .chain(std::iter::repeat(false));
    let started = tokio::time::Instant::now();
    lost_after(|| {
        let served = served.next().unwrap();
        async move {
            match served {
                true => Ok(()),
                false => Err(ProbeFailure::NoAnswer),
            }
        }
    })
    .await;
    assert_eq!(
        started.elapsed(),
        HEALTH_CHECK_INTERVAL * (3 + LOST_AFTER_FAILED_ROUNDS)
    );
}

#[tokio::test(start_paused = true)]
async fn changed_contract_withdraws_on_the_first_health_round() {
    let mut calls = 0;
    let failure = lost_after(|| {
        calls += 1;
        std::future::ready(Err(ProbeFailure::OtherMetadata))
    })
    .await;
    assert!(matches!(failure, ProbeFailure::OtherMetadata));
    assert_eq!(calls, 1);
}

#[tokio::test]
async fn health_check_tracks_estimated_finish_and_detects_down_or_model_change() {
    let server = spawn_server(b"a", 15).await;
    let replica = started_replica(&server).await;
    assert_eq!(replica.service_ms.load(Ordering::Relaxed), 15);
    assert_eq!(
        replica.estimated_finish_ms.load(Ordering::Relaxed),
        15 + replica.rtt_ms.load(Ordering::Relaxed)
    );

    server.estimate.store(42, Ordering::Relaxed);
    replica.check().await.unwrap();
    assert_eq!(
        replica.estimated_finish_ms.load(Ordering::Relaxed),
        42 + replica.rtt_ms.load(Ordering::Relaxed)
    );

    server.estimate.store(DOWN, Ordering::Relaxed);
    let err = replica.check().await.unwrap_err().to_string();
    assert!(err.contains("Unavailable: down"), "{err}");

    server.estimate.store(1, Ordering::Relaxed);
    *server.model.lock().unwrap() = "other-model".to_string();
    let err = replica.check().await.unwrap_err().to_string();
    assert!(err.contains("other-model"), "{err}");
}

#[tokio::test]
async fn tagged_predict_preserves_request_id_optional_fields_and_packed_action() {
    let server = spawn_server(b"packed action", 0).await;
    // 7-element predict/1 (backward compatible).
    let envelope7 = (
        "predict/1",
        "request-9",
        "arm",
        "episode",
        7,
        Some(5000u32),
        serde_bytes::Bytes::new(b"packed observation"),
    );
    let frame = ActionFrame::binary(rmp_serde::to_vec(&envelope7).unwrap());
    let request = PolicyRequest::decode(frame, "stock-session", 0).unwrap();
    let reply = request.predict(server.client.clone(), BUDGET, None).await;
    let (version, id, status, action): (&str, &str, &str, &serde_bytes::Bytes) =
        rmp_serde::from_slice(&reply.data).unwrap();
    assert_eq!((version, id, status), ("result/1", "request-9", "ok"));
    assert_eq!(action.as_ref(), b"packed action");
    let obs = server.last_obs.borrow().clone().unwrap();
    assert_eq!((obs.client_rtt_ms, obs.replan_interval_ms), (None, None));

    // 9-element predict/1 with optional client_rtt_ms and replan_interval_ms.
    let envelope9 = (
        "predict/1",
        "request-10",
        "arm",
        "episode",
        8,
        Some(400u32),
        serde_bytes::Bytes::new(b"packed observation"),
        Some(12u32),
        Some(250u32),
    );
    let frame = ActionFrame::binary(rmp_serde::to_vec(&envelope9).unwrap());
    let request = PolicyRequest::decode(frame, "stock-session", 1).unwrap();
    let reply = request.predict(server.client.clone(), BUDGET, None).await;
    let (version, id, status, _): (&str, &str, &str, &serde_bytes::Bytes) =
        rmp_serde::from_slice(&reply.data).unwrap();
    assert_eq!((version, id, status), ("result/1", "request-10", "ok"));
    let obs = server.last_obs.borrow().clone().unwrap();
    assert_eq!(
        (obs.client_rtt_ms, obs.replan_interval_ms),
        (Some(12), Some(250))
    );
}

#[tokio::test]
async fn stock_scheduler_errors_are_text_frames() {
    let request = PolicyRequest::decode(ActionFrame::binary(vec![0x80]), "session", 0).unwrap();
    let reply = request.predict(down(), BUDGET, None).await;
    assert_eq!(reply.kind, ActionFrameKind::Text);
    assert_eq!(reply.data.as_ref(), b"policy scheduler: unavailable");
}

#[tokio::test]
async fn an_unbudgeted_predict_gives_up_on_a_silent_scheduler() {
    let server = spawn_server(b"silent", 0).await;
    let request = PolicyRequest::decode(stock("hang"), "session", 0).unwrap();
    let reply = tokio::time::timeout(
        BUDGET,
        request.predict(server.client.clone(), Duration::from_millis(100), None),
    )
    .await
    .expect("a Predict call with no budget must still end");
    assert_eq!(reply.kind, ActionFrameKind::Text);
    assert_eq!(reply.data.as_ref(), b"policy scheduler: deadline_exceeded");
}

fn replies(
    replica: &PolicyReplica,
    frames: [ActionFrame; 2],
) -> impl futures::Stream<Item = ActionFrame> + '_ {
    policy_replies(
        futures::stream::iter(frames),
        "robot".into(),
        move |observation| async move {
            one_reply(replica, PolicyOperation::Predict(observation))
                .await
                .unwrap()
        },
    )
}

#[tokio::test]
async fn pipelined_stock_observations_are_answered_in_order() {
    let server = spawn_server(b"a", 1).await;
    let replica = started_replica(&server).await;
    let session = replies(&replica, [stock("slow"), stock("fast")]);
    tokio::pin!(session);
    for script in ["slow", "fast"] {
        assert!(
            session
                .next()
                .await
                .unwrap()
                .data
                .ends_with(script.as_bytes())
        );
    }
}

#[tokio::test]
async fn a_rejected_frame_waits_for_earlier_stock_replies() {
    let server = spawn_server(b"a", 1).await;
    let replica = started_replica(&server).await;
    let rejected = ActionFrame::text("not MessagePack");
    let session = replies(&replica, [stock("slow"), rejected]);
    tokio::pin!(session);
    assert!(session.next().await.unwrap().data.ends_with(b"slow"));
    let close = session.next().await.unwrap();
    assert_eq!(
        (close.kind, close.code),
        (ActionFrameKind::Close, Some(1003))
    );
}

#[tokio::test]
async fn a_client_close_ends_the_session_at_once() {
    let server = spawn_server(b"a", 1).await;
    let replica = started_replica(&server).await;
    let close = ActionFrame::close(Some(1000), None);
    let session = replies(&replica, [stock("hang"), close]);
    tokio::pin!(session);
    let ended = tokio::time::timeout(BUDGET, session.next())
        .await
        .expect("a client Close must not wait for a stock reply");
    assert_eq!(ended.unwrap().kind, ActionFrameKind::Close);
}

#[tokio::test]
async fn tagged_replies_carry_the_scheduler_status() {
    let server = spawn_server(b"a", 1).await;
    for (script, remaining_ms, expected) in [
        ("busy", None, "busy"),
        ("superseded", None, "superseded"),
        ("invalid", None, "invalid_argument"),
        ("late", None, "deadline_exceeded"),
        ("broken", None, "unavailable"),
        ("hang", Some(50), "deadline_exceeded"),
    ] {
        let frame = tagged("request-1", remaining_ms, script);
        let request = PolicyRequest::decode(frame, "session", 0).unwrap();
        let reply = request.predict(server.client.clone(), BUDGET, None).await;
        let (version, id, status, action): (&str, &str, &str, &serde_bytes::Bytes) =
            rmp_serde::from_slice(&reply.data).unwrap();
        assert_eq!(
            (version, id, status),
            ("result/1", "request-1", expected),
            "{script}"
        );
        assert!(action.is_empty(), "{script}");
    }
}

#[tokio::test]
async fn a_tagged_budget_covers_a_connection_that_is_not_ready() {
    let never = tower::service_fn(|_: tonic::transport::Uri| {
        std::future::pending::<std::io::Result<hyper_util::rt::TokioIo<tokio::net::TcpStream>>>()
    });
    let channel = Endpoint::from_static("http://replica").connect_with_connector_lazy(never);
    let frame = tagged("request-1", Some(50), "observation");
    let request = PolicyRequest::decode(frame, "session", 0).unwrap();
    let reply = tokio::time::timeout(BUDGET, request.predict(channel, BUDGET, None))
        .await
        .expect("the request's budget must bound the whole call");
    let (_, _, status, _): (&str, &str, &str, &serde_bytes::Bytes) =
        rmp_serde::from_slice(&reply.data).unwrap();
    assert_eq!(status, "deadline_exceeded");
}

#[tokio::test]
async fn a_reply_for_another_request_closes_the_session() {
    let server = spawn_server(b"a", 1).await;
    let frame = tagged("request-1", None, "wrong-id");
    let request = PolicyRequest::decode(frame, "session", 0).unwrap();
    let reply = request.predict(server.client.clone(), BUDGET, None).await;
    assert_eq!(
        (reply.kind, reply.code),
        (ActionFrameKind::Close, Some(1011))
    );
}

#[test]
fn a_text_frame_is_unsupported_data() {
    let frame = ActionFrame::text("observation");
    let Err(reply) = PolicyRequest::decode(frame, "session", 0) else {
        panic!("expected a protocol error");
    };
    assert_eq!(
        (reply.kind, reply.code),
        (ActionFrameKind::Close, Some(1003))
    );
}

#[test]
fn rejects_malformed_and_unknown_envelopes() {
    let unknown = (
        "predict/2",
        "id",
        "arm",
        "episode",
        1,
        None::<u32>,
        serde_bytes::Bytes::new(b"obs"),
    );
    for data in [
        vec![],
        vec![0xc0],
        vec![0x90],
        rmp_serde::to_vec(&unknown).unwrap(),
    ] {
        let Err(reply) = PolicyRequest::decode(ActionFrame::binary(data), "session", 0) else {
            panic!("expected a protocol error");
        };
        assert_eq!(reply.kind, ActionFrameKind::Close);
        assert_eq!(reply.code, Some(1007));
    }
}

#[tokio::test]
async fn changed_metadata_withdraws_the_published_contract() {
    let server = spawn_server(b"original handshake", 1).await;
    let replica = started_replica(&server).await;
    *server.metadata.lock().unwrap() = Bytes::from_static(b"different handshake");
    let loss = tokio::time::timeout(BUDGET, replica.engine_lost())
        .await
        .unwrap();
    assert!(loss.to_string().contains("handshake metadata changed"));
    assert!(
        one_reply(&replica, PolicyOperation::Metadata)
            .await
            .is_err()
    );
    let observation = PolicyObservation::decode(stock("observe"), "episode", 0).unwrap();
    assert!(
        one_reply(&replica, PolicyOperation::Predict(observation))
            .await
            .is_err()
    );
    assert!(server.last_obs.borrow().is_none());
}
