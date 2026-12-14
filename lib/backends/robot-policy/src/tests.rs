// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use bytes::Bytes;
use dynamo_runtime::pipeline::{Context, RequestStream};
use std::sync::{Arc, Mutex, atomic::AtomicU64};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Endpoint;
use tonic::{Request, Response, Status};
use wire::{
    Observation, PolicyInfo, Prediction,
    policy_scheduler_server::{PolicyScheduler, PolicySchedulerServer},
};

struct Scheduler {
    name: &'static [u8],
    model: Arc<Mutex<String>>,
    estimate: Arc<AtomicU64>,
    last_obs: Arc<Mutex<Option<Observation>>>,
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
            metadata: Bytes::from_static(self.name),
            estimated_finish_ms: self.estimate.load(Ordering::Relaxed),
            ..Default::default()
        }))
    }
    async fn predict(&self, request: Request<Observation>) -> Result<Response<Prediction>, Status> {
        let request = request.into_inner();
        *self.last_obs.lock().unwrap() = Some(request.clone());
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
    estimate: Arc<AtomicU64>,
    last_obs: Arc<Mutex<Option<Observation>>>,
}

async fn spawn_server(name: &'static [u8], delay: u64) -> TestServer {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let model = Arc::new(Mutex::new("test".to_string()));
    let estimate = Arc::new(AtomicU64::new(delay));
    let last_obs = Arc::new(Mutex::new(None));
    let scheduler = Scheduler {
        name,
        model: model.clone(),
        estimate: estimate.clone(),
        last_obs: last_obs.clone(),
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

/// A client whose every connection attempt is refused: a call on it fails as unavailable.
fn down() -> Channel {
    let connector = tower::service_fn(|_: tonic::transport::Uri| async {
        let refused = std::io::Error::from(std::io::ErrorKind::ConnectionRefused);
        Err::<hyper_util::rt::TokioIo<tokio::net::TcpStream>, _>(refused)
    });
    Endpoint::from_static("http://replica").connect_with_connector_lazy(connector)
}

#[tokio::test]
async fn plugin_registers_and_builds_per_url_action_engine_and_serves_metadata() {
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
    // The engine type takes no parameters.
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

    let frames = Context::new(RequestStream::new(Box::pin(futures::stream::iter([
        ActionFrame::binary(vec![0x80]),
    ]))));
    let mut stream = engine.generate(frames).await.unwrap();
    let frame0 = stream.next().await.unwrap().0.data.unwrap();
    assert_eq!(frame0.data.as_ref(), b"meta-a");
    let action = stream.next().await.unwrap().0.data.unwrap();
    assert_eq!(action.data.as_ref(), b"meta-a");

    engine.cleanup().await.unwrap();
    let after_cleanup = Context::new(RequestStream::new(Box::pin(futures::stream::iter([
        ActionFrame::binary(vec![0x80]),
    ]))));
    assert!(engine.generate(after_cleanup).await.is_err());
}

#[tokio::test]
async fn open_sessions_end_with_1012_when_replica_is_cleaned_up() {
    let server = spawn_server(b"a", 1).await;
    let replica = started_replica(&server).await;
    let input = || {
        Context::new(RequestStream::new(Box::pin(futures::stream::iter([
            ActionFrame::binary(vec![0x80]),
        ]))))
    };
    let mut active = replica.generate(input()).await.unwrap();
    assert_eq!(
        active.next().await.unwrap().0.data.unwrap().data.as_ref(),
        b"a"
    );
    replica.cleanup().await.unwrap();
    let stopped = active.next().await.unwrap().0.data.unwrap();
    assert_eq!(
        (stopped.kind, stopped.code),
        (ActionFrameKind::Close, Some(1012))
    );
    assert!(active.next().await.is_none());
    assert!(replica.generate(input()).await.is_err());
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
                false => Err(cannot_connect("scheduler down")),
            }
        }
    })
    .await;
    assert_eq!(
        started.elapsed(),
        HEALTH_CHECK_INTERVAL * (3 + LOST_AFTER_FAILED_ROUNDS)
    );
}

#[tokio::test]
async fn a_scheduler_that_reports_no_model_does_not_start() {
    let server = spawn_server(b"a", 1).await;
    server.model.lock().unwrap().clear();
    let replica = PolicyReplica::new(server.url.clone(), server.client.clone());
    let err = replica.start(1).await.unwrap_err().to_string();
    assert!(err.contains("reports empty model name"), "{err}");
}

#[tokio::test]
async fn a_replica_that_is_not_serving_refuses_new_sessions() {
    use dynamo_backend_common::error::{BackendError, ErrorType};

    let server = spawn_server(b"a", 1).await;
    let replica = PolicyReplica::new(server.url.clone(), server.client.clone());
    let open = || {
        replica.generate(Context::new(RequestStream::new(Box::pin(
            futures::stream::iter([ActionFrame::binary(vec![0x80])]),
        ))))
    };
    // Before `start`, the replica has no metadata to open a session with.
    assert!(open().await.is_err());
    replica.start(1).await.unwrap();
    assert!(open().await.is_ok());

    // One failed health round is enough, although the replica is withdrawn only after three:
    // this error type makes the router inhibit the replica for its inhibition period.
    for (failing, reported) in [
        ("down", "Unavailable: down"),
        ("another model", "other-model"),
    ] {
        match failing {
            "down" => server.estimate.store(DOWN, Ordering::Relaxed),
            _ => *server.model.lock().unwrap() = "other-model".to_string(),
        }
        let failed = replica.check().await.unwrap_err().to_string();
        assert!(failed.contains(reported), "{failed}");
        let Err(refused) = open().await else {
            panic!("a replica whose scheduler is {failing} must refuse a new session");
        };
        assert_eq!(
            refused.error_type(),
            ErrorType::Backend(BackendError::CannotConnect),
            "{failing}"
        );

        // The next round that succeeds puts the replica back in service.
        server.estimate.store(1, Ordering::Relaxed);
        *server.model.lock().unwrap() = "test".to_string();
        replica.check().await.unwrap();
        assert!(open().await.is_ok(), "{failing}");
    }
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
    let reply = request.predict(server.client.clone(), BUDGET).await;
    let (version, id, status, action): (&str, &str, &str, &serde_bytes::Bytes) =
        rmp_serde::from_slice(&reply.data).unwrap();
    assert_eq!((version, id, status), ("result/1", "request-9", "ok"));
    assert_eq!(action.as_ref(), b"packed action");
    let obs = server.last_obs.lock().unwrap().clone().unwrap();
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
    let reply = request.predict(server.client.clone(), BUDGET).await;
    let (version, id, status, _): (&str, &str, &str, &serde_bytes::Bytes) =
        rmp_serde::from_slice(&reply.data).unwrap();
    assert_eq!((version, id, status), ("result/1", "request-10", "ok"));
    let obs = server.last_obs.lock().unwrap().clone().unwrap();
    assert_eq!(
        (obs.client_rtt_ms, obs.replan_interval_ms),
        (Some(12), Some(250))
    );

    // 8-element predict/1: client_rtt_ms with no replan_interval_ms after it.
    let envelope8 = (
        "predict/1",
        "request-11",
        "arm",
        "episode",
        9,
        Some(400u32),
        serde_bytes::Bytes::new(b"packed observation"),
        Some(12u32),
    );
    let frame = ActionFrame::binary(rmp_serde::to_vec(&envelope8).unwrap());
    let request = PolicyRequest::decode(frame, "stock-session", 2).unwrap();
    let reply = request.predict(server.client.clone(), BUDGET).await;
    let (version, id, status, _): (&str, &str, &str, &serde_bytes::Bytes) =
        rmp_serde::from_slice(&reply.data).unwrap();
    assert_eq!((version, id, status), ("result/1", "request-11", "ok"));
    let obs = server.last_obs.lock().unwrap().clone().unwrap();
    assert_eq!(
        (obs.client_rtt_ms, obs.replan_interval_ms),
        (Some(12), None)
    );
}

#[tokio::test]
async fn stock_scheduler_errors_are_text_frames() {
    let request = PolicyRequest::decode(ActionFrame::binary(vec![0x80]), "session", 0).unwrap();
    let reply = request.predict(down(), BUDGET).await;
    assert_eq!(reply.kind, ActionFrameKind::Text);
    assert_eq!(reply.data.as_ref(), b"policy scheduler: unavailable");
}

#[tokio::test]
async fn an_unbudgeted_predict_gives_up_on_a_silent_scheduler() {
    let server = spawn_server(b"silent", 0).await;
    let request = PolicyRequest::decode(stock("hang"), "session", 0).unwrap();
    let reply = tokio::time::timeout(
        BUDGET,
        request.predict(server.client.clone(), Duration::from_millis(100)),
    )
    .await
    .expect("a Predict call with no budget must still end");
    assert_eq!(reply.kind, ActionFrameKind::Text);
    assert_eq!(reply.data.as_ref(), b"policy scheduler: deadline_exceeded");
}

#[tokio::test]
async fn pipelined_stock_observations_are_answered_in_order() {
    let server = spawn_server(b"a", 1).await;
    let replica = started_replica(&server).await;
    let frames = futures::stream::iter([stock("slow"), stock("fast")]);
    let mut session = replica
        .generate(Context::new(RequestStream::new(Box::pin(frames))))
        .await
        .unwrap();
    let mut reply = async || session.next().await.unwrap().0.data.unwrap().data;
    assert_eq!(reply().await.as_ref(), b"a", "metadata comes first");
    for script in ["slow", "fast"] {
        assert!(
            reply().await.ends_with(script.as_bytes()),
            "the reply to {script} is out of order"
        );
    }
}

/// A session over `frames`, past its metadata frame.
async fn session(replica: &PolicyReplica, frames: [ActionFrame; 2]) -> ManyOut<ActionResponse> {
    let frames = futures::stream::iter(frames);
    let mut session = replica
        .generate(Context::new(RequestStream::new(Box::pin(frames))))
        .await
        .unwrap();
    let metadata = session.next().await.unwrap().0.data.unwrap();
    assert_eq!(metadata.data.as_ref(), b"a", "metadata comes first");
    session
}

#[tokio::test]
async fn a_rejected_frame_waits_for_earlier_stock_replies() {
    let server = spawn_server(b"a", 1).await;
    let replica = started_replica(&server).await;
    let rejected = ActionFrame::text("not MessagePack");
    let mut session = session(&replica, [stock("slow"), rejected]).await;
    let mut reply = async || session.next().await.unwrap().0.data.unwrap();
    assert!(
        reply().await.data.ends_with(b"slow"),
        "the Close must not overtake the reply to the stock observation"
    );
    let close = reply().await;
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
    let mut session = session(&replica, [stock("hang"), close]).await;
    let ended = tokio::time::timeout(Duration::from_secs(1), session.next())
        .await
        .expect("a client Close must not wait for a stock reply");
    assert_eq!(ended.unwrap().0.data.unwrap().kind, ActionFrameKind::Close);
    assert!(session.next().await.is_none());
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
        let reply = request.predict(server.client.clone(), BUDGET).await;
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
    let reply = tokio::time::timeout(BUDGET, request.predict(channel, BUDGET))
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
    let reply = request.predict(server.client.clone(), BUDGET).await;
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
async fn large_predict_reaches_the_scheduler_intact_and_preserves_errors() {
    let server = spawn_server(b"action", 0).await;
    let frame = stock(&"x".repeat(300_000));
    let expected = frame.data.clone();
    let request = PolicyRequest::decode(frame, "robot", 42).unwrap();
    let reply = request.predict(server.client.clone(), BUDGET).await;
    assert_eq!(reply.data.as_ref(), b"action");
    let received = server.last_obs.lock().unwrap().take().unwrap();
    assert_eq!(received.observation, expected);
    assert_eq!(received.tick, 42);

    let script = format!("{}busy", "x".repeat(300_000));
    let frame = tagged("large", Some(5000), &script);
    let request = PolicyRequest::decode(frame, "robot", 43).unwrap();
    let reply = request.predict(server.client, BUDGET).await;
    let (_, id, status, _): (&str, &str, &str, &serde_bytes::Bytes) =
        rmp_serde::from_slice(&reply.data).unwrap();
    assert_eq!((id, status), ("large", "busy"));
    let received = server.last_obs.lock().unwrap().take().unwrap();
    assert_eq!(received.observation.as_ref(), script.as_bytes());
    assert_eq!(received.remaining_ms, Some(5000));
}
