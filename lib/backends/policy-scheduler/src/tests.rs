// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use bytes::Bytes;
use dynamo_runtime::pipeline::{Context, RequestStream};
use std::sync::atomic::AtomicU64;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Endpoint;
use tonic::{Request, Response, Status};
use wire::{
    Observation, Prediction,
    policy_scheduler_server::{PolicyScheduler, PolicySchedulerServer},
};

struct Scheduler {
    name: &'static [u8],
    estimate: Arc<AtomicU64>,
}
#[tonic::async_trait]
impl PolicyScheduler for Scheduler {
    async fn describe(&self, _: Request<DescribeRequest>) -> Result<Response<PolicyInfo>, Status> {
        if self.estimate.load(Ordering::Relaxed) == DOWN {
            return Err(Status::unavailable("down"));
        }
        Ok(Response::new(PolicyInfo {
            model: "test".into(),
            max_batch: 2,
            metadata: Bytes::from_static(self.name),
            estimated_finish_ms: self.estimate.load(Ordering::Relaxed),
            ..Default::default()
        }))
    }
    async fn predict(&self, request: Request<Observation>) -> Result<Response<Prediction>, Status> {
        let request = request.into_inner();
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

async fn replica(name: &'static [u8], delay: u64) -> (Client, Arc<AtomicU64>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let estimate = Arc::new(AtomicU64::new(delay));
    let scheduler = Scheduler {
        name,
        estimate: estimate.clone(),
    };
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(PolicySchedulerServer::new(scheduler))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    (
        Client::connect(format!("http://{address}")).await.unwrap(),
        estimate,
    )
}

/// A pool of `clients` for `model`, with each replica's position as its URL.
fn pool(model: &str, clients: Vec<Client>) -> Policy {
    Policy {
        replicas: (0..)
            .zip(clients)
            .map(|(position, client)| Replica::new(format!("replica-{position}"), client))
            .collect(),
        closed: CancellationToken::new(),
        model: model.into(),
        next: AtomicUsize::new(0),
    }
}

#[tokio::test]
async fn new_sessions_follow_load_and_open_sessions_stay_on_their_replica() {
    let (a, estimate) = replica(b"a", 1).await;
    let (b, _) = replica(b"b", 20).await;
    let policy = pool("test", vec![a, b]);
    let input = || {
        Context::new(RequestStream::new(Box::pin(futures::stream::iter([
            ActionFrame::binary(vec![0x80]),
        ]))))
    };
    let mut existing = policy.generate(input()).await.unwrap();
    assert_eq!(
        existing.next().await.unwrap().0.data.unwrap().data.as_ref(),
        b"a"
    );
    estimate.store(100, Ordering::Relaxed);
    let mut next = policy.generate(input()).await.unwrap();
    assert_eq!(
        next.next().await.unwrap().0.data.unwrap().data.as_ref(),
        b"b"
    );
    assert_eq!(
        existing.next().await.unwrap().0.data.unwrap().data.as_ref(),
        b"a"
    );
    policy.cleanup().await.unwrap();
    let stopped = next.next().await.unwrap().0.data.unwrap();
    assert_eq!(
        (stopped.kind, stopped.code),
        (ActionFrameKind::Close, Some(1012))
    );
    assert!(next.next().await.is_none());
    assert!(policy.generate(input()).await.is_err());
}

#[tokio::test]
async fn a_stalled_replica_does_not_delay_session_selection() {
    // Accept connections but never answer the HTTP/2 handshake.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let stalled_url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((socket, _)) = listener.accept().await {
            held.push(socket);
        }
    });
    let stalled = Client::new(Endpoint::from_shared(stalled_url).unwrap().connect_lazy());
    let (healthy, _) = replica(b"healthy", 5).await;
    // Rotation 0 probes the stalled replica first.
    let policy = pool("test", vec![stalled, healthy]);
    let started = tokio::time::Instant::now();
    let (_, info) = policy.select(0).await.unwrap();
    assert_eq!(info.metadata.as_ref(), b"healthy");
    assert!(
        started.elapsed() < PROBE_TIMEOUT / 4,
        "took {:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn the_pool_is_lost_after_consecutive_failed_health_rounds_only() {
    let (client, estimate) = replica(b"a", DOWN).await;
    let policy = pool("test", vec![client]);
    let lost = policy.engine_lost();
    tokio::pin!(lost);
    let rounds = |count: u32| HEALTH_CHECK_INTERVAL * count;

    // The first round fails and the next two succeed.
    assert!(
        tokio::time::timeout(rounds(3) / 2, &mut lost)
            .await
            .is_err(),
        "one failed round must not withdraw the pool"
    );
    estimate.store(1, Ordering::Relaxed);
    assert!(tokio::time::timeout(rounds(2), &mut lost).await.is_err());

    estimate.store(DOWN, Ordering::Relaxed);
    // Two more rounds fail. With the first round that makes three failed rounds, but the
    // served rounds in between reset the count, so the pool stays.
    assert!(
        tokio::time::timeout(rounds(2), &mut lost).await.is_err(),
        "only failed rounds in a row may withdraw the pool"
    );
    let error = tokio::time::timeout(rounds(LOST_AFTER_FAILED_ROUNDS + 1), &mut lost)
        .await
        .expect("a pool with no serving replica must be reported lost");
    assert!(
        error.to_string().contains("replica-0: Unavailable"),
        "{error}"
    );
}

#[tokio::test]
async fn a_pool_that_cannot_serve_says_why_for_each_replica() {
    let (other_model, _) = replica(b"a", 1).await;
    let down = Client::new(Endpoint::from_static("http://127.0.0.1:1").connect_lazy());
    let error = pool("robot-policy", vec![other_model, down])
        .select(0)
        .await
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains(r#"replica-0: serves model "test""#),
        "{error}"
    );
    assert!(error.contains("replica-1: Unavailable"), "{error}");
}

#[tokio::test]
async fn tagged_predict_preserves_request_id_and_packed_action() {
    let (client, _) = replica(b"packed action", 0).await;
    let envelope = (
        "predict/1",
        "request-9",
        "arm",
        "episode",
        7,
        Some(5000),
        serde_bytes::Bytes::new(b"packed observation"),
    );
    let frame = ActionFrame::binary(rmp_serde::to_vec(&envelope).unwrap());
    let request = PolicyRequest::decode(frame, "stock-session", 0).unwrap();
    let reply = request.predict(client, BUDGET).await;
    let (version, id, status, action): (&str, &str, &str, &serde_bytes::Bytes) =
        rmp_serde::from_slice(&reply.data).unwrap();
    assert_eq!((version, id, status), ("result/1", "request-9", "ok"));
    assert_eq!(action.as_ref(), b"packed action");
}

#[tokio::test]
async fn stock_scheduler_errors_are_text_frames() {
    // Nothing listens on port 1, so the predict call fails as unavailable.
    let client = Client::new(Endpoint::from_static("http://127.0.0.1:1").connect_lazy());
    let request = PolicyRequest::decode(ActionFrame::binary(vec![0x80]), "session", 0).unwrap();
    let reply = request.predict(client, BUDGET).await;
    assert_eq!(reply.kind, ActionFrameKind::Text);
    assert_eq!(reply.data.as_ref(), b"policy scheduler: unavailable");
}

#[tokio::test]
async fn an_unbudgeted_predict_gives_up_on_a_silent_scheduler() {
    let (client, _) = replica(b"silent", 0).await;
    let request = PolicyRequest::decode(stock("hang"), "session", 0).unwrap();
    let reply = tokio::time::timeout(BUDGET, request.predict(client, Duration::from_millis(100)))
        .await
        .expect("a Predict call with no budget must still end");
    assert_eq!(reply.kind, ActionFrameKind::Text);
    assert_eq!(reply.data.as_ref(), b"policy scheduler: deadline_exceeded");
}

#[tokio::test]
async fn pipelined_stock_observations_are_answered_in_order() {
    let (client, _) = replica(b"a", 1).await;
    let policy = pool("test", vec![client]);
    // The scheduler answers the second observation first.
    let frames = futures::stream::iter([stock("slow"), stock("fast")]);
    let mut session = policy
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

#[tokio::test]
async fn tagged_replies_carry_the_scheduler_status() {
    let (client, _) = replica(b"a", 1).await;
    for (script, remaining_ms, expected) in [
        ("busy", None, "busy"),
        ("superseded", None, "superseded"),
        ("invalid", None, "invalid_argument"),
        ("late", None, "deadline_exceeded"),
        ("broken", None, "unavailable"),
        // The request's own budget runs out, which tonic can report as Cancelled.
        ("hang", Some(50), "deadline_exceeded"),
    ] {
        let frame = tagged("request-1", remaining_ms, script);
        let request = PolicyRequest::decode(frame, "session", 0).unwrap();
        let reply = request.predict(client.clone(), BUDGET).await;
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
    // A connector that never connects, as while a replica that restarted is dialed again.
    // Tonic starts the gRPC deadline only once the connection is ready.
    let never = tower::service_fn(|_: tonic::transport::Uri| {
        std::future::pending::<std::io::Result<hyper_util::rt::TokioIo<tokio::net::TcpStream>>>()
    });
    let channel = Endpoint::from_static("http://replica").connect_with_connector_lazy(never);
    let frame = tagged("request-1", Some(50), "observation");
    let request = PolicyRequest::decode(frame, "session", 0).unwrap();
    let reply = tokio::time::timeout(BUDGET, request.predict(Client::new(channel), BUDGET))
        .await
        .expect("the request's budget must bound the whole call");
    let (_, _, status, _): (&str, &str, &str, &serde_bytes::Bytes) =
        rmp_serde::from_slice(&reply.data).unwrap();
    assert_eq!(status, "deadline_exceeded");
}

#[tokio::test]
async fn a_reply_for_another_request_closes_the_session() {
    let (client, _) = replica(b"a", 1).await;
    let frame = tagged("request-1", None, "wrong-id");
    let request = PolicyRequest::decode(frame, "session", 0).unwrap();
    let reply = request.predict(client, BUDGET).await;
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

#[tokio::test]
async fn a_pool_needs_distinct_schedulers_and_a_model_name() {
    let build = |urls: &[&str], model: &str| {
        let specs = urls
            .iter()
            .map(|url| DirectEngineSpec {
                url: url.to_string(),
            })
            .collect();
        direct_pool(specs, "namespace".into(), Some(model.into()))
    };
    let (pools, _) = build(&["http://b:1", "http://a:1"], "test").ok().unwrap();
    assert_eq!(pools[0].url, "policy-scheduler:http://a:1,http://b:1");
    assert!(build(&["http://a:1", "http://a:1"], "test").is_err());
    assert!(build(&[], "test").is_err());
    assert!(build(&["http://a:1"], "").is_err());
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
