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

/// A client whose every connection attempt is refused: a call on it fails as unavailable.
fn down() -> Client {
    let connector = tower::service_fn(|_: tonic::transport::Uri| async {
        let refused = std::io::Error::from(std::io::ErrorKind::ConnectionRefused);
        Err::<hyper_util::rt::TokioIo<tokio::net::TcpStream>, _>(refused)
    });
    Client::new(Endpoint::from_static("http://replica").connect_with_connector_lazy(connector))
}

/// A probe that answers with `estimate` after `delay` milliseconds, or never answers.
async fn scripted(order: usize, replica: &Replica, answer: Option<(u64, u64)>) -> Probe<'_> {
    let Some((delay, estimate)) = answer else {
        return std::future::pending().await;
    };
    tokio::time::sleep(Duration::from_millis(delay)).await;
    let info = PolicyInfo {
        model: "test".into(),
        max_batch: 2,
        estimated_finish_ms: estimate,
        // Tells a test which replica was selected.
        queued: order as u64,
        ..Default::default()
    };
    (order, replica, Ok(info))
}

/// Which replica selection picks, by its place in the rotation, and how long it took, for
/// probes that answer as `answers` scripts them: `(delay, estimate)` in milliseconds.
async fn selected(answers: &[Option<(u64, u64)>]) -> (u64, Duration) {
    // The probes are scripted, so no client is dialed.
    let policy = pool("test", answers.iter().map(|_| down()).collect());
    let probes = policy
        .replicas
        .iter()
        .zip(answers)
        .enumerate()
        .map(|(order, (replica, answer))| scripted(order, replica, *answer))
        .collect();
    let started = tokio::time::Instant::now();
    let (_, info) = policy.select_from(probes).await.unwrap();
    (info.queued, started.elapsed())
}

#[tokio::test(start_paused = true)]
async fn selection_takes_the_shortest_estimate_and_keeps_rotation_order_for_ties() {
    assert_eq!(selected(&[Some((1, 1)), Some((1, 20))]).await.0, 0);
    assert_eq!(selected(&[Some((1, 100)), Some((1, 20))]).await.0, 1);
    // With equal estimates the first in rotation wins, whichever of them answers first.
    assert_eq!(selected(&[Some((5, 7)), Some((1, 7))]).await.0, 0);
    assert_eq!(selected(&[Some((1, 7)), Some((5, 7))]).await.0, 0);
}

#[tokio::test(start_paused = true)]
async fn selection_waits_one_grace_period_after_the_first_answer() {
    let grace = SELECT_GRACE.as_millis() as u64;
    let after_first = Duration::from_millis(5) + SELECT_GRACE;
    // The first replica never answers. Selection ends one grace period after the second
    // answers, and takes the third, which answered inside it with a shorter estimate.
    let stalled = [None, Some((5, 20)), Some((40, 3))];
    assert_eq!(selected(&stalled).await, (2, after_first));
    // An answer after the grace period is not considered, however short its estimate.
    let late = [Some((5, 20)), Some((5 + grace + 1, 3))];
    assert_eq!(selected(&late).await, (0, after_first));
}

#[tokio::test]
async fn open_sessions_stay_on_their_replica_until_the_pool_is_withdrawn() {
    let (a, estimate) = replica(b"a", 1).await;
    let (b, _) = replica(b"b", 20).await;
    let policy = pool("test", vec![a, b]);
    let input = || {
        Context::new(RequestStream::new(Box::pin(futures::stream::iter([
            ActionFrame::binary(vec![0x80]),
        ]))))
    };
    // The metadata and each action name the replica that sent them. Which replica a
    // session opens on is the selection tests' subject; here it only has to stay there.
    let mut existing = policy.generate(input()).await.unwrap();
    let replica = existing.next().await.unwrap().0.data.unwrap().data;
    estimate.store(100, Ordering::Relaxed);
    let mut next = policy.generate(input()).await.unwrap();
    assert!(next.next().await.is_some());
    assert_eq!(existing.next().await.unwrap().0.data.unwrap().data, replica);
    policy.cleanup().await.unwrap();
    let stopped = next.next().await.unwrap().0.data.unwrap();
    assert_eq!(
        (stopped.kind, stopped.code),
        (ActionFrameKind::Close, Some(1012))
    );
    assert!(next.next().await.is_none());
    assert!(policy.generate(input()).await.is_err());
}

#[tokio::test(start_paused = true)]
async fn the_pool_is_lost_after_consecutive_failed_health_rounds_only() {
    // One failed round, two served rounds, then failed rounds only.
    let mut served = [false, true, true]
        .into_iter()
        .chain(std::iter::repeat(false));
    let started = tokio::time::Instant::now();
    lost_after(|| {
        let served = served.next().unwrap();
        async move {
            match served {
                true => Ok(()),
                false => Err(cannot_connect("no scheduler serves")),
            }
        }
    })
    .await;
    // Rounds four to six are the first three failed rounds in a row. The pool would be
    // lost in round one without the count, and in round five if a served round did not
    // reset it.
    assert_eq!(started.elapsed(), HEALTH_CHECK_INTERVAL * 6);
}

#[tokio::test]
async fn a_health_round_fails_only_when_no_replica_serves() {
    let (serving, estimate) = replica(b"a", 1).await;
    let policy = pool("test", vec![down(), serving]);
    policy.check().await.unwrap();

    estimate.store(DOWN, Ordering::Relaxed);
    let error = policy.check().await.unwrap_err().to_string();
    assert!(error.contains("replica-0: Unavailable"), "{error}");
    assert!(error.contains("replica-1: Unavailable: down"), "{error}");
}

#[tokio::test]
async fn a_pool_that_cannot_serve_says_why_for_each_replica() {
    let (other_model, _) = replica(b"a", 1).await;
    let error = pool("robot-policy", vec![other_model, down()])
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
    let request = PolicyRequest::decode(ActionFrame::binary(vec![0x80]), "session", 0).unwrap();
    let reply = request.predict(down(), BUDGET).await;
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

/// A session over `frames`, past its metadata frame.
async fn session(policy: &Policy, frames: [ActionFrame; 2]) -> ManyOut<ActionResponse> {
    let frames = futures::stream::iter(frames);
    let mut session = policy
        .generate(Context::new(RequestStream::new(Box::pin(frames))))
        .await
        .unwrap();
    let metadata = session.next().await.unwrap().0.data.unwrap();
    assert_eq!(metadata.data.as_ref(), b"a", "metadata comes first");
    session
}

#[tokio::test]
async fn a_rejected_frame_waits_for_earlier_stock_replies() {
    let (client, _) = replica(b"a", 1).await;
    let policy = pool("test", vec![client]);
    let rejected = ActionFrame::text("not MessagePack");
    let mut session = session(&policy, [stock("slow"), rejected]).await;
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
    let (client, _) = replica(b"a", 1).await;
    let policy = pool("test", vec![client]);
    // The scheduler never answers the observation; its reply could not be sent anyway.
    let close = ActionFrame::close(Some(1000), None);
    let mut session = session(&policy, [stock("hang"), close]).await;
    let ended = tokio::time::timeout(Duration::from_secs(1), session.next())
        .await
        .expect("a client Close must not wait for a stock reply");
    assert_eq!(ended.unwrap().0.data.unwrap().kind, ActionFrameKind::Close);
    assert!(session.next().await.is_none());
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
    // Two spellings of one address.
    assert!(build(&["http://a:1", "grpc://a:1"], "test").is_err());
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
