// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

use async_stream::stream;
use dynamo_runtime::engine::{AsyncEngine, ResponseStream, async_trait};
use dynamo_runtime::pipeline::{ManyIn, ManyOut};
use dynamo_runtime::protocols::annotated::Annotated;

use super::*;

/// A scripted policy worker: sends a handshake, echoes every binary frame, and
/// reacts to text commands (`close` closes with a code, `fail` errors, `bye`
/// ends the stream).
struct ScriptedWorker {
    contexts: Mutex<Vec<dynamo_runtime::engine::Context>>,
    client_close: Arc<Mutex<Option<ActionFrame>>>,
    finished: Arc<AtomicBool>,
}

impl ScriptedWorker {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            contexts: Mutex::new(Vec::new()),
            client_close: Default::default(),
            finished: Default::default(),
        })
    }
}

#[async_trait]
impl AsyncEngine<ManyIn<ActionFrame>, ManyOut<ActionResponse>, anyhow::Error> for ScriptedWorker {
    async fn generate(
        &self,
        input: ManyIn<ActionFrame>,
    ) -> anyhow::Result<ManyOut<ActionResponse>> {
        let context = input.context();
        self.contexts.lock().unwrap().push(context.clone());
        let (requests, _) = input.into_parts();
        let mut requests = requests.take().expect("request stream taken once");
        let client_close = self.client_close.clone();
        let finished = self.finished.clone();
        let worker_context = context.clone();
        let output = stream! {
            yield ActionResponse::from_data(ActionFrame::binary(b"handshake".to_vec()));
            while let Some(frame) = requests.next().await {
                match (frame.kind, frame.data.as_ref()) {
                    (ActionFrameKind::Binary, data) => {
                        let mut reply = b"echo:".to_vec();
                        reply.extend_from_slice(data);
                        yield ActionResponse::from_data(ActionFrame::binary(reply));
                    }
                    (ActionFrameKind::Text, b"close") => {
                        let mut terminal = Annotated::from_error("policy failure");
                        terminal.data = Some(ActionFrame {
                            kind: ActionFrameKind::Close,
                            data: Default::default(),
                            code: Some(4000),
                            reason: Some("policy closed".to_string()),
                        });
                        yield ActionResponse(terminal);
                        finished.store(true, Ordering::SeqCst);
                        return;
                    }
                    (ActionFrameKind::Text, b"fail") => {
                        yield ActionResponse(Annotated::from_error("worker failure"));
                        return;
                    }
                    (ActionFrameKind::Text, b"bye") => return,
                    (ActionFrameKind::Text, data) => {
                        yield ActionResponse::from_data(ActionFrame::text(data.to_vec()));
                    }
                    (ActionFrameKind::Close, _) => {
                        assert!(worker_context.is_client_disconnected());
                        assert!(!worker_context.is_stopped());
                        *client_close.lock().unwrap() = Some(frame);
                        assert!(requests.next().await.is_none());
                        finished.store(true, Ordering::SeqCst);
                        return;
                    }
                }
            }
        };
        Ok(ResponseStream::new(Box::pin(output), context))
    }
}

async fn with_relay_timeout<T>(future: impl Future<Output = T>) -> T {
    timeout(CLOSE_DRAIN_TIMEOUT + Duration::from_secs(1), future)
        .await
        .expect("relay did not finish")
}

/// Run `relay` over scripted client messages; the socket stays open after them
/// unless `then_close` ends it. Returns the close frame and what was written.
async fn run_relay(
    engine: ActionBidirectionalEngine,
    client: Vec<Message>,
    then_close: bool,
) -> (Option<Message>, Vec<Message>) {
    let written = Arc::new(Mutex::new(Vec::new()));
    let sink_written = written.clone();
    let outgoing = futures::sink::unfold((), move |(), message: Message| {
        let written = sink_written.clone();
        async move {
            written.lock().unwrap().push(message);
            Ok::<_, axum::Error>(())
        }
    });
    tokio::pin!(outgoing);
    let scripted = futures::stream::iter(client.into_iter().map(Ok));
    let close = with_relay_timeout(async {
        if then_close {
            let mut incoming = scripted;
            relay(&mut incoming, &mut outgoing, engine).await
        } else {
            let mut incoming = scripted.chain(futures::stream::pending());
            relay(&mut incoming, &mut outgoing, engine).await
        }
    })
    .await;
    let mut written = written.lock().unwrap().clone();
    let close = close.or_else(|| match written.last() {
        Some(Message::Close(_)) => written.pop(),
        _ => None,
    });
    (close, written)
}

fn close_parts(message: Option<Message>) -> Option<(u16, String)> {
    match message {
        Some(Message::Close(Some(frame))) => Some((frame.code, frame.reason.to_string())),
        Some(other) => panic!("expected a close frame, got {other:?}"),
        None => None,
    }
}

#[tokio::test]
async fn relays_frames_unchanged_in_order_until_the_worker_ends() {
    let (close, written) = run_relay(
        ScriptedWorker::new(),
        vec![
            Message::Binary(vec![0x81, 0xa1, 0x61, 0x01].into()),
            Message::Ping(Vec::new().into()),
            Message::Text("status".into()),
            Message::Binary(Vec::new().into()),
            Message::Text("bye".into()),
        ],
        false,
    )
    .await;
    // The worker ending its stream is a normal close (idle timeout, for one).
    assert_eq!(
        close_parts(close),
        Some((close_code::NORMAL, String::new()))
    );
    assert_eq!(
        written,
        vec![
            Message::Binary(b"handshake".to_vec().into()),
            Message::Binary(b"echo:\x81\xa1\x61\x01".to_vec().into()),
            Message::Text("status".into()),
            Message::Binary(b"echo:".to_vec().into()),
        ]
    );
}

#[tokio::test]
async fn worker_close_frame_sets_the_close_code_and_reason() {
    let worker = ScriptedWorker::new();
    let (close, written) =
        run_relay(worker.clone(), vec![Message::Text("close".into())], false).await;
    assert_eq!(
        close_parts(close),
        Some((4000, "policy closed".to_string()))
    );
    assert_eq!(written, vec![Message::Binary(b"handshake".to_vec().into())]);
    assert!(
        worker.finished.load(Ordering::SeqCst),
        "consume the terminal stream item"
    );
}

#[tokio::test]
async fn worker_stream_error_closes_with_internal_error() {
    let (close, _) = run_relay(
        ScriptedWorker::new(),
        vec![Message::Text("fail".into())],
        false,
    )
    .await;
    assert_eq!(
        close_parts(close),
        Some((close_code::ERROR, "worker stream failed".to_string()))
    );
}

#[tokio::test]
async fn client_disconnect_stops_the_worker() {
    let worker = ScriptedWorker::new();
    let (close, _) = run_relay(
        worker.clone(),
        vec![Message::Binary(b"obs".to_vec().into())],
        true,
    )
    .await;
    assert_eq!(close_parts(close), None);
    let contexts = worker.contexts.lock().unwrap();
    assert_eq!(contexts.len(), 1);
    assert!(
        contexts[0].is_stopped(),
        "worker must learn the client left"
    );
    assert!(
        contexts[0].is_client_disconnected(),
        "a connection that ends without a Close frame is a client disconnect"
    );
}

#[tokio::test]
async fn oversize_message_closes_with_1009_like_the_reference_server() {
    let oversize = axum::Error::new(WebSocketError::Capacity(CapacityError::MessageTooLong {
        size: MAX_CLIENT_MESSAGE_BYTES + 1,
        max_size: MAX_CLIENT_MESSAGE_BYTES,
    }));

    let outgoing = futures::sink::unfold((), |(), _: Message| async { Ok::<_, axum::Error>(()) });
    tokio::pin!(outgoing);
    let mut incoming = Box::pin(
        futures::stream::once(async move { Err::<Message, _>(oversize) })
            .chain(futures::stream::pending()),
    );
    let close =
        with_relay_timeout(relay(&mut incoming, &mut outgoing, ScriptedWorker::new())).await;
    assert_eq!(
        close_parts(close),
        Some((
            close_code::SIZE,
            "frame exceeds limit of 16777216 bytes".to_string()
        ))
    );
}

#[test]
fn shared_payload_keeps_worker_msgpack_wire_format() {
    let frame = ActionFrame::binary(vec![0, 255]);
    let wire = b"\x82\xa4kind\xa6binary\xa4data\xc4\x02\x00\xff";
    assert_eq!(rmp_serde::to_vec_named(&frame).unwrap(), wire);
    assert_eq!(rmp_serde::from_slice::<ActionFrame>(wire).unwrap(), frame);
}

#[tokio::test]
async fn client_close_reaches_the_worker_with_its_code_and_reason() {
    let worker = ScriptedWorker::new();
    let (reply, _) = run_relay(
        worker.clone(),
        vec![close_message(4001, "operator stopped")],
        false,
    )
    .await;
    assert!(reply.is_none()); // The socket acknowledges the client's Close automatically.
    let close = worker.client_close.lock().unwrap().take().unwrap();
    assert_eq!(close.kind, ActionFrameKind::Close);
    assert_eq!(close.code, Some(4001));
    assert_eq!(close.reason.as_deref(), Some("operator stopped"));
    assert!(worker.finished.load(Ordering::SeqCst));
}

enum StalledWorker {
    Connecting,
    AbandonsInput,
    HoldsInput,
}

#[async_trait]
impl AsyncEngine<ManyIn<ActionFrame>, ManyOut<ActionResponse>, anyhow::Error> for StalledWorker {
    async fn generate(
        &self,
        input: ManyIn<ActionFrame>,
    ) -> anyhow::Result<ManyOut<ActionResponse>> {
        if matches!(self, Self::Connecting) {
            std::future::pending::<()>().await;
        }
        let context = input.context();
        let stream = match self {
            Self::HoldsInput => futures::stream::once(async move {
                let _input = input;
                std::future::pending().await
            })
            .boxed(),
            _ => futures::stream::pending().boxed(),
        };
        Ok(ResponseStream::new(stream, context))
    }
}

#[tokio::test(start_paused = true)]
async fn disconnect_during_worker_setup_ends_the_session_immediately() {
    let start = tokio::time::Instant::now();
    let (close, written) = run_relay(
        Arc::new(StalledWorker::Connecting),
        vec![Message::Close(None)],
        false,
    )
    .await;
    assert!(close.is_none() && written.is_empty());
    assert_eq!(start.elapsed(), Duration::ZERO);
}

#[tokio::test(start_paused = true)]
async fn worker_that_abandons_input_must_finish_within_the_drain_timeout() {
    let start = tokio::time::Instant::now();
    let (close, _) = run_relay(Arc::new(StalledWorker::AbandonsInput), vec![], false).await;
    assert_eq!(
        close_parts(close),
        Some((close_code::ERROR, "worker stream did not finish".into()))
    );
    assert_eq!(start.elapsed(), CLOSE_DRAIN_TIMEOUT);

    let start = tokio::time::Instant::now();
    let (close, _) = run_relay(
        Arc::new(StalledWorker::AbandonsInput),
        vec![Message::Close(None)],
        false,
    )
    .await;
    assert!(close.is_none());
    assert_eq!(start.elapsed(), Duration::ZERO);
}

#[tokio::test(start_paused = true)]
async fn worker_that_never_reads_cannot_hide_a_disconnect_behind_a_full_queue() {
    let (close, _) = run_relay(
        Arc::new(StalledWorker::HoldsInput),
        vec![
            Message::Text("first".into()),
            Message::Text("second".into()),
            Message::Close(None),
        ],
        false,
    )
    .await;
    assert_eq!(
        close_parts(close),
        Some((close_code::ERROR, "worker input stalled".into()))
    );
}
