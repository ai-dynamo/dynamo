// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Relay opaque WebSocket messages over one routed frame stream.

use axum::extract::ws::{Message, Utf8Bytes, close_code};
use axum::http::StatusCode;
use dynamo_backend_common::experimental::frames::{RequestHead, call};
use dynamo_discovery::types::experimental::frames::{
    Frame, FrameKind, FrameResponse, FrameStreamEngine,
};
use dynamo_runtime::engine::AsyncEngineContextProvider;
use dynamo_runtime::pipeline::{Context, ManyOut, RequestStream};
use futures::{FutureExt, SinkExt, StreamExt};
use tokio::sync::mpsc;
use tokio::time::timeout;
use tokio_stream::wrappers::ReceiverStream;
use tokio_tungstenite::tungstenite::{Error as WebSocketError, error::CapacityError};

use super::{CLOSE_DRAIN_TIMEOUT, SOCKET_WRITE_TIMEOUT, StopGeneration, close_message};

pub(in crate::http::service) const MAX_CLIENT_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

pub(in crate::http::service) async fn relay<S, T>(
    ws_rx: &mut S,
    ws_tx: &mut T,
    engine: FrameStreamEngine,
    head: RequestHead,
) -> Option<Message>
where
    S: futures::Stream<Item = Result<Message, axum::Error>> + Unpin,
    T: futures::Sink<Message, Error = axum::Error> + Unpin,
{
    // Apply backpressure after one queued observation. Each may contain several images.
    let (req_tx, req_rx) = mpsc::channel::<Frame>(1);
    let input = Context::new(RequestStream::new(Box::pin(ReceiverStream::new(req_rx))));
    // Dropping this on any exit tells the worker the client is gone.
    let stop = StopGeneration(input.context());

    let open = async {
        let (reply, stream) = call(&engine, head, input).await?;
        anyhow::ensure!(
            reply.status == StatusCode::SWITCHING_PROTOCOLS,
            "worker refused WebSocket upgrade with status {}",
            reply.status
        );
        Ok(stream)
    };
    pump(ws_rx, ws_tx, req_tx, stop, open).await
}

/// The caller can open the upstream stream after the client WebSocket upgrade
/// (e.g. OpenPI) or pass a stream it opened before the upgrade.
pub(in crate::http::service) async fn pump<S, T>(
    ws_rx: &mut S,
    ws_tx: &mut T,
    req_tx: mpsc::Sender<Frame>,
    stop: StopGeneration,
    open: impl Future<Output = anyhow::Result<ManyOut<FrameResponse>>>,
) -> Option<Message>
where
    S: futures::Stream<Item = Result<Message, axum::Error>> + Unpin,
    T: futures::Sink<Message, Error = axum::Error> + Unpin,
{
    let (end, mut responses) = {
        let client = forward_client(ws_rx, req_tx);
        tokio::pin!(client);
        let mut responses = tokio::select! {
            biased;
            result = open => match result {
                Ok(stream) => stream,
                Err(error) => {
                    tracing::warn!(%error, "worker connection failed");
                    return Some(close_message(close_code::ERROR, "worker unavailable"));
                }
            },
            end = &mut client => return match end {
                RelayEnd::Done(close) => close,
                _ => None,
            },
        };
        let end = tokio::select! {
            end = &mut client => end,
            end = forward_responses(&mut responses, ws_tx) => end,
        };
        (end, responses)
    };
    match end {
        RelayEnd::Done(close) => close,
        RelayEnd::ClientGone => {
            // No Close frame to deliver: record the initiator, and returning stops the worker.
            stop.0.mark_client_disconnected();
            None
        }
        RelayEnd::WorkerClose(close) => {
            // Publish the close promptly and poll through EOF for the route outcome.
            let _ = timeout(CLOSE_DRAIN_TIMEOUT, async {
                tokio::join!(ws_tx.send(close), drain_responses(&mut responses))
            })
            .await;
            None
        }
        RelayEnd::ClientClose(requests, frame) => {
            // Record the initiator without stopping the transport that must deliver its Close.
            stop.0.mark_client_disconnected();
            if requests.is_closed() {
                // Record a terminal item that is already available, then release the session.
                let _ = drain_responses(&mut responses).now_or_never();
                return None;
            }
            // Tungstenite queues the peer's acknowledgement when it reads Close.
            let send_close = async move {
                let _ = requests.send(frame).await;
            };
            let _ = timeout(CLOSE_DRAIN_TIMEOUT, async {
                tokio::join!(ws_tx.flush(), send_close, drain_responses(&mut responses))
            })
            .await;
            None
        }
    }
}

enum RelayEnd {
    ClientClose(mpsc::Sender<Frame>, Frame),
    /// The client's connection ended without a Close frame.
    ClientGone,
    WorkerClose(Message),
    Done(Option<Message>),
}

async fn forward_client<S>(reader: &mut S, requests: mpsc::Sender<Frame>) -> RelayEnd
where
    S: futures::Stream<Item = Result<Message, axum::Error>> + Unpin,
{
    // Some workers drop their request stream before emitting their final response.
    let drain_deadline = async {
        requests.closed().await;
        tokio::time::sleep(CLOSE_DRAIN_TIMEOUT).await;
    };
    tokio::pin!(drain_deadline);
    loop {
        let msg = tokio::select! {
            biased;
            _ = &mut drain_deadline => return RelayEnd::Done(Some(close_message(
                close_code::ERROR, "worker stream did not finish",
            ))),
            msg = reader.next() => msg,
        };
        let frame = match msg {
            Some(Ok(Message::Binary(data))) => Frame::binary(data),
            Some(Ok(Message::Text(text))) => Frame::text(text),
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => continue,
            Some(Ok(Message::Close(close))) => {
                let (code, reason) = close.map(|c| (c.code, c.reason.to_string())).unzip();
                return RelayEnd::ClientClose(requests.clone(), Frame::close(code, reason));
            }
            Some(Err(error)) => {
                tracing::debug!(%error, "client socket error");
                // Matches only while this crate and axum share one tungstenite; see Cargo.toml.
                let oversized = matches!(
                    error.into_inner().downcast_ref::<WebSocketError>(),
                    Some(WebSocketError::Capacity(
                        CapacityError::MessageTooLong { .. }
                    ))
                );
                if !oversized {
                    return RelayEnd::ClientGone;
                }
                return RelayEnd::Done(Some(close_message(
                    close_code::SIZE,
                    &format!("frame exceeds limit of {MAX_CLIENT_MESSAGE_BYTES} bytes"),
                )));
            }
            None => return RelayEnd::ClientGone,
        };
        let sent = match requests.try_send(frame) {
            // While the queue is full we cannot read the next socket frame, including Close.
            Err(mpsc::error::TrySendError::Full(frame)) => {
                match timeout(SOCKET_WRITE_TIMEOUT, requests.send(frame)).await {
                    Ok(sent) => sent.is_ok(),
                    Err(_) => {
                        return RelayEnd::Done(Some(close_message(
                            close_code::ERROR,
                            "worker input stalled",
                        )));
                    }
                }
            }
            result => result.is_ok(),
        };
        if !sent {
            // The worker closed its input, so nothing takes this frame. `drain_deadline`
            // gives the worker `CLOSE_DRAIN_TIMEOUT` to finish its responses; keep reading
            // meanwhile, so that a client Close or disconnect still ends the session.
            tracing::debug!("frame dropped: the worker closed its input");
        }
    }
}

async fn forward_responses<T>(responses: &mut ManyOut<FrameResponse>, writer: &mut T) -> RelayEnd
where
    T: futures::Sink<Message, Error = axum::Error> + Unpin,
{
    while let Some(FrameResponse(annotated)) = responses.next().await {
        // A failing policy can supply its original Close alongside a typed route error.
        if (annotated.error.is_some() || annotated.is_error())
            && !annotated
                .data
                .as_ref()
                .is_some_and(|frame| frame.kind == FrameKind::Close)
        {
            tracing::warn!(error = ?annotated.error, "worker stream failed");
            return RelayEnd::WorkerClose(close_message(close_code::ERROR, "worker stream failed"));
        }
        let Some(frame) = annotated.data else {
            continue;
        };
        let message = match frame.kind {
            FrameKind::Binary => Message::Binary(frame.data),
            FrameKind::Text => match Utf8Bytes::try_from(frame.data) {
                Ok(text) => Message::Text(text),
                Err(_) => {
                    tracing::warn!("worker sent a non-UTF-8 text frame");
                    return RelayEnd::WorkerClose(close_message(
                        close_code::ERROR,
                        "worker stream failed",
                    ));
                }
            },
            FrameKind::Close => {
                return RelayEnd::WorkerClose(match frame.code {
                    Some(code) => close_message(code, frame.reason.as_deref().unwrap_or("")),
                    None => Message::Close(None),
                });
            }
        };
        if !matches!(
            timeout(SOCKET_WRITE_TIMEOUT, writer.send(message)).await,
            Ok(Ok(()))
        ) {
            return RelayEnd::Done(None);
        }
    }
    RelayEnd::Done(Some(close_message(close_code::NORMAL, "")))
}

async fn drain_responses(responses: &mut ManyOut<FrameResponse>) {
    while responses.next().await.is_some() {
        tokio::task::consume_budget().await;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };
    use std::time::Duration;

    use async_stream::stream;
    use dynamo_backend_common::experimental::frames::{
        RequestItem, ResponseHead, ResponseItem, join_response, split_request,
    };
    use dynamo_runtime::engine::{AsyncEngine, ResponseStream, async_trait};
    use dynamo_runtime::pipeline::{ManyIn, ManyOut};
    use dynamo_runtime::protocols::annotated::Annotated;

    use super::*;

    fn request_head() -> RequestHead {
        RequestHead::websocket("/test", "policy")
    }

    /// A scripted policy worker: sends a handshake, echoes every binary frame, and
    /// reacts to text commands (`close` closes with a code, `fail` errors, `bye`
    /// ends the stream).
    struct ScriptedWorker {
        reply: ResponseHead,
        contexts: Mutex<Vec<dynamo_runtime::engine::Context>>,
        client_close: Arc<Mutex<Option<Frame>>>,
        finished: Arc<AtomicBool>,
    }

    impl ScriptedWorker {
        fn new() -> Arc<Self> {
            Self::with_reply(ResponseHead::switching_protocols())
        }

        fn with_reply(reply: ResponseHead) -> Arc<Self> {
            Arc::new(Self {
                reply,
                contexts: Mutex::new(Vec::new()),
                client_close: Default::default(),
                finished: Default::default(),
            })
        }
    }

    #[async_trait]
    impl AsyncEngine<ManyIn<RequestItem>, ManyOut<ResponseItem>, anyhow::Error> for ScriptedWorker {
        async fn generate(
            &self,
            input: ManyIn<RequestItem>,
        ) -> anyhow::Result<ManyOut<ResponseItem>> {
            let (head, input) = split_request(input).await?;
            assert_eq!(head, request_head());
            let context = input.context();
            self.contexts.lock().unwrap().push(context.clone());
            let (requests, _) = input.into_parts();
            let mut requests = requests.take().expect("request stream taken once");
            let client_close = self.client_close.clone();
            let finished = self.finished.clone();
            let worker_context = context.clone();
            let output = stream! {
                yield FrameResponse::from_data(Frame::binary(b"handshake".to_vec()));
                while let Some(frame) = requests.next().await {
                    match (&frame.kind, frame.data.as_ref()) {
                        (FrameKind::Binary, data) => {
                            let mut reply = b"echo:".to_vec();
                            reply.extend_from_slice(data);
                            yield FrameResponse::from_data(Frame::binary(reply));
                        }
                        (FrameKind::Text, b"close") => {
                            let mut terminal = Annotated::from_error("policy failure");
                            terminal.data = Some(Frame {
                                kind: FrameKind::Close,
                                data: Default::default(),
                                code: Some(4000),
                                reason: Some("policy closed".to_string()),
                            });
                            yield FrameResponse(terminal);
                            finished.store(true, Ordering::SeqCst);
                            return;
                        }
                        (FrameKind::Text, b"fail") => {
                            yield FrameResponse(Annotated::from_error("worker failure"));
                            return;
                        }
                        (FrameKind::Text, b"bye") => return,
                        (FrameKind::Text, data) => {
                            yield FrameResponse::from_data(Frame::text(data.to_vec()));
                        }
                        (FrameKind::Close, _) => {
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
            Ok(join_response(
                self.reply.clone(),
                ResponseStream::new(Box::pin(output), context),
            ))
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
        engine: FrameStreamEngine,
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
                relay(&mut incoming, &mut outgoing, engine, request_head()).await
            } else {
                let mut incoming = scripted.chain(futures::stream::pending());
                relay(&mut incoming, &mut outgoing, engine, request_head()).await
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
    async fn rejected_upgrade_never_reaches_the_client_as_session_data() {
        let reply = ResponseHead {
            status: 403,
            headers: vec![],
        };
        let (close, written) = run_relay(ScriptedWorker::with_reply(reply), vec![], false).await;
        assert!(written.is_empty());
        assert_eq!(close_parts(close).unwrap().0, close_code::ERROR);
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

        let outgoing =
            futures::sink::unfold((), |(), _: Message| async { Ok::<_, axum::Error>(()) });
        tokio::pin!(outgoing);
        let mut incoming = Box::pin(
            futures::stream::once(async move { Err::<Message, _>(oversize) })
                .chain(futures::stream::pending()),
        );
        let close = with_relay_timeout(relay(
            &mut incoming,
            &mut outgoing,
            ScriptedWorker::new(),
            request_head(),
        ))
        .await;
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
        let frame = Frame::binary(vec![0, 255]);
        let wire = b"\x82\xa4kind\xa6binary\xa4data\xc4\x02\x00\xff";
        assert_eq!(rmp_serde::to_vec_named(&frame).unwrap(), wire);
        assert_eq!(rmp_serde::from_slice::<Frame>(wire).unwrap(), frame);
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
        assert_eq!(close.kind, FrameKind::Close);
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
    impl AsyncEngine<ManyIn<RequestItem>, ManyOut<ResponseItem>, anyhow::Error> for StalledWorker {
        async fn generate(
            &self,
            input: ManyIn<RequestItem>,
        ) -> anyhow::Result<ManyOut<ResponseItem>> {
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
            Ok(join_response(
                ResponseHead::switching_protocols(),
                ResponseStream::new(stream, context),
            ))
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
}
