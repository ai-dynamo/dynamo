// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One upstream policy WebSocket per frontend action stream.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use anyhow::Context as _;
use async_stream::stream;
use dynamo_frontend_protocols::types::{ActionFrame, ActionFrameKind, ActionResponse};
use dynamo_protocols::experimental::openpi::PolicyServerConfig;
use dynamo_runtime::engine::{
    AsyncEngine, AsyncEngineContextProvider, ResponseStream, async_trait,
};
use dynamo_runtime::error::{DynamoError, ErrorType};
use dynamo_runtime::pipeline::{ManyIn, ManyOut};
use dynamo_runtime::protocols::maybe_error::MaybeError;
use futures::{Sink, SinkExt, Stream, StreamExt};
use tokio::net::TcpStream;
use tokio::sync::{Notify, oneshot};
use tokio::time::timeout;
use tokio_rustls::rustls;
use tokio_tungstenite::{
    Connector, MaybeTlsStream, WebSocketStream, connect_async_tls_with_config,
    tungstenite::{Error as WebSocketError, Message, protocol::CloseFrame},
};
use tracing::Instrument;
use url::Url;

use super::error;

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const HEALTH_CHECK_INTERVAL: Duration = Duration::from_secs(5);
const SOCKET_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
const CLOSE_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

fn cancelled() -> DynamoError {
    error(ErrorType::Cancelled, "OpenPI client disconnected")
}

fn policy_close(close: Option<CloseFrame>) -> ActionResponse {
    let (code, reason) = close
        .map(|close| (u16::from(close.code), close.reason.to_string()))
        .unzip();
    ActionResponse::from_data(ActionFrame {
        kind: ActionFrameKind::Close,
        data: Default::default(),
        code,
        reason,
    })
}

/// Drive client writes independently, including while the frontend is blocked sending a reply.
async fn write_requests(
    mut requests: impl Stream<Item = ActionFrame> + Unpin,
    mut sink: impl Sink<Message, Error = WebSocketError> + Unpin,
    context: dynamo_runtime::engine::Context,
    wait_for_close: oneshot::Receiver<()>,
) -> Result<(), DynamoError> {
    let forward = async {
        while let Some(frame) = requests.next().await {
            let message = match frame.kind {
                ActionFrameKind::Binary => Message::Binary(frame.data),
                ActionFrameKind::Text => Message::Text(frame.data.try_into().map_err(|_| {
                    error(
                        ErrorType::InvalidRequest,
                        "invalid UTF-8 in OpenPI client text",
                    )
                })?),
                ActionFrameKind::Close => {
                    // Mark the initiator before sending: the peer may echo this immediately.
                    context.mark_client_disconnected();
                    return Ok(frame.code.map(|code| CloseFrame {
                        code: code.into(),
                        reason: frame.reason.unwrap_or_default().into(),
                    }));
                }
            };
            timeout(SOCKET_WRITE_TIMEOUT, sink.send(message))
                .await
                .map_err(|_| error(ErrorType::ResponseTimeout, "OpenPI engine write timed out"))?
                .map_err(|cause| {
                    error(
                        ErrorType::Disconnected,
                        format!("OpenPI engine write failed: {cause}"),
                    )
                })?;
        }
        Ok::<_, DynamoError>(None)
    };
    let close = tokio::select! {
        biased;
        peer = wait_for_close => {
            if peer.is_ok() {
                // Tungstenite queued the echo when the reader received the close.
                let _ = timeout(CLOSE_DRAIN_TIMEOUT, sink.flush()).await;
                return Ok(());
            }
            None // The consumer dropped the response stream.
        }
        _ = context.stopped() => None,
        close = forward => close?,
    };
    let _ = timeout(CLOSE_DRAIN_TIMEOUT, sink.send(Message::Close(close))).await;
    Ok::<_, DynamoError>(())
}

pub(crate) struct DirectOpenPiEngine {
    url: Url,
    connector: Connector,
    check_health: Notify,
    /// Also gate dispatches made against a stale discovery snapshot.
    pub(super) ready: AtomicBool,
}

impl DirectOpenPiEngine {
    pub(crate) fn new(url: &Url) -> anyhow::Result<Self> {
        let connector = match url.scheme() {
            "ws" => Connector::Plain,
            "wss" => {
                let roots = rustls::RootCertStore::from_iter(
                    webpki_roots::TLS_SERVER_ROOTS.iter().cloned(),
                );
                let config = rustls::ClientConfig::builder_with_provider(Arc::new(
                    rustls::crypto::ring::default_provider(),
                ))
                .with_safe_default_protocol_versions()?
                .with_root_certificates(roots)
                .with_no_client_auth();
                Connector::Rustls(Arc::new(config))
            }
            _ => anyhow::bail!("OpenPI engine requires a ws:// or wss:// URL"),
        };
        Ok(Self {
            url: url.clone(),
            connector,
            check_health: Notify::new(),
            ready: AtomicBool::new(false),
        })
    }

    async fn connect(&self) -> Result<WebSocketStream<MaybeTlsStream<TcpStream>>, DynamoError> {
        let connect = connect_async_tls_with_config(
            self.url.as_str(),
            None,
            true,
            Some(self.connector.clone()),
        );
        let (socket, _) = timeout(HANDSHAKE_TIMEOUT, connect)
            .await
            .map_err(|_| {
                error(
                    ErrorType::ConnectionTimeout,
                    "OpenPI engine handshake timed out",
                )
            })?
            .map_err(|cause| {
                error(
                    ErrorType::CannotConnect,
                    format!("OpenPI engine handshake failed: {cause}"),
                )
            })?;
        Ok(socket)
    }

    pub(crate) async fn probe(&self) -> Result<(), DynamoError> {
        let probe = async {
            let mut socket = self.connect().await?;
            let metadata = loop {
                match socket
                    .next()
                    .await
                    .context("engine closed before metadata")??
                {
                    Message::Ping(_) | Message::Pong(_) => continue,
                    Message::Binary(data) => break data,
                    _ => anyhow::bail!("expected binary OpenPI metadata"),
                }
            };
            let result = PolicyServerConfig::decode(&metadata).context("invalid OpenPI metadata");
            let _ = socket.close(None).await;
            result.map(|_| ())
        };
        timeout(HANDSHAKE_TIMEOUT, probe)
            .await
            .map_err(|_| {
                error(
                    ErrorType::ConnectionTimeout,
                    "OpenPI metadata probe timed out",
                )
            })?
            .map_err(|cause| {
                error(
                    ErrorType::WorkerUnavailable,
                    format!("OpenPI readiness probe: {cause:#}"),
                )
            })
    }

    pub(crate) async fn engine_lost(&self) -> DynamoError {
        loop {
            tokio::select! {
                _ = tokio::time::sleep(HEALTH_CHECK_INTERVAL) => {}
                _ = self.check_health.notified() => {}
            }
            if let Err(lost) = self.probe().await {
                return lost;
            }
        }
    }
}

#[async_trait]
impl AsyncEngine<ManyIn<ActionFrame>, ManyOut<ActionResponse>, anyhow::Error>
    for DirectOpenPiEngine
{
    async fn generate(
        &self,
        input: ManyIn<ActionFrame>,
    ) -> anyhow::Result<ManyOut<ActionResponse>> {
        let (requests, context) = input.into_parts();
        let requests = requests.take().context("missing OpenPI request stream")?;
        let context = context.context();
        let socket = tokio::select! {
            biased;
            _ = context.stopped() => return Err(cancelled().into()),
            result = self.connect() => result.inspect_err(|_| self.check_health.notify_one())?,
        };
        let (sink, mut source) = socket.split();
        let (peer_closed, wait_for_close) = oneshot::channel();

        // A backpressured write must not block server-first metadata or a peer close.
        let mut writer = tokio::spawn(
            write_requests(requests, sink, context.clone(), wait_for_close).in_current_span(),
        );

        let reader_context = context.clone();
        let output = stream! {
            let client_closed = || reader_context.is_client_disconnected() || reader_context.is_stopped();
            let failure = loop {
                let message = tokio::select! {
                    result = &mut writer => break match result {
                        Ok(Ok(())) => cancelled(),
                        Ok(Err(error)) => error,
                        Err(_) => error(ErrorType::Internal, "OpenPI engine writer task failed"),
                    },
                    message = source.next() => message,
                };
                let frame = match message {
                    Some(Ok(Message::Binary(data))) => ActionFrame::binary(data),
                    Some(Ok(Message::Text(text))) => ActionFrame::text(text),
                    Some(Ok(Message::Close(close))) => {
                        let _ = peer_closed.send(());
                        if client_closed() { break cancelled(); }
                        yield policy_close(close);
                        return;
                    }
                    // Tungstenite handles ping/pong on this hop.
                    Some(Ok(_)) => continue,
                    Some(Err(cause)) => break error(ErrorType::Disconnected, format!("OpenPI engine read failed: {cause}")),
                    None => break error(ErrorType::Disconnected, "OpenPI engine ended without a close frame"),
                };
                yield ActionResponse::from_data(frame);
            };
            yield ActionResponse::from_err(if client_closed() { cancelled() } else { failure });
        };
        Ok(ResponseStream::new(Box::pin(output), context))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_failed_websocket_upgrade_reports_a_connection_fault() {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let url = Url::parse(&format!("ws://{}", listener.local_addr().unwrap())).unwrap();
        let engine = DirectOpenPiEngine::new(&url).unwrap();
        let refuse = async { drop(listener.accept().await.unwrap()) };
        let (result, ()) = tokio::join!(engine.connect(), refuse);
        assert_eq!(result.unwrap_err().error_type(), ErrorType::CannotConnect);
    }

    #[tokio::test]
    async fn client_close_forwards_its_code_and_reason_and_marks_cancellation() {
        let input = futures::stream::iter([ActionFrame {
            kind: ActionFrameKind::Close,
            data: Default::default(),
            code: Some(4001),
            reason: Some("client finished".into()),
        }]);
        let context = dynamo_runtime::pipeline::Context::new(()).context();
        let (_peer, wait_for_close) = oneshot::channel();
        let (sink, mut messages) = futures::channel::mpsc::unbounded();
        let sink = sink.sink_map_err(|_| WebSocketError::ConnectionClosed);
        write_requests(input, sink, context.clone(), wait_for_close)
            .await
            .unwrap();
        assert!(context.is_client_disconnected());
        assert!(!context.is_stopped());
        let Some(Message::Close(Some(close))) = messages.next().await else {
            panic!("expected a close frame")
        };
        assert_eq!(u16::from(close.code), 4001);
        assert_eq!(close.reason.as_str(), "client finished");
    }

    #[tokio::test]
    async fn dropping_the_reader_stops_a_writer_with_an_idle_client() {
        let context = dynamo_runtime::pipeline::Context::new(()).context();
        let (peer, wait_for_close) = oneshot::channel();
        let (sink, mut messages) = futures::channel::mpsc::unbounded();
        let sink = sink.sink_map_err(|_| WebSocketError::ConnectionClosed);
        drop(peer);
        write_requests(futures::stream::pending(), sink, context, wait_for_close)
            .await
            .unwrap();
        assert_eq!(messages.next().await, Some(Message::Close(None)));
        assert_eq!(messages.next().await, None);
    }

    #[tokio::test]
    async fn a_broken_engine_write_reports_a_transport_fault() {
        let input = futures::stream::iter([ActionFrame::binary(vec![42])]);
        let context = dynamo_runtime::pipeline::Context::new(()).context();
        let (_peer, wait_for_close) = oneshot::channel();
        let sink =
            futures::sink::unfold((), |(), _| async { Err(WebSocketError::ConnectionClosed) });
        let failure = write_requests(input, Box::pin(sink), context, wait_for_close)
            .await
            .unwrap_err();
        assert_eq!(failure.error_type(), ErrorType::Disconnected);
    }

    #[test]
    fn policy_close_preserves_the_wire_code_reason_and_empty_status() {
        let response = policy_close(Some(CloseFrame {
            code: 4001.into(),
            reason: "policy reason".into(),
        }));
        let frame = response.0.data.unwrap();
        assert_eq!(frame.code, Some(4001));
        assert_eq!(frame.reason.as_deref(), Some("policy reason"));
        let empty = policy_close(None).0.data.unwrap();
        assert_eq!(empty.code, None);
        assert_eq!(empty.reason, None);
    }
}
