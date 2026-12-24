// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use futures::{SinkExt, StreamExt};
use rustls::pki_types::ServerName;
use tokio::io::AsyncReadExt;
use tokio::{
    net::TcpStream,
    time::{self, Duration, Instant},
};
use tokio_rustls::TlsConnector;
use tokio_util::codec::{FramedRead, FramedWrite};

type BoxRead = Box<dyn tokio::io::AsyncRead + Unpin + Send>;
type BoxWrite = Box<dyn tokio::io::AsyncWrite + Unpin + Send>;

use prometheus::IntCounter;
use tracing::Instrument;

use super::{CallHomeHandshake, ControlMessage, TcpStreamConnectionInfo};
use crate::engine::AsyncEngineContext;
use crate::pipeline::network::{
    ConnectionInfo, StreamReceiver, StreamSender,
    codec::{TwoPartCodec, TwoPartMessage, TwoPartMessageType},
    tcp::StreamType,
};
use anyhow::{Context, Result, anyhow as error}; // Import SinkExt to use the `send` method

#[derive(Default)]
pub struct TcpClient {}

fn record_upstream_cancellation(context: &dyn AsyncEngineContext, signal: &'static str) {
    tracing::info!(
        target: "request_span",
        {
            request_id = context.id(),
            { "cancellation.signal" } = signal,
            { "cancellation.source" } = "upstream"
        },
        "request cancellation received"
    );
}

impl TcpClient {
    pub fn new(_worker_id: String) -> Self {
        TcpClient {}
    }

    async fn connect(address: &str) -> std::io::Result<TcpStream> {
        // try to connect to the address; retry with linear backoff if AddrNotAvailable
        let backoff = std::time::Duration::from_millis(200);
        loop {
            match TcpStream::connect(address).await {
                Ok(socket) => {
                    socket.set_nodelay(true)?;
                    return Ok(socket);
                }
                Err(e) => {
                    if e.kind() == std::io::ErrorKind::AddrNotAvailable {
                        tracing::warn!("retry warning: failed to connect: {:?}", e);
                        tokio::time::sleep(backoff).await;
                    } else {
                        return Err(e);
                    }
                }
            }
        }
    }

    /// Connect to `address` and return split, boxed read/write halves.
    /// When any TCP TLS env var is configured the connection is upgraded to TLS,
    /// using the process-global connector (built once from the environment).
    async fn connect_and_split(address: &str) -> anyhow::Result<(BoxRead, BoxWrite)> {
        Self::connect_and_split_with_connector(address, get_tls_connector()?.as_ref()).await
    }

    /// Like [`connect_and_split`], but with an explicitly supplied TLS connector
    /// instead of the process-global `OnceCell`. Lets tests drive the real client
    /// handshake + boxed-I/O path deterministically (the `OnceCell` can only be
    /// initialized once per process). Mirrors the request-plane client's
    /// `connect_with_connector`.
    async fn connect_and_split_with_connector(
        address: &str,
        connector: Option<&TlsConnector>,
    ) -> anyhow::Result<(BoxRead, BoxWrite)> {
        let stream = TcpClient::connect(address).await?;
        if let Some(connector) = connector {
            let server_name = tls_server_name(address)?;
            let tls_stream = tokio::time::timeout(
                crate::tls_utils::handshake_timeout(),
                connector.connect(server_name, stream),
            )
            .await
            .with_context(|| format!("TLS handshake timed out connecting to {address}"))?
            .with_context(|| format!("TLS handshake failed connecting to {address}"))?;
            let (r, w) = tokio::io::split(tls_stream);
            Ok((Box::new(r), Box::new(w)))
        } else {
            let (r, w) = tokio::io::split(stream);
            Ok((Box::new(r), Box::new(w)))
        }
    }

    pub async fn create_response_stream(
        context: Arc<dyn AsyncEngineContext>,
        info: ConnectionInfo,
        cancellation_counter: Option<IntCounter>,
    ) -> Result<StreamSender> {
        Self::create_response_stream_with_guard(context, info, cancellation_counter, None).await
    }

    pub(crate) async fn create_response_stream_with_guard(
        context: Arc<dyn AsyncEngineContext>,
        info: ConnectionInfo,
        cancellation_counter: Option<IntCounter>,
        writer_guard: Option<Arc<dyn Send + Sync>>,
    ) -> Result<StreamSender> {
        let info =
            TcpStreamConnectionInfo::try_from(info).context("tcp-stream-connection-info-error")?;
        tracing::trace!("Creating response stream for {:?}", info);

        if info.stream_type != StreamType::Response {
            return Err(error!(
                "Invalid stream type; TcpClient requires the stream type to be `response`; however {:?} was passed",
                info.stream_type
            ));
        }

        if info.context != context.id() {
            return Err(error!(
                "Invalid context; TcpClient requires the context to be {:?}; however {:?} was passed",
                context.id(),
                info.context
            ));
        }

        let (read_half, write_half) = TcpClient::connect_and_split(&info.address).await?;

        let framed_reader = FramedRead::new(read_half, TwoPartCodec::default());
        let mut framed_writer = FramedWrite::new(write_half, TwoPartCodec::default());

        // The reader watches the receiver lifetime to distinguish a live writer
        // from one that has already finished producing responses.
        let (alive_tx, alive_rx) = tokio::sync::oneshot::channel::<()>();

        let reader_span = tracing::Span::current();
        let reader_task = tokio::spawn(
            handle_reader(
                framed_reader,
                context.clone(),
                alive_tx,
                cancellation_counter,
            )
            .instrument(reader_span),
        );

        // transport specific handshake message
        let handshake = CallHomeHandshake {
            subject: info.subject.clone(),
            stream_type: StreamType::Response,
        };

        let handshake_bytes = match serde_json::to_vec(&handshake) {
            Ok(hb) => hb,
            Err(err) => {
                return Err(error!(
                    "create_response_stream: Error converting CallHomeHandshake to JSON array: {err:#}"
                ));
            }
        };
        let msg = TwoPartMessage::from_header(handshake_bytes.into());

        // issue the the first tcp handshake message
        framed_writer
            .send(msg)
            .await
            .map_err(|e| error!("failed to send handshake: {:?}", e))?;

        // set up the channel to send bytes to the transport layer
        let (bytes_tx, bytes_rx) = tokio::sync::mpsc::channel(64);

        let writer_context = context.clone();
        let writer_task = tokio::spawn(async move {
            let _writer_guard = writer_guard;
            handle_writer(framed_writer, bytes_rx, alive_rx, writer_context).await
        });

        let subject = info.subject.clone();
        let monitor_context = context;
        // Spawn the connection monitor; errors are already logged inside
        // wait_for_connection_tasks, so the Result is intentionally dropped.
        tokio::spawn(async move {
            let _ =
                wait_for_connection_tasks(reader_task, writer_task, monitor_context, None, subject)
                    .await;
        });

        Ok(StreamSender::for_response(bytes_tx))
    }

    /// Symmetric to [`Self::create_response_stream`] for the request-stream half:
    /// dial the upstream TCP server with `StreamType::Request`, then return a
    /// [`StreamReceiver`] that yields the data frames the upstream pushes down.
    ///
    /// The request stream is unidirectional after the handshake: the write half
    /// is dropped as soon as the `CallHomeHandshake` is sent, so the downstream
    /// never writes anything back (no `Sentinel` ack). The spawned reader task
    /// forwards `TwoPartMessage::DataOnly` payloads into the channel and
    /// translates `ControlMessage::Stop` / `Kill` into context cancellation;
    /// `ControlMessage::Sentinel` terminates the task cleanly. A TCP close
    /// before any `Sentinel` is treated as a truncated input (cancellation +
    /// `context.kill()`), and dropping the returned `StreamReceiver` also stops
    /// the task.
    pub async fn create_request_stream(
        context: Arc<dyn AsyncEngineContext>,
        info: ConnectionInfo,
        cancellation_counter: Option<IntCounter>,
    ) -> Result<StreamReceiver> {
        let info =
            TcpStreamConnectionInfo::try_from(info).context("tcp-stream-connection-info-error")?;
        tracing::trace!("Creating request stream for {:?}", info);

        if info.stream_type != StreamType::Request {
            return Err(error!(
                "Invalid stream type; TcpClient::create_request_stream requires the stream type to be `request`; however {:?} was passed",
                info.stream_type
            ));
        }

        if info.context != context.id() {
            return Err(error!(
                "Invalid context; TcpClient::create_request_stream requires the context to be {:?}; however {:?} was passed",
                context.id(),
                info.context
            ));
        }

        let (read_half, write_half) = TcpClient::connect_and_split(&info.address).await?;

        let framed_reader = FramedRead::new(read_half, TwoPartCodec::default());
        let mut framed_writer = FramedWrite::new(write_half, TwoPartCodec::default());

        let handshake = CallHomeHandshake {
            subject: info.subject.clone(),
            stream_type: StreamType::Request,
        };
        let handshake_bytes = serde_json::to_vec(&handshake).map_err(|err| {
            error!(
                "create_request_stream: Error converting CallHomeHandshake to JSON array: {err:#}"
            )
        })?;
        framed_writer
            .send(TwoPartMessage::from_header(handshake_bytes.into()))
            .await
            .map_err(|e| error!("failed to send request-stream handshake: {:?}", e))?;

        // Request stream is unidirectional after the handshake: the downstream
        // never writes again, so close the write half immediately.
        drop(framed_writer);

        let (bytes_tx, bytes_rx) = tokio::sync::mpsc::channel::<bytes::Bytes>(64);

        let reader_span = tracing::Span::current();
        tokio::spawn(
            handle_request_reader(framed_reader, bytes_tx, context, cancellation_counter)
                .instrument(reader_span),
        );

        Ok(StreamReceiver {
            rx: bytes_rx.into(),
        })
    }
}

/// Cached TCP TLS connector — built once from env vars on first TCP connection, reused for every
/// subsequent connection. `None` means plaintext; `Some(connector)` means TLS.
///
/// The connector itself is immutable after the first build (`rustls::ClientConfig` is cheaply
/// `Arc`-cloned per-connection). The client *identity* it presents still hot-reloads from disk via
/// `ReloadingCertifiedKey`, so rotating the client cert/key needs no restart; only the trust
/// anchors (CA / insecure flag) are fixed at first build and require a restart to change.
static TCP_TLS_CONNECTOR: once_cell::sync::OnceCell<Option<TlsConnector>> =
    once_cell::sync::OnceCell::new();

/// Return the process-wide `TlsConnector`, initialising it on first call.
///
/// Fails fast if any TLS env var is present but the configuration is incomplete
/// (e.g. cert without key, or client cert without CA / insecure flag).
fn get_tls_connector() -> anyhow::Result<&'static Option<TlsConnector>> {
    TCP_TLS_CONNECTOR.get_or_try_init(build_tls_connector_from_env)
}

fn build_tls_connector_from_env() -> anyhow::Result<Option<TlsConnector>> {
    use crate::config::environment_names::tcp_response_stream::tls as env;
    let ca_cert_path = std::env::var(env::DYN_TCP_TLS_CA_CERT_PATH).ok();
    let insecure = crate::config::env_is_truthy(env::DYN_TCP_TLS_INSECURE);
    let client_cert = std::env::var(env::DYN_TCP_TLS_CLIENT_CERT_PATH).ok();
    let client_key = std::env::var(env::DYN_TCP_TLS_CLIENT_KEY_PATH).ok();

    let tls_requested =
        ca_cert_path.is_some() || insecure || client_cert.is_some() || client_key.is_some();
    if !tls_requested {
        // Warn if the server side has TLS configured — a plaintext client connecting to a
        // TLS server will fail with an opaque framing error rather than a clear TLS error.
        let server_tls_set = std::env::var(env::DYN_TCP_TLS_CERT_PATH).is_ok();
        if server_tls_set {
            tracing::warn!(
                "TCP client is running in plaintext mode but {} is set. \
                 Set {} (or {} for dev) to enable client-side TLS.",
                env::DYN_TCP_TLS_CERT_PATH,
                env::DYN_TCP_TLS_CA_CERT_PATH,
                env::DYN_TCP_TLS_INSECURE,
            );
        }
        return Ok(None);
    }
    // Validate the client identity pair before the CA check so a lone cert/key
    // produces the accurate "set both" error rather than a misleading CA error.
    if client_cert.is_some() != client_key.is_some() {
        anyhow::bail!(
            "both {} and {} must be set together to present a client identity",
            env::DYN_TCP_TLS_CLIENT_CERT_PATH,
            env::DYN_TCP_TLS_CLIENT_KEY_PATH,
        );
    }
    if !insecure && ca_cert_path.is_none() {
        anyhow::bail!(
            "TCP TLS is enabled but {} is not set and {} is not true; \
             provide a CA cert or set insecure mode for development",
            env::DYN_TCP_TLS_CA_CERT_PATH,
            env::DYN_TCP_TLS_INSECURE,
        );
    }

    let tls_config = crate::tls_utils::client_tls_config(
        ca_cert_path.as_deref().map(std::path::Path::new),
        insecure,
        client_cert.as_deref().map(std::path::Path::new),
        client_key.as_deref().map(std::path::Path::new),
    )?;
    Ok(Some(TlsConnector::from(Arc::new(tls_config))))
}

/// Extract the TLS `ServerName` for an outbound connection.
///
/// Checks `DYN_TCP_TLS_SERVER_NAME` first (explicit override), then falls back
/// to the host part of `address`. Handles both IPv4 and IPv6 socket addresses.
fn tls_server_name(address: &str) -> anyhow::Result<ServerName<'static>> {
    use crate::config::environment_names::tcp_response_stream::tls as env;
    let name = std::env::var(env::DYN_TCP_TLS_SERVER_NAME).unwrap_or_else(|_| {
        // Parse as SocketAddr first — handles IPv6 like [::1]:443 correctly.
        if let Ok(sock_addr) = address.parse::<std::net::SocketAddr>() {
            sock_addr.ip().to_string()
        } else {
            // host:port string — strip the last colon-delimited segment.
            match address.rfind(':') {
                Some(pos) => address[..pos].to_owned(),
                None => address.to_owned(),
            }
        }
    });
    ServerName::try_from(name).map_err(|e| anyhow::anyhow!("invalid TLS server name: {e}"))
}

async fn handle_request_reader(
    mut framed_reader: FramedRead<BoxRead, TwoPartCodec>,
    bytes_tx: tokio::sync::mpsc::Sender<bytes::Bytes>,
    context: Arc<dyn AsyncEngineContext>,
    cancellation_counter: Option<IntCounter>,
) {
    let cancellation_seen = {
        // Keep cancellation and receiver-close notifications alive across frames instead of
        // rebuilding their watch/Notify state for every request-stream message.
        let killed = context.killed();
        let stopped = context.stopped();
        // The function explicitly drops `bytes_tx` after the loop, so let the persistent
        // `closed()` future borrow a stream-lifetime clone instead.
        let bytes_closed_tx = bytes_tx.clone();
        let bytes_closed = bytes_closed_tx.closed();
        tokio::pin!(killed, stopped, bytes_closed);

        // Only mark cancellation on fatal errors or explicit upstream cancellation.
        let mut cancellation_seen = false;
        loop {
            tokio::select! {
                biased;

                _ = &mut killed => {
                    tracing::trace!("context kill signal received on request stream; shutting down");
                    break;
                }

                _ = &mut stopped => {
                    tracing::trace!("context stop signal received on request stream; shutting down");
                    break;
                }

                // Downstream consumer dropped the StreamReceiver. Exit promptly
                // instead of staying parked on `framed_reader.next()` until the
                // socket closes — the data has nowhere to go. This is the consumer's
                // own choice, so it is not a cancellation (no kill, no count).
                _ = &mut bytes_closed => {
                    tracing::debug!("downstream consumer dropped; exiting request-stream reader");
                    break;
                }

                msg = framed_reader.next() => {
                    match msg {
                        Some(Ok(two_part_msg)) => match two_part_msg.into_message_type() {
                            TwoPartMessageType::HeaderOnly(header) => {
                                let ctrl = match serde_json::from_slice::<ControlMessage>(&header) {
                                    Ok(c) => c,
                                    Err(e) => {
                                        tracing::warn!(
                                            err = ?e,
                                            "invalid control message, closing connection"
                                        );
                                        cancellation_seen = true;
                                        context.kill();
                                        break;
                                    }
                                };
                                match ctrl {
                                    ControlMessage::Stop => {
                                        cancellation_seen = true;
                                        record_upstream_cancellation(context.as_ref(), "stop");
                                        context.stop();
                                        break;
                                    }
                                    ControlMessage::Kill => {
                                        cancellation_seen = true;
                                        record_upstream_cancellation(context.as_ref(), "kill");
                                        context.kill();
                                        break;
                                    }
                                    ControlMessage::Sentinel => {
                                        tracing::trace!("upstream signaled end of request stream");
                                        break;
                                    }
                                }
                            }
                            TwoPartMessageType::DataOnly(data) => {
                                if bytes_tx.send(data).await.is_err() {
                                    tracing::debug!("downstream consumer dropped; exiting request-stream reader");
                                    break;
                                }
                            }
                            _ => {
                                tracing::warn!("fatal error - unexpected message shape on request stream");
                                cancellation_seen = true;
                                context.kill();
                                break;
                            }
                        }
                        Some(Err(e)) => {
                            tracing::warn!("fatal error - failed to decode message on request stream: {e:?}");
                            cancellation_seen = true;
                            context.kill();
                            break;
                        }
                        None => {
                            // Socket closed before a Sentinel/Stop/Kill: the request
                            // input is truncated. Kill the context so the consumer
                            // sees an aborted stream rather than a clean end, and
                            // count it as a cancellation.
                            tracing::warn!("request stream closed by upstream before sentinel; treating as truncated");
                            cancellation_seen = true;
                            context.kill();
                            break;
                        }
                    }
                }
            }
        }

        // Leaving this scope drops the pinned `closed()` future and its sender clone
        // before the original sender below signals end-of-stream.
        cancellation_seen
    };

    if cancellation_seen && let Some(counter) = &cancellation_counter {
        counter.inc();
    }

    // Dropping bytes_tx closes the receiver side, signaling end-of-stream to the
    // engine consumer.
    drop(bytes_tx);
}

async fn wait_for_connection_tasks(
    reader_task: tokio::task::JoinHandle<FramedRead<BoxRead, TwoPartCodec>>,
    writer_task: tokio::task::JoinHandle<Result<FramedWrite<BoxWrite, TwoPartCodec>>>,
    context: Arc<dyn AsyncEngineContext>,
    peer_port: Option<u16>,
    subject: String,
) -> Result<()> {
    // Await the reader first and abort the writer on reader Err — the
    // writer parks on `bytes_rx.recv()` and won't wake on its own.
    let reader = match reader_task.await {
        Ok(reader) => reader,
        Err(reader_err) => {
            writer_task.abort();
            let _ = writer_task.await;
            tracing::error!(
                subject = %subject,
                peer_port = ?peer_port,
                err = ?reader_err,
                "reader task failed to join"
            );
            return Err(reader_err.into());
        }
    };

    match writer_task.await {
        Ok(Ok(_)) => {}
        Ok(Err(e)) => {
            tracing::error!(
                subject = %subject,
                peer_port = ?peer_port,
                err = ?e,
                "writer task returned error"
            );
            return Err(e);
        }
        Err(writer_err) => {
            tracing::error!(
                subject = %subject,
                peer_port = ?peer_port,
                err = ?writer_err,
                "writer task failed to join"
            );
            return Err(writer_err.into());
        }
    }

    // Drain the read half until the server closes the connection (FIN).
    // The write half is dropped above when the FramedWrite is discarded.
    let read_half = reader.into_inner();
    wait_for_server_shutdown(read_half, context).await
}

async fn wait_for_server_shutdown(
    mut reader: BoxRead,
    context: Arc<dyn AsyncEngineContext>,
) -> Result<()> {
    // `handle_writer` skips the closing sentinel on both `killed` and
    // `stopped`, so the server has nothing to react to in either case;
    // sitting in the read loop until the 10 s deadline would be dead time.
    if context.is_killed() || context.is_stopped() {
        tracing::debug!("stream context killed or stopped; skipping server FIN wait");
        return Ok(());
    }

    // Await the tcp server to shutdown the socket connection, bounded by a
    // timeout so normal sentinel shutdown cannot hang indefinitely.
    let mut buf = [0u8; 1024];
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let n = time::timeout_at(deadline, reader.read(&mut buf))
            .await
            .inspect_err(|_| {
                tracing::debug!("server did not close socket within the deadline");
            })?
            .inspect_err(|e| {
                tracing::debug!(err = ?e, "failed to read from stream");
            })?;
        if n == 0 {
            // Server has closed (FIN)
            break;
        }
    }

    Ok(())
}

/// Read peer controls and count an unexpected EOF that cancels a live request.
async fn handle_reader(
    framed_reader: FramedRead<BoxRead, TwoPartCodec>,
    context: Arc<dyn AsyncEngineContext>,
    alive_tx: tokio::sync::oneshot::Sender<()>,
    cancellation_counter: Option<IntCounter>,
) -> FramedRead<BoxRead, TwoPartCodec> {
    let mut framed_reader = framed_reader;
    let mut alive_tx = alive_tx;
    // Set on every cancellation arm; counted once after the loop.
    let mut cancellation_seen = false;
    loop {
        tokio::select! {
            msg = framed_reader.next() => {
                match msg {
                    Some(Ok(two_part_msg)) => {
                        match two_part_msg.optional_parts() {
                           (Some(bytes), None) => {
                                let msg = match serde_json::from_slice::<ControlMessage>(bytes) {
                                    Ok(msg) => msg,
                                    Err(e) => {
                                        tracing::warn!(
                                            err = ?e,
                                            "invalid control message, closing connection"
                                        );
                                        cancellation_seen = true;
                                        context.kill();
                                        break;
                                    }
                                };

                                // Stop/Kill intentionally do not `break`: the
                                // reader keeps running so a later Kill can
                                // upgrade an earlier Stop (and vice versa).
                                // The loop still exits promptly via the
                                // `alive_tx.closed()` arm once `handle_writer`
                                // reacts to `context.stop()` / `context.kill()`.
                                match msg {
                                    ControlMessage::Stop => {
                                        cancellation_seen = true;
                                        record_upstream_cancellation(context.as_ref(), "stop");
                                        context.stop();
                                    }
                                    ControlMessage::Kill => {
                                        cancellation_seen = true;
                                        record_upstream_cancellation(context.as_ref(), "kill");
                                        context.kill();
                                    }
                                    ControlMessage::Sentinel => {
                                        tracing::warn!(
                                            "unexpected sentinel on client reader, closing connection"
                                        );
                                        cancellation_seen = true;
                                        context.kill();
                                        break;
                                    }
                                }
                           }
                           _ => {
                                tracing::warn!(
                                    "unexpected non-control message on client reader, closing connection"
                                );
                                cancellation_seen = true;
                                context.kill();
                                break;
                           }
                        }
                    }
                    Some(Err(e)) => {
                        // Kill the engine context so the producer stops
                        // generating responses that can no longer be delivered.
                        tracing::warn!(err = ?e, "tcp stream read error, closing connection");
                        cancellation_seen = true;
                        context.kill();
                        break;
                    }
                    None => {
                        tracing::debug!("tcp stream closed by server");
                        if !alive_tx.is_closed() && !context.is_stopped() {
                            cancellation_seen = true;
                            record_upstream_cancellation(context.as_ref(), "eof");
                            context.kill();
                        }
                        break;
                    }
                }
            }
            _ = alive_tx.closed() => {
                break;
            }
        }
    }
    if cancellation_seen && let Some(counter) = &cancellation_counter {
        counter.inc();
    }
    framed_reader
}

/// Forward responses until the producer finishes or the context is cancelled.
async fn handle_writer(
    mut framed_writer: FramedWrite<BoxWrite, TwoPartCodec>,
    mut bytes_rx: tokio::sync::mpsc::Receiver<TwoPartMessage>,
    alive_rx: tokio::sync::oneshot::Receiver<()>,
    context: Arc<dyn AsyncEngineContext>,
) -> Result<FramedWrite<BoxWrite, TwoPartCodec>> {
    // Keep one cancellation future per stream. Recreating these futures for every queued
    // frame repeatedly clones the context's watch receivers and churns Notify state.
    let killed = context.killed();
    let stopped = context.stopped();
    tokio::pin!(killed, stopped);

    // Only send sentinel for normal channel closure
    let mut send_sentinel = true;

    loop {
        let msg = tokio::select! {
            biased;

            _ = &mut killed => {
                tracing::trace!("context kill signal received; shutting down");
                send_sentinel = false;
                break;
            }

            _ = &mut stopped => {
                tracing::trace!("context stop signal received; shutting down");
                send_sentinel = false;
                break;
            }

            msg = bytes_rx.recv() => {
                match msg {
                    Some(msg) => msg,
                    None => {
                        tracing::trace!("response channel closed; shutting down");
                        break;
                    }
                }
            }
        };

        if let Err(e) = framed_writer.send(msg).await {
            tracing::trace!(
                "failed to send message to network; possible disconnect: {:?}",
                e
            );
            send_sentinel = false;
            break;
        }
    }

    // Mark the writer finished before the peer can reply to Sentinel with FIN.
    drop(alive_rx);

    if send_sentinel {
        let message = serde_json::to_vec(&ControlMessage::Sentinel)?;
        let msg = TwoPartMessage::from_header(message.into());
        framed_writer.send(msg).await?;
    }

    Ok(framed_writer)
}

#[cfg(test)]
mod tests;
