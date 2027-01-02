// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::pipeline::context::Controller;
use crate::pipeline::network::tcp::test_utils::create_tcp_pair;
use crate::tls_utils::test_certs::{mtls_chain, self_signed_pair};
use bytes::Bytes;
use futures::StreamExt;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::{mpsc, oneshot};
use tokio_util::codec::FramedRead;
use tracing::field::{Field, Visit};
use tracing_subscriber::Layer;
use tracing_subscriber::layer::{Context as TraceContext, SubscriberExt};
use tracing_subscriber::registry::LookupSpan;

type CapturedCancellationEvent = (HashMap<String, String>, Option<String>);

#[derive(Default)]
struct CancellationEventCapture(Mutex<Vec<CapturedCancellationEvent>>);

struct EventFieldVisitor<'a>(&'a mut HashMap<String, String>);

impl Visit for EventFieldVisitor<'_> {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name().to_string(), value.to_string());
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.0
            .insert(field.name().to_string(), format!("{value:?}"));
    }
}

struct CancellationEventLayer(Arc<CancellationEventCapture>);

impl<S> Layer<S> for CancellationEventLayer
where
    S: tracing::Subscriber + for<'lookup> LookupSpan<'lookup>,
{
    fn on_event(&self, event: &tracing::Event<'_>, ctx: TraceContext<'_, S>) {
        if event.metadata().target() != "request_span" {
            return;
        }
        let mut fields = HashMap::new();
        event.record(&mut EventFieldVisitor(&mut fields));
        if fields
            .get("message")
            .is_none_or(|message| message.trim_matches('"') != "request cancellation received")
        {
            return;
        }
        let parent = ctx.event_span(event).map(|span| span.name().to_string());
        self.0.0.lock().unwrap().push((fields, parent));
    }
}

#[tokio::test]
async fn upstream_cancellation_event_is_parented_to_worker_request_span() {
    let captured = Arc::new(CancellationEventCapture::default());
    // Do not install a global LogTracer: other tests initialize logging.
    let _interest_guard = crate::test_utils::tracing_interest_guard();
    let _subscriber = tracing::subscriber::set_default(
        tracing_subscriber::registry().with(CancellationEventLayer(captured.clone())),
    );
    let controller = Arc::new(Controller::new("request-123".to_string()));
    let span = tracing::info_span!(target: "request_span", "handle_payload");

    async {
        record_upstream_cancellation(controller.as_ref(), "stop");
    }
    .instrument(span)
    .await;

    let events = captured.0.lock().unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(
        events[0].0.get("cancellation.signal").map(String::as_str),
        Some("stop")
    );
    assert_eq!(
        events[0].0.get("cancellation.source").map(String::as_str),
        Some("upstream")
    );
    assert_eq!(events[0].1.as_deref(), Some("handle_payload"));
}

struct WriterHarness {
    server: tokio::net::TcpStream,
    framed_writer: FramedWrite<BoxWrite, TwoPartCodec>,
    bytes_tx: mpsc::Sender<TwoPartMessage>,
    bytes_rx: mpsc::Receiver<TwoPartMessage>,
    alive_rx: oneshot::Receiver<()>,
    controller: Arc<Controller>,
}

/// Creates a reusable writer harness with paired TCP streams and test channels.
async fn writer_harness() -> WriterHarness {
    let (client, server) = create_tcp_pair().await;
    let (_, write_half) = tokio::io::split(client);
    let framed_writer = FramedWrite::new(Box::new(write_half) as BoxWrite, TwoPartCodec::default());

    let (bytes_tx, bytes_rx) = mpsc::channel(64);
    let (_, alive_rx) = oneshot::channel::<()>();
    let controller = Arc::new(Controller::default());

    WriterHarness {
        server,
        framed_writer,
        bytes_tx,
        bytes_rx,
        alive_rx,
        controller,
    }
}

async fn recv_msg(reader: &mut FramedRead<TcpStream, TwoPartCodec>) -> TwoPartMessage {
    reader
        .next()
        .await
        .expect("expected message")
        .expect("failed to decode message")
}

fn assert_data_only_message(msg: TwoPartMessage, expected: &[u8]) {
    let (header, data) = msg.optional_parts();
    assert!(header.is_none(), "data-only message should not have header");
    assert_eq!(
        data.expect("data payload missing").as_ref(),
        expected,
        "data payload should match"
    );
}

fn assert_header_only_message(msg: TwoPartMessage, expected: &[u8]) {
    let (header, data) = msg.optional_parts();
    assert!(data.is_none(), "header-only message should not carry data");
    assert_eq!(
        header.expect("header missing").as_ref(),
        expected,
        "header payload should match"
    );
}

fn assert_header_and_data_message(
    msg: TwoPartMessage,
    expected_header: &[u8],
    expected_data: &[u8],
) {
    let (header, data) = msg.optional_parts();
    assert_eq!(
        header.expect("header missing").as_ref(),
        expected_header,
        "header payload should match"
    );
    assert_eq!(
        data.expect("data missing").as_ref(),
        expected_data,
        "data payload should match"
    );
}

fn assert_sentinel_message(msg: TwoPartMessage) {
    let (header, data) = msg.optional_parts();
    assert!(data.is_none(), "sentinel should not include a data section");
    let expected_sentinel = serde_json::to_vec(&ControlMessage::Sentinel).unwrap();
    assert_eq!(
        header.expect("sentinel header missing").as_ref(),
        expected_sentinel.as_slice(),
        "sentinel header should match serialized ControlMessage::Sentinel"
    );
}

/// EOF cancels live requests once; an upstream Stop or Kill keeps its state.
#[tokio::test]
async fn test_peer_eof_cancels_idle_response_writer() {
    for control in [None, Some(ControlMessage::Stop), Some(ControlMessage::Kill)] {
        let (client, server) = create_tcp_pair().await;
        let (read_half, write_half) = tokio::io::split(client);
        let reader = FramedRead::new(Box::new(read_half) as BoxRead, TwoPartCodec::default());
        let writer = FramedWrite::new(Box::new(write_half) as BoxWrite, TwoPartCodec::default());
        let (bytes_tx, bytes_rx) = mpsc::channel(64);
        let (alive_tx, alive_rx) = oneshot::channel();
        let controller = Arc::new(Controller::default());
        let counter = IntCounter::new("tcp_peer_eof", "EOF regression").unwrap();
        let reader_task = tokio::spawn(handle_reader(
            reader,
            controller.clone(),
            alive_tx,
            Some(counter.clone()),
        ));
        let writer_task = tokio::spawn(handle_writer(
            writer,
            bytes_rx,
            alive_rx,
            controller.clone(),
        ));
        let mut server = FramedWrite::new(server, TwoPartCodec::default());
        if let Some(control) = &control {
            server.send(control_message(control)).await.unwrap();
        }
        server.close().await.unwrap();
        let mut server = server.into_inner();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            reader_task.await.unwrap();
            drop(writer_task.await.unwrap().unwrap());
            assert_eq!(
                server.read(&mut [0]).await.unwrap(),
                0,
                "control={control:?}"
            );
        })
        .await
        .unwrap_or_else(|_| panic!("peer EOF must wake an idle writer: control={control:?}"));
        assert_eq!(
            controller.is_killed(),
            !matches!(control, Some(ControlMessage::Stop)),
            "control={control:?}"
        );
        assert!(bytes_tx.is_closed(), "control={control:?}");
        assert_eq!(counter.get(), 1, "control={control:?}");
    }
}

/// A blocked socket send must not delay cancellation of the engine context.
#[tokio::test]
async fn test_peer_eof_cancels_context_during_blocked_send() {
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        let (client, mut peer) = tokio::io::duplex(1);
        let (read_half, write_half) = tokio::io::split(client);
        let reader = FramedRead::new(Box::new(read_half) as BoxRead, TwoPartCodec::default());
        let writer = FramedWrite::new(Box::new(write_half) as BoxWrite, TwoPartCodec::default());
        let (bytes_tx, bytes_rx) = mpsc::channel(1);
        let (alive_tx, alive_rx) = oneshot::channel();
        let controller = Arc::new(Controller::default());
        let counter = IntCounter::new("tcp_eof_during_send", "EOF regression").unwrap();
        let reader_task = tokio::spawn(handle_reader(
            reader,
            controller.clone(),
            alive_tx,
            Some(counter.clone()),
        ));
        let writer_task = tokio::spawn(handle_writer(
            writer,
            bytes_rx,
            alive_rx,
            controller.clone(),
        ));
        bytes_tx
            .send(TwoPartMessage::from_header(Bytes::from_static(b"response")))
            .await
            .unwrap();

        // The frame cannot fit in the one-byte buffer. Reading its first byte
        // proves the writer entered send; keep the peer's read half open.
        peer.read_exact(&mut [0]).await.unwrap();
        peer.shutdown().await.unwrap();
        reader_task.await.unwrap();
        assert!(controller.is_killed());
        assert_eq!(counter.get(), 1);

        drop(peer);
        writer_task.await.unwrap().unwrap();
    })
    .await
    .expect("reader must cancel without waiting for the socket send");
}

#[tokio::test]
async fn test_peer_eof_preserves_already_stopped_context() {
    let ReaderHarness {
        mut framed_server,
        framed_reader,
        alive_tx,
        alive_rx,
        controller,
    } = reader_harness().await;
    let counter = IntCounter::new("tcp_eof_after_stop", "EOF regression").unwrap();
    controller.stop();
    framed_server.close().await.unwrap();

    // Keep the writer's receiver alive so only the Stop guard can suppress Kill.
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        handle_reader(
            framed_reader,
            controller.clone(),
            alive_tx,
            Some(counter.clone()),
        ),
    )
    .await
    .expect("reader must exit on EOF");
    assert!(controller.is_stopped());
    assert!(!controller.is_killed());
    assert_eq!(counter.get(), 0);
    drop(alive_rx);
}

#[tokio::test]
async fn response_writer_retains_guard_while_socket_has_pending_output() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let context = Arc::new(Controller::default());
    let info: ConnectionInfo = TcpStreamConnectionInfo {
        address: listener.local_addr().unwrap().to_string(),
        subject: "drain-test".to_string(),
        context: context.id().to_string(),
        stream_type: StreamType::Response,
    }
    .into();
    let guard = Arc::new(());
    let sender =
        TcpClient::create_response_stream_with_guard(context, info, None, Some(guard.clone()))
            .await
            .unwrap();
    let (peer, _) = listener.accept().await.unwrap();

    // Larger than the loopback socket buffers, so dropping the publisher
    // while the peer is paused leaves the writer with pending output.
    let data = Bytes::from(vec![1; 16 * 1024 * 1024]);
    sender.send(data.clone()).await.unwrap();
    drop(sender);
    tokio::task::yield_now().await;
    assert_eq!(Arc::strong_count(&guard), 2);

    tokio::time::timeout(Duration::from_secs(5), async {
        let mut reader = FramedRead::new(peer, TwoPartCodec::default());
        recv_msg(&mut reader).await; // transport handshake
        assert_data_only_message(recv_msg(&mut reader).await, &data);
        assert_sentinel_message(recv_msg(&mut reader).await);
        while Arc::strong_count(&guard) != 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

/// A normally completed response stream sends Sentinel, receives the
/// server's FIN, and leaves the cancellation metric unchanged.
#[tokio::test]
async fn test_normal_response_stream_completion_does_not_count_cancellation() {
    let (client, server) = create_tcp_pair().await;
    let (read_half, write_half) = tokio::io::split(client);
    let framed_reader = FramedRead::new(Box::new(read_half) as BoxRead, TwoPartCodec::default());
    let framed_writer = FramedWrite::new(Box::new(write_half) as BoxWrite, TwoPartCodec::default());
    let (bytes_tx, bytes_rx) = mpsc::channel(64);
    let (alive_tx, alive_rx) = oneshot::channel::<()>();
    let controller = Arc::new(Controller::default());
    let cancellation_counter = IntCounter::new(
        "tcp_client_normal_completion_cancellations_test",
        "test cancellation counter",
    )
    .unwrap();

    let reader_context = controller.clone();
    let counter_clone = cancellation_counter.clone();
    let reader_task = tokio::spawn(async move {
        handle_reader(framed_reader, reader_context, alive_tx, Some(counter_clone)).await
    });
    let writer_context = controller.clone();
    let writer_task = tokio::spawn(async move {
        handle_writer(framed_writer, bytes_rx, alive_rx, writer_context).await
    });

    drop(bytes_tx);

    let mut server_reader = FramedRead::new(server, TwoPartCodec::default());
    let sentinel = recv_msg(&mut server_reader).await;
    assert_sentinel_message(sentinel);
    drop(server_reader);

    writer_task.await.unwrap().unwrap();
    reader_task.await.unwrap();

    assert!(
        !controller.is_stopped() && !controller.is_killed(),
        "normal response completion must not cancel the context"
    );
    assert_eq!(
        cancellation_counter.get(),
        0,
        "normal response completion must not increment the cancellation counter"
    );
}

/// Test that handle_writer does NOT send sentinel when context is killed
#[tokio::test]
async fn test_handle_writer_no_sentinel_on_context_killed() {
    let WriterHarness {
        mut server,
        framed_writer,
        bytes_rx,
        alive_rx,
        controller,
        ..
    } = writer_harness().await;

    // Kill the context
    controller.kill();

    let result = handle_writer(framed_writer, bytes_rx, alive_rx, controller).await;

    assert!(result.is_ok());

    // Drop the writer to close the connection, then try to read. Otherwise,
    // the test will hang on `server.read()`
    drop(result);

    // Read from server side - should get no sentinel
    let mut buffer = vec![0u8; 1024];
    let n = server.read(&mut buffer).await.unwrap();

    // Buffer should be empty (no sentinel sent)
    let sentinel_json = serde_json::to_vec(&ControlMessage::Sentinel).unwrap();
    assert!(
        n == 0
            || !buffer[..n]
                .windows(sentinel_json.len())
                .any(|w| w == sentinel_json.as_slice()),
        "Buffer should NOT contain sentinel message when context is killed"
    );
}

/// Test that handle_writer does NOT send sentinel when context is stopped
#[tokio::test]
async fn test_handle_writer_no_sentinel_on_context_stopped() {
    let WriterHarness {
        mut server,
        framed_writer,
        bytes_rx,
        alive_rx,
        controller,
        ..
    } = writer_harness().await;

    // Stop the context
    controller.stop();

    let result = handle_writer(framed_writer, bytes_rx, alive_rx, controller).await;

    assert!(result.is_ok());

    // Drop the writer to close the connection, then try to read. Otherwise,
    // the test will hang on `server.read()`
    drop(result);

    // Read from server side - should get no sentinel
    let mut buffer = vec![0u8; 1024];
    let n = server.read(&mut buffer).await.unwrap();

    // Buffer should be empty (no sentinel sent)
    let sentinel_json = serde_json::to_vec(&ControlMessage::Sentinel).unwrap();
    assert!(
        n == 0
            || !buffer[..n]
                .windows(sentinel_json.len())
                .any(|w| w == sentinel_json.as_slice()),
        "Buffer should NOT contain sentinel message when context is stopped"
    );
}

#[tokio::test]
async fn test_writer_marks_completion_before_sentinel_finishes() {
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        let (outgoing, peer) = tokio::io::duplex(1);
        let writer = FramedWrite::new(Box::new(outgoing) as BoxWrite, TwoPartCodec::default());
        let (bytes_tx, bytes_rx) = mpsc::channel(1);
        let (mut alive_tx, alive_rx) = oneshot::channel();
        drop(bytes_tx);
        let task = tokio::spawn(handle_writer(
            writer,
            bytes_rx,
            alive_rx,
            Arc::new(Controller::default()),
        ));

        // Sentinel cannot fit until the peer reads. The reader must already
        // see a completed writer if the peer sends FIN during this window.
        alive_tx.closed().await;
        let mut peer = FramedRead::new(peer, TwoPartCodec::default());
        assert_sentinel_message(peer.next().await.unwrap().unwrap());
        task.await.unwrap().unwrap();
    })
    .await
    .expect("writer must mark normal completion before flushing Sentinel");
}

/// Test handle_writer with mixed header and data messages
#[tokio::test]
async fn test_handle_writer_mixed_messages() {
    let WriterHarness {
        server,
        framed_writer,
        bytes_tx,
        bytes_rx,
        alive_rx,
        controller,
        ..
    } = writer_harness().await;

    // Send mixed messages
    bytes_tx
        .send(TwoPartMessage::from_header(Bytes::from("header1")))
        .await
        .unwrap();
    bytes_tx
        .send(TwoPartMessage::from_data(Bytes::from("data1")))
        .await
        .unwrap();
    bytes_tx
        .send(TwoPartMessage::from_parts(
            Bytes::from("header2"),
            Bytes::from("data2"),
        ))
        .await
        .unwrap();

    // Close the sender
    drop(bytes_tx);

    let result = handle_writer(framed_writer, bytes_rx, alive_rx, controller).await;

    assert!(result.is_ok());

    let mut reader = FramedRead::new(server, TwoPartCodec::default());

    let first = recv_msg(&mut reader).await;
    assert_header_only_message(first, b"header1");

    let second = recv_msg(&mut reader).await;
    assert_data_only_message(second, b"data1");

    let third = recv_msg(&mut reader).await;
    assert_header_and_data_message(third, b"header2", b"data2");

    let sentinel = recv_msg(&mut reader).await;
    assert_sentinel_message(sentinel);
}

/// Killed or stopped contexts skip the server FIN deadline.
#[tokio::test]
async fn test_wait_for_server_shutdown_skips_terminal_context() {
    for action in [Controller::kill as fn(&Controller), Controller::stop] {
        let (client, _server) = create_tcp_pair().await;
        let controller = Arc::new(Controller::default());
        action(&controller);

        let context: Arc<dyn AsyncEngineContext> = controller;
        let result = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            wait_for_server_shutdown(Box::new(client), context),
        )
        .await;

        assert!(result.is_ok(), "terminal context should not wait for FIN");
        assert!(
            result.unwrap().is_ok(),
            "terminal context shutdown should succeed"
        );
    }
}

/// Read error in the connection monitor kills the context and skips the FIN wait.
#[tokio::test]
async fn test_connection_monitor_skips_fin_wait_after_read_error_kills_context() {
    let (client, mut server) = create_tcp_pair().await;
    let (read_half, write_half) = tokio::io::split(client);
    let framed_reader = FramedRead::new(Box::new(read_half) as BoxRead, TwoPartCodec::default());
    let framed_writer = FramedWrite::new(Box::new(write_half) as BoxWrite, TwoPartCodec::default());
    let (_bytes_tx, bytes_rx) = mpsc::channel(64);
    let (alive_tx, alive_rx) = oneshot::channel::<()>();
    let controller = Arc::new(Controller::default());

    let reader_context = controller.clone();
    let reader_task =
        tokio::spawn(
            async move { handle_reader(framed_reader, reader_context, alive_tx, None).await },
        );
    let writer_context = controller.clone();
    let writer_task = tokio::spawn(async move {
        handle_writer(framed_writer, bytes_rx, alive_rx, writer_context).await
    });

    // Bypass the codec and write a complete but invalid TwoPartCodec
    // header. This drives the client reader into Some(Err(_)) without
    // closing the server side of the socket.
    server.write_all(&[0xFF; 24]).await.unwrap();

    let monitor_context: Arc<dyn AsyncEngineContext> = controller.clone();
    let result = tokio::time::timeout(
        std::time::Duration::from_millis(250),
        wait_for_connection_tasks(
            reader_task,
            writer_task,
            monitor_context,
            None,
            "test-subject".to_string(),
        ),
    )
    .await;

    assert!(
        result.is_ok(),
        "connection monitor should not wait for the FIN deadline after read error"
    );
    assert!(result.unwrap().is_ok(), "connection monitor should succeed");
    assert!(
        controller.is_killed(),
        "read error should kill the stream context"
    );
}

/// Reader-side panic must abort the writer and return promptly rather than
/// hanging on `tokio::join!`. Locks in the fix added with this function's
/// sequential-await + writer-abort behavior.
///
/// Setup: spawn a reader task that panics immediately (so
/// `reader_task.await` yields `Err(JoinError::panic)`), and a writer task
/// that parks indefinitely waiting for application bytes (so without the
/// abort, `tokio::join!` on the previous implementation would never wake).
/// Expect: `wait_for_connection_tasks` returns Err within the timeout.
#[tokio::test]
async fn test_connection_monitor_aborts_writer_when_reader_panics() {
    // Reader task that panics immediately. The explicit JoinHandle type
    // pins the inferred return type to the one wait_for_connection_tasks
    // expects; `panic!` is type `!`, which coerces to that type.
    let reader_task: tokio::task::JoinHandle<FramedRead<BoxRead, TwoPartCodec>> =
        tokio::spawn(async {
            panic!("simulated reader panic to trigger JoinError");
        });

    // Writer task that would block indefinitely waiting on application
    // bytes. Under the pre-fix `tokio::join!` implementation, this would
    // prevent the function from returning when the reader panicked.
    // After the fix, the abort drives this task to completion promptly.
    let writer_task: tokio::task::JoinHandle<Result<FramedWrite<BoxWrite, TwoPartCodec>>> =
        tokio::spawn(async {
            std::future::pending::<()>().await;
            unreachable!()
        });

    let controller = Arc::new(Controller::default());
    let context: Arc<dyn AsyncEngineContext> = controller.clone();

    // 250 ms is generous — the abort + JoinHandle resolution should fire
    // sub-millisecond. We are checking for "doesn't hang", not "fast".
    let result = tokio::time::timeout(
        std::time::Duration::from_millis(250),
        wait_for_connection_tasks(
            reader_task,
            writer_task,
            context,
            None,
            "test-reader-panic".to_string(),
        ),
    )
    .await;

    // Outer timeout must not fire: the abort path must surface the reader
    // JoinError before the writer would have produced any bytes.
    assert!(
        result.is_ok(),
        "wait_for_connection_tasks must return after reader panic, \
         not hang waiting on the writer"
    );

    // The inner result must be Err — the reader's JoinError propagates.
    assert!(
        result.unwrap().is_err(),
        "reader panic should propagate as Err from wait_for_connection_tasks"
    );
}

// ==================== handle_reader tests ====================

struct ReaderHarness {
    framed_server: FramedWrite<BoxWrite, TwoPartCodec>,
    framed_reader: FramedRead<BoxRead, TwoPartCodec>,
    alive_tx: oneshot::Sender<()>,
    alive_rx: oneshot::Receiver<()>,
    controller: Arc<Controller>,
}

/// Creates a reusable reader harness with paired TCP streams and test channels.
async fn reader_harness() -> ReaderHarness {
    let (client, server) = create_tcp_pair().await;
    let (read_half, _write_half) = tokio::io::split(client);
    let (_server_read, server_write) = tokio::io::split(server);

    let framed_reader = FramedRead::new(Box::new(read_half) as BoxRead, TwoPartCodec::default());
    let framed_server =
        FramedWrite::new(Box::new(server_write) as BoxWrite, TwoPartCodec::default());
    let (alive_tx, alive_rx) = oneshot::channel::<()>();
    let controller = Arc::new(Controller::default());

    ReaderHarness {
        framed_server,
        framed_reader,
        alive_tx,
        alive_rx,
        controller,
    }
}

fn control_message(msg: &ControlMessage) -> TwoPartMessage {
    let msg_bytes = serde_json::to_vec(msg).unwrap();
    TwoPartMessage::from_header(Bytes::from(msg_bytes))
}

/// Test that handle_reader exits when alive channel is closed
#[tokio::test]
async fn test_handle_reader_exits_on_alive_channel_closed() {
    let ReaderHarness {
        framed_reader,
        alive_tx,
        alive_rx,
        controller,
        ..
    } = reader_harness().await;

    // Spawn the reader task
    let reader_handle =
        tokio::spawn(async move { handle_reader(framed_reader, controller, alive_tx, None).await });

    // Drop the alive_rx to close the channel (simulating writer finishing)
    drop(alive_rx);

    // Reader should exit due to alive channel closure
    let result = reader_handle.await;

    assert!(
        result.is_ok(),
        "handle_reader should exit when alive channel is closed"
    );
}

/// Test that handle_reader handles multiple control messages in sequence
#[tokio::test]
async fn test_handle_reader_multiple_control_messages() {
    let ReaderHarness {
        mut framed_server,
        framed_reader,
        alive_tx,
        alive_rx: _alive_rx,
        controller,
    } = reader_harness().await;

    // Spawn the reader task
    let controller_clone = controller.clone();
    let reader_handle = tokio::spawn(async move {
        handle_reader(framed_reader, controller_clone, alive_tx, None).await
    });

    // Send multiple Stop messages (first one will stop, subsequent ones are no-ops)
    framed_server
        .send(control_message(&ControlMessage::Stop))
        .await
        .unwrap();
    framed_server
        .send(control_message(&ControlMessage::Stop))
        .await
        .unwrap();

    // Close the framed server to signal EOF to the client
    framed_server.close().await.unwrap();

    // Wait for reader to finish
    let _ = reader_handle.await.unwrap();

    // Verify that stop was called
    assert!(
        controller.is_stopped(),
        "Controller should be stopped after receiving Stop messages"
    );
}

/// Test handle_reader with Stop followed by Kill
#[tokio::test]
async fn test_handle_reader_stop_then_kill() {
    let ReaderHarness {
        mut framed_server,
        framed_reader,
        alive_tx,
        alive_rx: _alive_rx,
        controller,
    } = reader_harness().await;

    // Spawn the reader task
    let controller_clone = controller.clone();
    let reader_handle = tokio::spawn(async move {
        handle_reader(framed_reader, controller_clone, alive_tx, None).await
    });

    // Send Stop first, then Kill
    framed_server
        .send(control_message(&ControlMessage::Stop))
        .await
        .unwrap();
    framed_server
        .send(control_message(&ControlMessage::Kill))
        .await
        .unwrap();

    // Close the framed server to signal EOF to the client
    framed_server.close().await.unwrap();

    // Wait for reader to finish
    let _ = reader_handle.await.unwrap();

    // Verify that kill was called (which sets killed state)
    assert!(
        controller.is_killed(),
        "Controller should be killed after receiving Kill message"
    );
}

/// Read errors kill the context and are counted as cancellations.
#[tokio::test]
async fn test_handle_reader_increments_cancellation_counter_on_read_error() {
    let ReaderHarness {
        framed_server,
        framed_reader,
        alive_tx,
        alive_rx: _alive_rx,
        controller,
    } = reader_harness().await;
    let cancellation_counter = IntCounter::new(
        "tcp_client_reader_read_error_cancellations_test",
        "test cancellation counter",
    )
    .unwrap();

    let counter_clone = cancellation_counter.clone();
    let controller_clone = controller.clone();
    let reader_handle = tokio::spawn(async move {
        handle_reader(
            framed_reader,
            controller_clone,
            alive_tx,
            Some(counter_clone),
        )
        .await
    });

    let mut raw_writer = framed_server.into_inner();
    raw_writer.write_all(&[0u8; 8]).await.unwrap();
    raw_writer.shutdown().await.unwrap();

    let _ = reader_handle.await.unwrap();

    assert!(
        controller.is_killed(),
        "Controller should be killed after TCP stream read error"
    );
    assert_eq!(
        cancellation_counter.get(),
        1,
        "read-error close should increment cancellation metric once"
    );
}

/// Drives `handle_reader` against a single message and returns the
/// controller + cancellation counter for assertions.
async fn run_reader_with(msg: TwoPartMessage, counter_name: &str) -> (Arc<Controller>, IntCounter) {
    let ReaderHarness {
        mut framed_server,
        framed_reader,
        alive_tx,
        alive_rx: _alive_rx,
        controller,
    } = reader_harness().await;
    let counter = IntCounter::new(counter_name, "test counter").unwrap();

    let counter_clone = counter.clone();
    let controller_clone = controller.clone();
    let reader_handle = tokio::spawn(async move {
        handle_reader(
            framed_reader,
            controller_clone,
            alive_tx,
            Some(counter_clone),
        )
        .await
    });

    framed_server.send(msg).await.unwrap();
    let _ = reader_handle.await.unwrap();

    (controller, counter)
}

/// Each protocol-violating message variant must kill only this stream
/// (controller killed, cancellation counted once) and never panic the
/// worker. Covers the three non-read-error panic arms in `handle_reader`:
/// undecodable control bytes, server-sent Sentinel, and non-control
/// (data-only) messages.
#[tokio::test]
async fn test_handle_reader_kills_on_protocol_violations() {
    let cases: Vec<(&str, TwoPartMessage)> = vec![
        (
            "invalid control bytes",
            TwoPartMessage::from_header(Bytes::from_static(b"not a valid control message")),
        ),
        (
            "sentinel from server",
            control_message(&ControlMessage::Sentinel),
        ),
        (
            "non-control (data-only)",
            TwoPartMessage::from_data(Bytes::from_static(b"unexpected payload")),
        ),
    ];

    for (i, (label, msg)) in cases.into_iter().enumerate() {
        let counter_name = format!("tcp_client_reader_protocol_violation_test_{i}");
        let (controller, counter) = run_reader_with(msg, &counter_name).await;
        assert!(
            controller.is_killed(),
            "{label}: should kill stream context"
        );
        assert_eq!(counter.get(), 1, "{label}: should be counted once");
    }
}

// ==================== handle_request_reader tests ====================

struct RequestReaderHarness {
    framed_server: FramedWrite<BoxWrite, TwoPartCodec>,
    framed_reader: FramedRead<BoxRead, TwoPartCodec>,
    bytes_tx: mpsc::Sender<Bytes>,
    bytes_rx: mpsc::Receiver<Bytes>,
    controller: Arc<Controller>,
}

async fn request_reader_harness() -> RequestReaderHarness {
    let (client, server) = create_tcp_pair().await;
    let (read_half, _write_half) = tokio::io::split(client);
    let (_server_read, server_write) = tokio::io::split(server);

    let framed_reader = FramedRead::new(Box::new(read_half) as BoxRead, TwoPartCodec::default());
    let framed_server =
        FramedWrite::new(Box::new(server_write) as BoxWrite, TwoPartCodec::default());
    let (bytes_tx, bytes_rx) = mpsc::channel::<Bytes>(64);
    let controller = Arc::new(Controller::default());

    RequestReaderHarness {
        framed_server,
        framed_reader,
        bytes_tx,
        bytes_rx,
        controller,
    }
}

/// Receiving Stop calls context.stop(), increments the counter, and exits.
#[tokio::test]
async fn test_handle_request_reader_stop_control_message() {
    let RequestReaderHarness {
        mut framed_server,
        framed_reader,
        bytes_tx,
        bytes_rx: _bytes_rx,
        controller,
    } = request_reader_harness().await;

    let counter = IntCounter::new("tcp_request_reader_stop_test", "test counter").unwrap();

    let counter_clone = counter.clone();
    let controller_clone = controller.clone();
    let handle = tokio::spawn(async move {
        handle_request_reader(
            framed_reader,
            bytes_tx,
            controller_clone,
            Some(counter_clone),
        )
        .await
    });

    framed_server
        .send(control_message(&ControlMessage::Stop))
        .await
        .unwrap();

    handle.await.unwrap();

    assert!(controller.is_stopped(), "Stop should call context.stop()");
    assert!(!controller.is_killed(), "Stop should not kill the context");
    assert_eq!(counter.get(), 1, "cancellation counter should increment");
}

/// Receiving Kill calls context.kill(), increments the counter, and exits.
#[tokio::test]
async fn test_handle_request_reader_kill_control_message() {
    let RequestReaderHarness {
        mut framed_server,
        framed_reader,
        bytes_tx,
        bytes_rx: _bytes_rx,
        controller,
    } = request_reader_harness().await;

    let counter = IntCounter::new("tcp_request_reader_kill_test", "test counter").unwrap();

    let counter_clone = counter.clone();
    let controller_clone = controller.clone();
    let handle = tokio::spawn(async move {
        handle_request_reader(
            framed_reader,
            bytes_tx,
            controller_clone,
            Some(counter_clone),
        )
        .await
    });

    framed_server
        .send(control_message(&ControlMessage::Kill))
        .await
        .unwrap();

    handle.await.unwrap();

    assert!(controller.is_killed(), "Kill should call context.kill()");
    assert_eq!(counter.get(), 1, "cancellation counter should increment");
}

/// Receiving Sentinel exits cleanly without touching the context or counter.
#[tokio::test]
async fn test_handle_request_reader_sentinel_control_message() {
    let RequestReaderHarness {
        mut framed_server,
        framed_reader,
        bytes_tx,
        mut bytes_rx,
        controller,
    } = request_reader_harness().await;

    let counter = IntCounter::new("tcp_request_reader_sentinel_test", "test counter").unwrap();

    let counter_clone = counter.clone();
    let controller_clone = controller.clone();
    let handle = tokio::spawn(async move {
        handle_request_reader(
            framed_reader,
            bytes_tx,
            controller_clone,
            Some(counter_clone),
        )
        .await
    });

    framed_server
        .send(control_message(&ControlMessage::Sentinel))
        .await
        .unwrap();

    handle.await.unwrap();

    assert!(
        !controller.is_stopped(),
        "Sentinel must not stop the context"
    );
    assert!(
        !controller.is_killed(),
        "Sentinel must not kill the context"
    );
    assert_eq!(counter.get(), 0, "Sentinel must not increment counter");
    assert!(
        bytes_rx.recv().await.is_none(),
        "bytes_tx should be dropped on exit"
    );
}

/// DataOnly frames are forwarded to bytes_tx; the loop continues until a
/// terminator arrives (here, Sentinel).
#[tokio::test]
async fn test_handle_request_reader_forwards_data() {
    let RequestReaderHarness {
        mut framed_server,
        framed_reader,
        bytes_tx,
        mut bytes_rx,
        controller,
    } = request_reader_harness().await;

    let controller_clone = controller.clone();
    let handle = tokio::spawn(async move {
        handle_request_reader(framed_reader, bytes_tx, controller_clone, None).await
    });

    framed_server
        .send(TwoPartMessage::from_data(Bytes::from_static(b"hello")))
        .await
        .unwrap();
    framed_server
        .send(TwoPartMessage::from_data(Bytes::from_static(b"world")))
        .await
        .unwrap();

    assert_eq!(bytes_rx.recv().await.unwrap().as_ref(), b"hello");
    assert_eq!(bytes_rx.recv().await.unwrap().as_ref(), b"world");

    framed_server
        .send(control_message(&ControlMessage::Sentinel))
        .await
        .unwrap();

    handle.await.unwrap();
    assert!(
        bytes_rx.recv().await.is_none(),
        "channel should close after Sentinel"
    );
}

/// External context.kill() exits the reader without touching the wire.
#[tokio::test]
async fn test_handle_request_reader_exits_on_context_killed() {
    let RequestReaderHarness {
        framed_server: _framed_server,
        framed_reader,
        bytes_tx,
        bytes_rx: _bytes_rx,
        controller,
    } = request_reader_harness().await;

    let controller_clone = controller.clone();
    let handle = tokio::spawn(async move {
        handle_request_reader(framed_reader, bytes_tx, controller_clone, None).await
    });

    controller.kill();

    let result = tokio::time::timeout(std::time::Duration::from_secs(1), handle).await;
    assert!(
        result.is_ok(),
        "handler should exit promptly on context.kill()"
    );
}

/// External context.stop() exits the reader without touching the wire.
#[tokio::test]
async fn test_handle_request_reader_exits_on_context_stopped() {
    let RequestReaderHarness {
        framed_server: _framed_server,
        framed_reader,
        bytes_tx,
        bytes_rx: _bytes_rx,
        controller,
    } = request_reader_harness().await;

    let controller_clone = controller.clone();
    let handle = tokio::spawn(async move {
        handle_request_reader(framed_reader, bytes_tx, controller_clone, None).await
    });

    controller.stop();

    let result = tokio::time::timeout(std::time::Duration::from_secs(1), handle).await;
    assert!(
        result.is_ok(),
        "handler should exit promptly on context.stop()"
    );
}

/// Socket EOF exits the reader and drops bytes_tx.
/// EOF before a closing Sentinel is a truncated request input: the handler
/// kills the context and counts a cancellation so the consumer sees an
/// aborted stream rather than a clean end.
#[tokio::test]
async fn test_handle_request_reader_exits_on_stream_closed() {
    let RequestReaderHarness {
        mut framed_server,
        framed_reader,
        bytes_tx,
        mut bytes_rx,
        controller,
    } = request_reader_harness().await;

    let counter =
        IntCounter::new("tcp_request_reader_eof_truncation_test", "test counter").unwrap();

    let counter_clone = counter.clone();
    let controller_clone = controller.clone();
    let handle = tokio::spawn(async move {
        handle_request_reader(
            framed_reader,
            bytes_tx,
            controller_clone,
            Some(counter_clone),
        )
        .await
    });

    framed_server.close().await.unwrap();

    let result = tokio::time::timeout(std::time::Duration::from_secs(1), handle).await;
    assert!(result.is_ok(), "handler should exit on EOF");
    assert!(
        controller.is_killed(),
        "EOF before sentinel should kill the context (truncated input)"
    );
    assert_eq!(
        counter.get(),
        1,
        "EOF before sentinel should count as a cancellation"
    );
    assert!(
        bytes_rx.recv().await.is_none(),
        "bytes_tx should be dropped"
    );
}

/// Dropping the returned StreamReceiver makes the reader exit promptly via
/// the `bytes_tx.closed()` arm, even while parked on the socket with no
/// incoming frame. This is the consumer's own choice, so it is not counted
/// as a cancellation and the context is left untouched.
#[tokio::test]
async fn test_handle_request_reader_exits_when_receiver_dropped() {
    let RequestReaderHarness {
        framed_server,
        framed_reader,
        bytes_tx,
        bytes_rx,
        controller,
    } = request_reader_harness().await;

    // Keep the socket open so the only exit path is the receiver drop.
    let _framed_server = framed_server;

    let counter = IntCounter::new("tcp_request_reader_receiver_drop_test", "test counter").unwrap();

    let counter_clone = counter.clone();
    let controller_clone = controller.clone();
    let handle = tokio::spawn(async move {
        handle_request_reader(
            framed_reader,
            bytes_tx,
            controller_clone,
            Some(counter_clone),
        )
        .await
    });

    // Drop the consumer; the reader is parked on `framed_reader.next()`.
    drop(bytes_rx);

    let result = tokio::time::timeout(std::time::Duration::from_secs(1), handle).await;
    assert!(
        result.is_ok(),
        "handler should exit promptly when the receiver is dropped"
    );
    assert!(
        !controller.is_killed() && !controller.is_stopped(),
        "consumer drop is not a cancellation"
    );
    assert_eq!(
        counter.get(),
        0,
        "consumer drop must not count as cancellation"
    );
}

// ── TLS connector and SNI tests ──────────────────────────────────────────

#[test]
fn connector_no_env_vars_is_plaintext() {
    if crate::test_utils::run_isolated(
        concat!(module_path!(), "::connector_no_env_vars_is_plaintext"),
        &[],
    ) {
        return;
    }

    // Clear every var the builder reads, incl. the client-identity vars, so
    // ambient mTLS settings can't flip this to "TLS requested".
    temp_env::with_vars_unset(
        [
            "DYN_TCP_TLS_CA_CERT_PATH",
            "DYN_TCP_TLS_INSECURE",
            "DYN_TCP_TLS_CLIENT_CERT_PATH",
            "DYN_TCP_TLS_CLIENT_KEY_PATH",
        ],
        || {
            assert!(build_tls_connector_from_env().unwrap().is_none());
        },
    );
}

#[test]
fn connector_insecure_is_tls() {
    if crate::test_utils::run_isolated(concat!(module_path!(), "::connector_insecure_is_tls"), &[])
    {
        return;
    }

    temp_env::with_vars(
        [
            ("DYN_TCP_TLS_INSECURE", Some("true")),
            ("DYN_TCP_TLS_CA_CERT_PATH", None),
        ],
        || assert!(build_tls_connector_from_env().unwrap().is_some()),
    );
}

#[test]
fn connector_with_ca_is_tls() {
    if crate::test_utils::run_isolated(concat!(module_path!(), "::connector_with_ca_is_tls"), &[]) {
        return;
    }

    let (ca, _) = self_signed_pair();
    temp_env::with_vars(
        [(
            "DYN_TCP_TLS_CA_CERT_PATH",
            Some(ca.path().to_str().unwrap()),
        )],
        || assert!(build_tls_connector_from_env().unwrap().is_some()),
    );
}

/// Live mTLS handshake over the **real** response-stream client path:
/// `TcpClient::connect_and_split` (via an injected connector) performs the
/// handshake against a server that requires a client certificate, then a
/// payload round-trips over the boxed split halves. Exercises the client
/// handshake + boxed I/O with mutual authentication, not a builder round-trip.
#[tokio::test]
async fn response_stream_client_mtls_handshake() {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let (ca, server_cert, server_key, client_cert, client_key) = mtls_chain();

    // mTLS server acceptor: requires a client cert signed by the CA.
    let server_config =
        crate::tls_utils::server_tls_config(server_cert.path(), server_key.path(), Some(ca.path()))
            .unwrap();
    let acceptor = tokio_rustls::TlsAcceptor::from(std::sync::Arc::new(server_config));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        let mut tls = acceptor.accept(tcp).await.expect("server mTLS handshake");
        let mut buf = [0u8; 5];
        tls.read_exact(&mut buf).await.unwrap();
        tls.write_all(&buf).await.unwrap();
        tls.flush().await.unwrap();
    });

    // Real client path with an injected connector (bypasses the OnceCell);
    // dial by "localhost" so SNI matches the server cert's DNS SAN.
    let client_config = crate::tls_utils::client_tls_config(
        Some(ca.path()),
        false,
        Some(client_cert.path()),
        Some(client_key.path()),
    )
    .unwrap();
    let connector = tokio_rustls::TlsConnector::from(std::sync::Arc::new(client_config));
    let (mut reader, mut writer) =
        TcpClient::connect_and_split_with_connector(&format!("localhost:{port}"), Some(&connector))
            .await
            .expect("client mTLS connect + handshake");

    writer.write_all(b"hello").await.unwrap();
    writer.flush().await.unwrap();
    let mut got = [0u8; 5];
    reader.read_exact(&mut got).await.unwrap();
    assert_eq!(
        &got, b"hello",
        "payload should round-trip over the mutually-authenticated response-stream client path"
    );
}

#[test]
fn connector_partial_client_identity_errors() {
    if crate::test_utils::run_isolated(
        concat!(module_path!(), "::connector_partial_client_identity_errors"),
        &[],
    ) {
        return;
    }

    // A client cert without its key must fail closed (pair validation).
    let (ca, _) = self_signed_pair();
    let (client_cert, _client_key) = self_signed_pair();
    temp_env::with_vars(
        [
            (
                "DYN_TCP_TLS_CA_CERT_PATH",
                Some(ca.path().to_str().unwrap()),
            ),
            (
                "DYN_TCP_TLS_CLIENT_CERT_PATH",
                Some(client_cert.path().to_str().unwrap()),
            ),
            ("DYN_TCP_TLS_CLIENT_KEY_PATH", None),
        ],
        || assert!(build_tls_connector_from_env().is_err()),
    );
}

#[test]
fn sni_parsing() {
    if crate::test_utils::run_isolated(concat!(module_path!(), "::sni_parsing"), &[]) {
        return;
    }

    temp_env::with_var_unset("DYN_TCP_TLS_SERVER_NAME", || {
        assert!(matches!(
            tls_server_name("127.0.0.1:8080").unwrap(),
            ServerName::IpAddress(_)
        ));
        assert!(matches!(
            tls_server_name("worker-0.dynamo-system.svc.cluster.local:8080").unwrap(),
            ServerName::DnsName(_)
        ));
        assert!(matches!(
            tls_server_name("[::1]:8080").unwrap(),
            ServerName::IpAddress(_)
        ));
    });
    temp_env::with_var(
        "DYN_TCP_TLS_SERVER_NAME",
        Some("my-server.example.com"),
        || {
            assert!(matches!(
                tls_server_name("127.0.0.1:8080").unwrap(),
                ServerName::DnsName(_)
            ));
        },
    );
}
