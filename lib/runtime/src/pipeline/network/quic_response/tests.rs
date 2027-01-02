// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{
    engine::AsyncEngineContextProvider,
    error::{BackendError, DynamoError, ErrorType},
    pipeline::Context as PipelineContext,
};

fn frame(index: usize) -> Frame {
    Frame::new(FrameKind::Data, Uuid::nil(), Bytes::from(index.to_string()))
}

fn test_pool() -> QuicResponseClientPool {
    QuicResponseClientPool {
        config: QuicResponseConfig {
            batch_interval: Duration::ZERO,
            response_buffer_capacity: RESPONSE_BUFFER_CAPACITY,
        },
        connections: DashMap::new(),
        created: Instant::now(),
        next_prune_ms: AtomicU64::new(0),
    }
}

fn test_server(response_buffer_capacity: usize) -> (CancellationToken, Arc<QuicResponseServer>) {
    let shutdown = CancellationToken::new();
    let address = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    let server = QuicResponseServer::new_with_config(
        address,
        address,
        shutdown.clone(),
        None,
        QuicResponseConfig {
            batch_interval: Duration::ZERO,
            response_buffer_capacity,
        },
    )
    .unwrap();
    (shutdown, server)
}

fn only_bundle(pool: &QuicResponseClientPool) -> Arc<ClientConnectionBundle> {
    assert_eq!(pool.connections.len(), 1);
    pool.connections
        .iter()
        .next()
        .unwrap()
        .current
        .load_full()
        .unwrap()
}

#[tokio::test]
async fn fixed_batch_cap_drains_512_frames() {
    let (tx, mut rx) = lane_queue(MAX_BATCH_FRAMES + 1);
    for index in 0..=MAX_BATCH_FRAMES {
        tx.send(frame(index)).await.unwrap();
    }
    let mut batch = Vec::with_capacity(MAX_BATCH_FRAMES);
    assert!(receive_batch(&mut rx, &mut batch, Duration::ZERO, MAX_BATCH_FRAMES).await);
    assert_eq!(batch.len(), MAX_BATCH_FRAMES);
    assert_eq!(batch[0].payload, Bytes::from_static(b"0"));
    assert_eq!(
        batch[MAX_BATCH_FRAMES - 1].payload,
        Bytes::from_static(b"511")
    );
}

#[tokio::test]
async fn lane_queue_preserves_capacity_order_and_close() {
    let (tx, mut rx) = lane_queue(LANE_QUEUE_CAPACITY);
    let queue = tx.0.clone();
    for index in 0..LANE_QUEUE_CAPACITY {
        tx.try_send(frame(index)).unwrap();
    }
    assert_eq!(queue.notifications.load(Ordering::Relaxed), 1);
    assert!(matches!(
        tx.try_send(frame(LANE_QUEUE_CAPACITY)),
        Err(LaneTrySendError::Full(_))
    ));
    let blocked = tokio::spawn({
        let tx = tx.clone();
        async move { tx.send(frame(LANE_QUEUE_CAPACITY)).await }
    });
    tokio::task::yield_now().await;
    assert!(!blocked.is_finished());

    let mut batch = Vec::with_capacity(256);
    assert!(receive_batch(&mut rx, &mut batch, Duration::ZERO, 256).await);
    for (expected, actual) in (0..256).zip(&batch) {
        assert_eq!(actual.payload, Bytes::from(expected.to_string()));
    }

    blocked.await.unwrap().unwrap();
    assert_eq!(queue.notifications.load(Ordering::Relaxed), 1);
    assert!(receive_batch(&mut rx, &mut batch, Duration::ZERO, LANE_QUEUE_CAPACITY).await);
    for (expected, actual) in (256..=LANE_QUEUE_CAPACITY).zip(&batch) {
        assert_eq!(actual.payload, Bytes::from(expected.to_string()));
    }

    tx.try_send(frame(LANE_QUEUE_CAPACITY + 1)).unwrap();
    assert_eq!(queue.notifications.load(Ordering::Relaxed), 1);
    drop(tx);
    assert!(receive_batch(&mut rx, &mut batch, Duration::ZERO, LANE_QUEUE_CAPACITY).await);
    assert_eq!(batch.len(), 1);
    assert_eq!(
        batch[0].payload,
        Bytes::from((LANE_QUEUE_CAPACITY + 1).to_string())
    );
    assert!(!receive_batch(&mut rx, &mut batch, Duration::ZERO, LANE_QUEUE_CAPACITY).await);
}

#[tokio::test]
async fn lane_queue_close_has_no_lost_wakeup() {
    let (tx, mut rx) = lane_queue(1);
    let waiting = tokio::spawn(async move {
        let mut batch = Vec::new();
        rx.recv_many(&mut batch, 1).await
    });
    tokio::task::yield_now().await;
    drop(tx);
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(1), waiting)
            .await
            .expect("closed queue must wake its receiver")
            .unwrap(),
        0
    );
}

#[tokio::test(start_paused = true)]
async fn frames_arriving_before_deadline_join_the_same_batch() {
    let (tx, mut rx) = lane_queue(128);
    tx.send(frame(0)).await.unwrap();
    let task = tokio::spawn(async move {
        let mut batch = Vec::with_capacity(MAX_BATCH_FRAMES);
        let wait = receive_batch(
            &mut rx,
            &mut batch,
            Duration::from_millis(1),
            MAX_BATCH_FRAMES,
        )
        .await;
        (wait, batch.len())
    });
    tokio::task::yield_now().await;
    tokio::time::advance(Duration::from_micros(500)).await;
    for index in 1..64 {
        tx.send(frame(index)).await.unwrap();
    }
    tokio::task::yield_now().await;
    let (wait, len) = task.await.unwrap();
    assert!(wait);
    assert_eq!(len, 64);
}

#[tokio::test(start_paused = true)]
async fn deadline_wins_when_a_frame_arrives_at_the_boundary() {
    let (tx, mut rx) = lane_queue(128);
    tx.send(frame(0)).await.unwrap();
    let task = tokio::spawn(async move {
        let mut batch = Vec::with_capacity(MAX_BATCH_FRAMES);
        let wait = receive_batch(
            &mut rx,
            &mut batch,
            Duration::from_millis(1),
            MAX_BATCH_FRAMES,
        )
        .await;
        (wait, batch, rx)
    });
    tokio::task::yield_now().await;
    tokio::time::advance(Duration::from_millis(1)).await;
    tx.send(frame(1)).await.unwrap();
    tokio::task::yield_now().await;

    let (wait, batch, mut rx) = task.await.unwrap();
    assert!(wait);
    assert_eq!(batch.len(), 1);
    assert_eq!(rx.recv().await.unwrap().payload, Bytes::from_static(b"1"));
}

#[tokio::test]
async fn eight_connections_eight_lanes_carry_1000_ordered_responses() {
    let (shutdown, server) = test_server(RESPONSE_BUFFER_CAPACITY);
    let pool = test_pool();

    let mut lane_by_request = HashMap::new();
    for index in 0..1_000 {
        let context = PipelineContext::new(());
        let request_id = context.id().to_string();
        let registered = server.register_response(context.context());
        let (connection_info, provider) = registered.into_parts();
        let mut sender = pool
            .sender(context.context(), connection_info)
            .await
            .unwrap();
        let expected_lane = xxh3_64(request_id.as_bytes()) as usize % 8;
        assert_eq!(sender.lane_index(), expected_lane);
        lane_by_request.insert(request_id, sender.lane_index());
        sender.send_prologue(None).await.unwrap();
        sender
            .send(Bytes::from(format!("{index}:first")))
            .await
            .unwrap();
        sender
            .send(Bytes::from(format!("{index}:second")))
            .await
            .unwrap();
        sender.finish().await.unwrap();

        let mut receiver = provider.await.unwrap().unwrap();
        assert_eq!(
            receiver.rx.recv().await.unwrap(),
            Bytes::from(format!("{index}:first"))
        );
        assert_eq!(
            receiver.rx.recv().await.unwrap(),
            Bytes::from(format!("{index}:second"))
        );
        assert!(receiver.rx.recv().await.is_none());
    }

    assert_eq!(lane_by_request.len(), 1_000);
    let bundle = only_bundle(&pool);
    assert_eq!(bundle.connections.len(), 9); // Eight bulk and one priority.
    assert_eq!(bundle.lanes.len(), 8);
    shutdown.cancel();
}

#[tokio::test]
async fn registration_ack_does_not_resolve_response_stream() {
    let (shutdown, server) = test_server(4);
    let context = PipelineContext::new(());
    let registered = server.register_response(context.context());
    let registration_id = registered.registration_id().unwrap();
    let (_, mut provider) = registered.into_parts();
    let bundle_id = Uuid::new_v4();
    let (control_tx, mut control_rx) = mpsc::channel(4);

    process_server_frame(
        Frame::new(FrameKind::Register, registration_id, Bytes::new()),
        bundle_id,
        &server.state,
        &control_tx,
        4,
    )
    .await
    .unwrap();
    assert_eq!(control_rx.recv().await.unwrap().kind, FrameKind::Registered);
    assert!(matches!(
        provider.try_recv(),
        Err(oneshot::error::TryRecvError::Empty)
    ));

    process_server_frame(
        Frame::new(FrameKind::Prologue, registration_id, Bytes::new()),
        bundle_id,
        &server.state,
        &control_tx,
        4,
    )
    .await
    .unwrap();
    assert!(provider.await.unwrap().is_ok());
    shutdown.cancel();
}

#[tokio::test]
async fn prologue_activation_is_atomic_with_concurrent_bulk_data() {
    let (shutdown, server) = test_server(4);
    let context = PipelineContext::new(());
    let registered = server.register_response(context.context());
    let registration_id = registered.registration_id().unwrap();
    let (_, provider) = registered.into_parts();
    let bundle_id = Uuid::new_v4();
    let (control_tx, mut control_rx) = mpsc::channel(8);

    process_server_frame(
        Frame::new(FrameKind::Register, registration_id, Bytes::new()),
        bundle_id,
        &server.state,
        &control_tx,
        4,
    )
    .await
    .unwrap();
    assert_eq!(control_rx.recv().await.unwrap().kind, FrameKind::Registered);

    let (prologue, bulk) = tokio::join!(
        process_server_frame(
            Frame::new(FrameKind::Prologue, registration_id, Bytes::new()),
            bundle_id,
            &server.state,
            &control_tx,
            4,
        ),
        process_server_frame(
            Frame::new(
                FrameKind::Data,
                registration_id,
                Bytes::from_static(b"bulk"),
            ),
            bundle_id,
            &server.state,
            &control_tx,
            4,
        )
    );
    prologue.unwrap();
    bulk.unwrap();

    process_server_frame(
        Frame::new(
            FrameKind::FirstData,
            registration_id,
            Bytes::from_static(b"first"),
        ),
        bundle_id,
        &server.state,
        &control_tx,
        4,
    )
    .await
    .unwrap();

    let mut receiver = provider.await.unwrap().unwrap();
    assert_eq!(
        receiver.rx.recv().await.unwrap(),
        Bytes::from_static(b"first")
    );
    assert_eq!(
        receiver.rx.recv().await.unwrap(),
        Bytes::from_static(b"bulk")
    );
    shutdown.cancel();
}

#[tokio::test]
async fn receiver_drop_sends_logical_reset_without_resetting_lane() {
    let (shutdown, server) = test_server(RESPONSE_BUFFER_CAPACITY);
    let pool = test_pool();
    let context = PipelineContext::new(());
    let registered = server.register_response(context.context());
    let (info, provider) = registered.into_parts();
    let mut sender = pool.sender(context.context(), info).await.unwrap();
    sender.send_prologue(None).await.unwrap();
    let receiver = provider.await.unwrap().unwrap();
    drop(receiver);

    let worker_context = context.context();
    tokio::time::timeout(Duration::from_secs(1), worker_context.killed())
        .await
        .expect("logical reset should kill the matching worker context");
    assert!(only_bundle(&pool).is_healthy());

    // A sibling response still uses the same healthy connection.
    let sibling = PipelineContext::new(());
    let registered = server.register_response(sibling.context());
    let (info, provider) = registered.into_parts();
    let mut sibling_sender = pool.sender(sibling.context(), info).await.unwrap();
    sibling_sender.send_prologue(None).await.unwrap();
    sibling_sender.finish().await.unwrap();
    let mut receiver = provider.await.unwrap().unwrap();
    assert!(receiver.rx.recv().await.is_none());
    shutdown.cancel();
}

#[tokio::test]
async fn priority_barrier_reorders_early_bulk_frames() {
    let registration_id = Uuid::new_v4();
    let bundle_id = Uuid::new_v4();
    let (response_tx, mut response_rx) = mpsc::channel(4);
    let state = Arc::new(ServerState::default());
    state.registration(registration_id).lock().active.insert(
        registration_id,
        ActiveResponse {
            sender: response_tx,
            monitor_cancel: CancellationToken::new(),
            bundle_id,
            priority_ready: false,
            priority_draining: false,
            deferred: DeferredResponse::default(),
        },
    );
    let (control_tx, mut control_rx) = mpsc::channel(4);

    process_server_frame(
        Frame::new(
            FrameKind::Data,
            registration_id,
            Bytes::from_static(b"second"),
        ),
        bundle_id,
        &state,
        &control_tx,
        4,
    )
    .await
    .unwrap();
    process_server_frame(
        Frame::new(FrameKind::End, registration_id, Bytes::new()),
        bundle_id,
        &state,
        &control_tx,
        4,
    )
    .await
    .unwrap();
    assert!(matches!(
        response_rx.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    ));

    process_server_frame(
        Frame::new(
            FrameKind::FirstData,
            registration_id,
            Bytes::from_static(b"first"),
        ),
        bundle_id,
        &state,
        &control_tx,
        4,
    )
    .await
    .unwrap();

    assert_eq!(
        response_rx.recv().await.unwrap(),
        Bytes::from_static(b"first")
    );
    assert_eq!(
        response_rx.recv().await.unwrap(),
        Bytes::from_static(b"second")
    );
    assert!(response_rx.recv().await.is_none());
    assert!(matches!(
        control_rx.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    ));
}

#[test]
fn deferred_response_enforces_frame_and_byte_bounds() {
    let mut frame_bounded = DeferredResponse::default();
    for _ in 0..MAX_DEFERRED_RESPONSE_FRAMES {
        frame_bounded.push(Bytes::new()).unwrap();
    }
    assert!(frame_bounded.push(Bytes::from_static(b"overflow")).is_err());

    let mut byte_bounded = DeferredResponse::default();
    byte_bounded
        .push(Bytes::from(vec![0; MAX_DEFERRED_RESPONSE_BYTES]))
        .unwrap();
    assert!(byte_bounded.push(Bytes::from_static(b"overflow")).is_err());
}

#[tokio::test]
async fn terminal_generate_error_uses_ordered_lane_frame() {
    let (shutdown, server) = test_server(RESPONSE_BUFFER_CAPACITY);
    let pool = test_pool();
    let context = PipelineContext::new(());
    let registered = server.register_response(context.context());
    let (info, provider) = registered.into_parts();
    let mut sender = pool.sender(context.context(), info).await.unwrap();
    sender
        .send_prologue(Some("generate failed".to_string()))
        .await
        .unwrap();
    match provider.await.unwrap() {
        Err(error) => assert_eq!(&*error, "generate failed"),
        Ok(_) => panic!("terminal error unexpectedly opened a response stream"),
    }
    shutdown.cancel();
}

#[test]
fn error_payload_legacy_utf8_stays_untyped() {
    let decoded = decode_error_payload(b"generate failed").unwrap();
    assert_eq!(&*decoded, "generate failed");
    assert!(decoded.typed_error.is_none());
}

#[test]
fn error_payload_round_trips_typed_refusal() {
    let original = StreamPrologueError::new(
        "Generate Error: multimodal input is not supported by this backend",
        DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::InvalidArgument))
            .message("multimodal input is not supported by this backend")
            .build(),
    );
    let payload = encode_error_payload(original.clone());
    assert_eq!(payload.first(), Some(&b'{'));
    let encoded = std::str::from_utf8(&payload).expect("typed payload is JSON UTF-8");
    assert!(
        encoded.contains(QUIC_TYPED_ERROR_KIND),
        "typed payload must carry the wire discriminant; got {encoded}"
    );

    let decoded = decode_error_payload(&payload).unwrap();
    assert_eq!(decoded, original);
    assert_eq!(
        decoded.typed_error.map(|e| e.error_type()),
        Some(ErrorType::Backend(BackendError::InvalidArgument))
    );
}

#[test]
fn error_payload_python_envelope_is_not_a_prologue() {
    let envelope = br#"{"message":"unsupported media type","code":415}"#;
    let decoded = decode_error_payload(envelope).unwrap();
    assert_eq!(decoded.message.as_bytes(), envelope);
    assert!(
        decoded.typed_error.is_none(),
        "a Python HTTP envelope must stay the untyped message, not a prologue"
    );
}

#[test]
fn error_payload_legacy_json_with_decoy_error_field_is_preserved() {
    let envelope = br#"{"error":"failed","code":500}"#;
    let decoded = decode_error_payload(envelope).unwrap();
    assert_eq!(
        decoded.message.as_bytes(),
        envelope,
        "untagged legacy JSON must be preserved byte-for-byte"
    );
    assert!(
        decoded.typed_error.is_none(),
        "a decoy error field must not be classified as a typed prologue"
    );
}

#[tokio::test]
async fn typed_generate_error_survives_the_quic_error_frame() {
    let (shutdown, server) = test_server(RESPONSE_BUFFER_CAPACITY);
    let pool = test_pool();
    let context = PipelineContext::new(());
    let registered = server.register_response(context.context());
    let (info, provider) = registered.into_parts();
    let mut sender = pool.sender(context.context(), info).await.unwrap();
    sender
        .send_prologue_typed(Some(StreamPrologueError::new(
            "Generate Error: multimodal input is not supported by this backend",
            DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                .message("multimodal input is not supported by this backend")
                .build(),
        )))
        .await
        .unwrap();
    match provider.await.unwrap() {
        Err(error) => {
            assert!(error.contains("multimodal input is not supported"));
            assert_eq!(
                error.typed_error.as_ref().map(|e| e.error_type()),
                Some(ErrorType::Backend(BackendError::InvalidArgument)),
                "the worker's error type must survive the QUIC error frame"
            );
        }
        Ok(_) => panic!("terminal error unexpectedly opened a response stream"),
    }
    shutdown.cancel();
}

#[tokio::test]
async fn cancelled_sender_closes_only_its_logical_response() {
    let (shutdown, server) = test_server(RESPONSE_BUFFER_CAPACITY);
    let pool = test_pool();

    let cancelled = PipelineContext::new(());
    let registered = server.register_response(cancelled.context());
    let (info, provider) = registered.into_parts();
    let mut sender = pool.sender(cancelled.context(), info).await.unwrap();
    sender.abort().await.unwrap();
    let mut receiver = provider.await.unwrap().unwrap();
    assert!(receiver.rx.recv().await.is_none());

    let sibling = PipelineContext::new(());
    let registered = server.register_response(sibling.context());
    let (info, provider) = registered.into_parts();
    let mut sibling_sender = pool.sender(sibling.context(), info).await.unwrap();
    sibling_sender.send_prologue(None).await.unwrap();
    sibling_sender.finish().await.unwrap();
    let mut receiver = provider.await.unwrap().unwrap();
    assert!(receiver.rx.recv().await.is_none());
    assert!(only_bundle(&pool).is_healthy());
    shutdown.cancel();
}

#[tokio::test]
async fn physical_connection_failure_kills_all_and_reconnects_once() {
    let (shutdown, server) = test_server(RESPONSE_BUFFER_CAPACITY);
    let pool = Arc::new(test_pool());

    let first_context = PipelineContext::new(());
    let first = server.register_response(first_context.context());
    let first_info = first.connection_info.clone();
    let mut first_sender = pool
        .sender(first_context.context(), first_info.clone())
        .await
        .unwrap();
    first_sender.send_prologue(None).await.unwrap();
    let old_connections = only_bundle(&pool)
        .connections
        .iter()
        .cloned()
        .collect::<Vec<_>>();
    let old_ids = old_connections
        .iter()
        .map(quinn::Connection::stable_id)
        .collect::<Vec<_>>();
    old_connections[0].close(CLOSE_CODE_INVARIANT, b"test lane failure");
    let first_engine_context = first_context.context();
    tokio::time::timeout(Duration::from_secs(1), first_engine_context.killed())
        .await
        .expect("connection failure should kill every active context");
    tokio::time::timeout(Duration::from_secs(1), async {
        while old_connections
            .iter()
            .any(|connection| connection.close_reason().is_none())
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("one physical failure must close the complete client bundle");
    let mut registrations = Vec::new();
    let mut providers = Vec::new();
    for _ in 0..16 {
        let context = PipelineContext::new(());
        let registered = server.register_response(context.context());
        let (connection_info, provider) = registered.into_parts();
        registrations.push((context, connection_info));
        providers.push(provider);
    }
    let senders = futures::future::join_all(registrations.into_iter().map(|(context, info)| {
        let pool = pool.clone();
        async move { pool.sender(context.context(), info).await }
    }))
    .await;
    let errors = senders
        .iter()
        .filter_map(|result| result.as_ref().err().map(ToString::to_string))
        .collect::<Vec<_>>();
    assert!(errors.is_empty(), "replacement sender errors: {errors:?}");
    let replacement = only_bundle(&pool);
    assert_eq!(
        replacement.connections.len(),
        BULK_CONNECTIONS + PRIORITY_CONNECTIONS
    );
    assert!(
        replacement
            .connections
            .iter()
            .all(|connection| !old_ids.contains(&connection.stable_id()))
    );
    assert_eq!(replacement.lanes.len(), 8);
    drop(providers);
    shutdown.cancel();
}

fn worker_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap()
}

fn cached_bundles(pool: &QuicResponseClientPool) -> Vec<Arc<ClientConnectionBundle>> {
    pool.connections
        .iter()
        .filter_map(|entry| entry.current.load_full())
        .collect()
}

/// Registers a response on the frontend and opens its worker sender on
/// `runtime`, so the pool connects from that runtime.
fn sender_on(
    runtime: &tokio::runtime::Runtime,
    pool: &QuicResponseClientPool,
    server: &QuicResponseServer,
) -> (
    PipelineContext<()>,
    QuicResponseSender,
    super::super::StreamProvider<StreamReceiver>,
) {
    runtime.block_on(async {
        let context = PipelineContext::new(());
        let registered = server.register_response(context.context());
        let (info, provider) = registered.into_parts();
        let sender =
            tokio::time::timeout(Duration::from_secs(5), pool.sender(context.context(), info))
                .await
                .expect("opening a QUIC response sender timed out")
                .unwrap();
        (context, sender, provider)
    })
}

/// Two worker runtimes serve one frontend through one pool, as two
/// external runtimes in one process do. Stopping the first leaves the
/// second runtime's bundle serving, and traffic on the second runtime
/// alone removes the stopped runtime's entry.
#[test]
fn stopped_runtime_leaves_other_runtime_bundle_serving() {
    let frontend = worker_runtime();
    let (shutdown, server) = frontend.block_on(async { test_server(RESPONSE_BUFFER_CAPACITY) });
    let pool = Arc::new(test_pool());
    let first_runtime = worker_runtime();
    let second_runtime = worker_runtime();

    let first = sender_on(&first_runtime, &pool, &server);
    let first_bundle = only_bundle(&pool);
    let second = sender_on(&second_runtime, &pool, &server);
    let bundles = cached_bundles(&pool);
    assert_eq!(bundles.len(), 2, "each Tokio runtime needs its own bundle");
    let second_bundle = bundles
        .into_iter()
        .find(|bundle| !Arc::ptr_eq(bundle, &first_bundle))
        .unwrap();

    drop((first, second));
    first_runtime.shutdown_timeout(Duration::from_secs(5));
    assert!(second_bundle.is_healthy());

    pool.next_prune_ms.store(0, Ordering::Relaxed);
    second_runtime.block_on(async {
        tokio::time::timeout(Duration::from_secs(30), async {
            let context = PipelineContext::new(());
            let registered = server.register_response(context.context());
            let (info, provider) = registered.into_parts();
            let mut sender = pool.sender(context.context(), info).await.unwrap();
            sender.send_prologue(None).await.unwrap();
            sender.send(Bytes::from_static(b"alive")).await.unwrap();
            sender.finish().await.unwrap();
            let mut receiver = provider.await.unwrap().unwrap();
            assert_eq!(
                receiver.rx.recv().await.unwrap(),
                Bytes::from_static(b"alive")
            );
            assert!(receiver.rx.recv().await.is_none());
        })
        .await
        .expect("a response on the surviving runtime timed out");
    });
    assert!(Arc::ptr_eq(&only_bundle(&pool), &second_bundle));
    frontend.block_on(async { shutdown.cancel() });
}

#[tokio::test]
async fn failed_connect_leaves_no_pool_entry() {
    let pool = test_pool();
    let key = ConnectionKey {
        address: "not-a-socket-address".to_string(),
        frontend_id: "unreachable".to_string(),
        certificate_sha256: "00".repeat(32),
        runtime: tokio::runtime::Handle::current().id(),
    };
    assert!(pool.connection(key).await.is_err());
    assert!(pool.connections.is_empty());
}

#[tokio::test]
async fn different_connection_keys_initialize_in_parallel() {
    let (shutdown, server) = test_server(RESPONSE_BUFFER_CAPACITY);
    let pool = test_pool();

    let blocked_key = ConnectionKey {
        address: "127.0.0.1:1".to_string(),
        frontend_id: "blocked".to_string(),
        certificate_sha256: "00".repeat(32),
        runtime: tokio::runtime::Handle::current().id(),
    };
    let blocked_entry = pool
        .connections
        .entry(blocked_key)
        .or_insert_with(|| Arc::new(ClientPoolEntry::new()))
        .clone();
    let blocked_reconnect = blocked_entry.reconnect.lock().await;

    let context = PipelineContext::new(());
    let registered = server.register_response(context.context());
    let (info, provider) = registered.into_parts();
    let sender = tokio::time::timeout(Duration::from_secs(1), pool.sender(context.context(), info))
        .await
        .expect("one frontend key must not wait for another key's reconnect mutex")
        .unwrap();

    drop(sender);
    drop(provider);
    drop(blocked_reconnect);
    shutdown.cancel();
}

#[tokio::test]
async fn bundle_failure_before_prologue_resolves_pending_provider() {
    let (shutdown, server) = test_server(RESPONSE_BUFFER_CAPACITY);
    let pool = test_pool();
    let context = PipelineContext::new(());
    let registered = server.register_response(context.context());
    let (info, provider) = registered.into_parts();
    let _sender = pool.sender(context.context(), info).await.unwrap();
    let bundle = only_bundle(&pool);
    bundle.connections[0].close(CLOSE_CODE_INVARIANT, b"test pre-prologue failure");

    let result = tokio::time::timeout(Duration::from_secs(2), provider)
        .await
        .expect("pending provider must resolve after bundle failure")
        .unwrap();
    let error = match result {
        Err(error) => error,
        Ok(_) => panic!("pre-prologue bundle failure unexpectedly opened a stream"),
    };
    assert!(error.contains("bundle failed"));
    tokio::time::timeout(Duration::from_secs(2), context.context().killed())
        .await
        .expect("bundle failure must kill the worker request context");
    shutdown.cancel();
}

#[tokio::test]
async fn full_mailbox_resets_only_its_registration() {
    let state = Arc::new(ServerState::default());
    let bundle_id = Uuid::new_v4();
    let full_id = Uuid::new_v4();
    let sibling_id = Uuid::new_v4();
    let (full_tx, mut full_rx) = mpsc::channel(1);
    full_tx.try_send(Bytes::from_static(b"occupied")).unwrap();
    let (sibling_tx, mut sibling_rx) = mpsc::channel(1);
    for (registration_id, sender) in [(full_id, full_tx), (sibling_id, sibling_tx)] {
        state.registration(registration_id).lock().active.insert(
            registration_id,
            ActiveResponse {
                sender,
                monitor_cancel: CancellationToken::new(),
                bundle_id,
                priority_ready: true,
                priority_draining: false,
                deferred: DeferredResponse::default(),
            },
        );
    }
    let instance = EndpointInstanceId {
        namespace: "n".to_string(),
        component: "c".to_string(),
        endpoint: "e".to_string(),
        instance_id: 1,
    };
    {
        let mut indexes = state.indexes.lock();
        indexes
            .registration_instance
            .insert(full_id, instance.clone());
        indexes
            .instance_registrations
            .insert(instance.clone(), vec![full_id]);
    }
    let (control_tx, mut control_rx) = mpsc::channel(4);

    process_server_frame(
        Frame::new(FrameKind::Data, full_id, Bytes::from_static(b"reset")),
        bundle_id,
        &state,
        &control_tx,
        1,
    )
    .await
    .unwrap();
    assert_eq!(control_rx.recv().await.unwrap().kind, FrameKind::Reset);
    assert!(
        !state
            .registration(full_id)
            .lock()
            .active
            .contains_key(&full_id)
    );
    assert!(
        !state
            .indexes
            .lock()
            .registration_instance
            .contains_key(&full_id)
    );
    assert_eq!(
        full_rx.recv().await.unwrap(),
        Bytes::from_static(b"occupied")
    );

    process_server_frame(
        Frame::new(FrameKind::Data, sibling_id, Bytes::from_static(b"sibling")),
        bundle_id,
        &state,
        &control_tx,
        1,
    )
    .await
    .unwrap();
    assert_eq!(
        sibling_rx.recv().await.unwrap(),
        Bytes::from_static(b"sibling")
    );
}

#[tokio::test]
async fn priority_delivery_failures_remove_all_registration_indexes() {
    for deferred_failure in [false, true] {
        let state = Arc::new(ServerState::default());
        let bundle_id = Uuid::new_v4();
        let registration_id = Uuid::new_v4();
        let (response_tx, _response_rx) = mpsc::channel(1);
        let mut deferred = DeferredResponse::default();
        if deferred_failure {
            deferred.push(Bytes::from_static(b"bulk")).unwrap();
        } else {
            response_tx
                .try_send(Bytes::from_static(b"occupied"))
                .unwrap();
        }
        state.registration(registration_id).lock().active.insert(
            registration_id,
            ActiveResponse {
                sender: response_tx,
                monitor_cancel: CancellationToken::new(),
                bundle_id,
                priority_ready: false,
                priority_draining: false,
                deferred,
            },
        );
        let instance = EndpointInstanceId {
            namespace: "n".to_string(),
            component: "c".to_string(),
            endpoint: "e".to_string(),
            instance_id: registration_id.as_u128() as u64,
        };
        {
            let mut indexes = state.indexes.lock();
            indexes
                .registration_instance
                .insert(registration_id, instance.clone());
            indexes
                .instance_registrations
                .insert(instance.clone(), vec![registration_id]);
        }
        let (control_tx, mut control_rx) = mpsc::channel(4);

        process_server_frame(
            Frame::new(
                FrameKind::FirstData,
                registration_id,
                Bytes::from_static(b"first"),
            ),
            bundle_id,
            &state,
            &control_tx,
            1,
        )
        .await
        .unwrap();

        assert_eq!(control_rx.recv().await.unwrap().kind, FrameKind::Reset);
        assert!(
            !state
                .registration(registration_id)
                .lock()
                .active
                .contains_key(&registration_id)
        );
        let indexes = state.indexes.lock();
        assert!(!indexes.registration_instance.contains_key(&registration_id));
        assert!(!indexes.instance_registrations.contains_key(&instance));
    }
}

#[test]
fn fingerprint_round_trip() {
    let fingerprint = [0x5a; 32];
    assert_eq!(
        decode_fingerprint(&encode_hex(&fingerprint)).unwrap(),
        fingerprint
    );
    assert!(decode_fingerprint(&"é".repeat(32)).is_err());
}

#[tokio::test]
async fn server_drop_cancels_accept_loops_and_closes_endpoints() {
    let (shutdown, server) = test_server(1);
    assert_eq!(server.endpoints.len(), SERVER_ENDPOINTS);
    let accept_shutdown = server.shutdown.clone();
    drop(server);
    assert!(accept_shutdown.is_cancelled());
    assert!(!shutdown.is_cancelled());
}

#[cfg(target_os = "linux")]
#[test]
fn primary_udp_bind_is_exclusive_before_reuseport_siblings_join() {
    let ephemeral = "127.0.0.1:0".parse().unwrap();
    let primary = bind_server_udp(ephemeral, false).unwrap();
    let bound = primary.local_addr().unwrap();
    let sibling = bind_server_udp(bound, true).unwrap();
    assert_eq!(sibling.local_addr().unwrap(), bound);

    let other_primary = bind_server_udp(ephemeral, false).unwrap();
    assert_ne!(other_primary.local_addr().unwrap(), bound);
}

#[tokio::test]
async fn graceful_shutdown_keeps_established_quic_responses_open() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::graceful_shutdown_keeps_established_quic_responses_open"
        ),
        &[("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")],
    ) {
        return;
    }

    let wait = Duration::from_secs(5);
    let runtime = crate::Runtime::from_current().unwrap();
    let mut config = crate::distributed::DistributedConfig::process_local();
    config.response_plane = Some(crate::pipeline::network::ResponsePlaneMode::Quic);
    let drt = crate::DistributedRuntime::new(runtime, config)
        .await
        .unwrap();
    let server = drt.quic_response_server().await.unwrap();

    // Holds the drain open, as the frontend does while HTTP responses finish.
    let drain = drt.register_graceful_task();

    let context = PipelineContext::new(());
    let (connection_info, provider) = server.register_response(context.context()).into_parts();
    let pool = test_pool();
    let mut sender = pool
        .sender(context.context(), connection_info)
        .await
        .unwrap();
    sender.send_prologue(None).await.unwrap();
    let mut receiver = tokio::time::timeout(wait, provider)
        .await
        .unwrap()
        .unwrap()
        .unwrap();

    drt.shutdown();
    tokio::time::timeout(wait, drt.child_token().cancelled())
        .await
        .unwrap();
    assert!(
        !server.shutdown.is_cancelled(),
        "the QUIC server must stay open while the drain waits for responses"
    );

    sender
        .send(Bytes::from_static(b"during-drain"))
        .await
        .expect("an established response must stay writable during the drain");
    let item = tokio::time::timeout(wait, receiver.rx.recv())
        .await
        .unwrap();
    assert_eq!(item, Some(Bytes::from_static(b"during-drain")));

    sender.finish().await.unwrap();
    drop(drain);
    tokio::time::timeout(wait, drt.primary_token().cancelled())
        .await
        .unwrap();
    assert!(
        server.shutdown.is_cancelled(),
        "the QUIC server must shut down once the drain finishes"
    );
}
