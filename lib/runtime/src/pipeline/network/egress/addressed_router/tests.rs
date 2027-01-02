// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    AddressedPushRouter, AddressedRequest, CONTROL_MESSAGE_MAX_BYTES, ConnectionInfo,
    FIRST_RESPONSE_GUARD_CONTEXT_KEY, FirstResponseGuard, RequestControlMessage,
    RequestPlaneClient, RequestPlanePayloadCodec, RequestType, ResponseType, TwoPartCodec,
    attach_first_response_guard, build_request_envelope, dispatch_with_first_response_guard,
    payload_codec_for_worker, propagate_first_response_guard, serialize_control_message,
    try_acquire_retained_dispatch_permit,
};
use crate::{
    component::{Instance, TransportType},
    engine::AsyncEngine,
    error::{ErrorType, match_error_chain},
    pipeline::{
        AsyncEngineContextProvider, Context, ManyOut, ResponseStream,
        network::{
            egress::unified_client::Headers,
            tcp::{client::TcpClient, server::TcpStreamServer},
        },
    },
    protocols::annotated::Annotated,
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc, time::Duration};
use tokio::sync::{Semaphore, oneshot, oneshot::error::TryRecvError};
use tokio_stream::{StreamExt, wrappers::ReceiverStream};

struct DropSignal(Option<oneshot::Sender<()>>);

impl Drop for DropSignal {
    fn drop(&mut self) {
        if let Some(sender) = self.0.take() {
            let _ = sender.send(());
        }
    }
}

fn base_control_message(metadata: BTreeMap<String, String>) -> RequestControlMessage {
    RequestControlMessage {
        id: "request-123".to_string(),
        request_type: RequestType::SingleIn,
        response_type: ResponseType::ManyOut,
        payload_codec: RequestPlanePayloadCodec::Json,
        connection_info: ConnectionInfo {
            transport: "tcp".to_string(),
            info: "{}".to_string(),
        },
        metadata,
        frontend_send_ts_ns: None,
        request_stream_connection_info: None,
    }
}

#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
struct TestRequest {
    value: u64,
}

#[tokio::test]
async fn quic_router_delivers_data_after_successful_wait() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::quic_router_delivers_data_after_successful_wait"
        ),
        &[],
    ) {
        return;
    }

    use super::{AddressedPushRouter, AddressedRequest, RequestPlaneClient, quic_response, tcp};
    use crate::pipeline::{AsyncEngine, SingleIn};
    use bytes::Bytes;
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    // Capture the request envelope, but exercise the real router and QUIC response plane.
    struct CaptureRequest(mpsc::Sender<RequestControlMessage>);

    #[async_trait::async_trait]
    impl RequestPlaneClient for CaptureRequest {
        async fn send_request(
            &self,
            _address: String,
            payload: Bytes,
            _headers: super::super::unified_client::Headers,
        ) -> anyhow::Result<Bytes> {
            let message = TwoPartCodec::default().decode_message(payload)?;
            let control = serde_json::from_slice(&message.header)?;
            self.0.send(control).await?;
            Ok(Bytes::new())
        }

        fn transport_name(&self) -> &'static str {
            "test"
        }

        fn is_healthy(&self) -> bool {
            true
        }
    }

    let shutdown = CancellationToken::new();
    let _shutdown_guard = shutdown.clone().drop_guard();
    tokio::time::timeout(Duration::from_secs(10), async {
        let address = "127.0.0.1:0".parse().unwrap();
        let responses = quic_response::QuicResponseServer::new(address, address, shutdown).unwrap();
        // The router also needs a TCP request-callback server. Isolate its TLS
        // configuration from tests that change the process-wide environment.
        let callbacks = temp_env::async_with_vars(
            [
                ("DYN_TCP_TLS_CERT_PATH", None::<&str>),
                ("DYN_TCP_TLS_KEY_PATH", None),
                ("DYN_TCP_TLS_CLIENT_CA_CERT_PATH", None),
            ],
            tcp::server::TcpStreamServer::new(
                tcp::server::ServerOptions::builder()
                    .interface(Some("127.0.0.1".to_string()))
                    .build()
                    .unwrap(),
            ),
        )
        .await
        .unwrap();
        let (request_tx, mut request_rx) = mpsc::channel(1);
        let router = AddressedPushRouter::new_quic(
            Arc::new(CaptureRequest(request_tx)),
            callbacks,
            responses,
        );
        let removed = Instance {
            component: "worker".to_string(),
            endpoint: "generate".to_string(),
            namespace: "default".to_string(),
            instance_id: 42,
            transport: TransportType::Nats("worker.generate".to_string()),
            device_type: None,
            request_plane_codec: None,
        };
        router
            .cancel_instance_streams(&removed.endpoint_instance_id())
            .await;
        let rejected = SingleIn::new(AddressedRequest::with_instance(
            42_u64,
            "test".to_string(),
            removed,
        ));
        let result: anyhow::Result<ManyOut<Annotated<u64>>> = router.generate(rejected).await;
        let error = result.expect_err("tombstoned worker must reject before sending");
        assert!(match_error_chain(
            error.as_ref(),
            &[ErrorType::Disconnected],
            &[]
        ));
        assert!(matches!(
            request_rx.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));

        let request = SingleIn::new(AddressedRequest::new(42_u64, "test".to_string()));
        let pool = quic_response::QuicResponseClientPool::from_env().unwrap();
        let (response, (mut sender, payload_codec)) =
            tokio::join!(router.generate(request), async {
                let control = request_rx.recv().await.unwrap();
                let worker_context =
                    Context::with_id_and_metadata((), control.id, control.metadata);
                let mut sender = pool
                    .sender(worker_context.context(), control.connection_info)
                    .await
                    .unwrap();
                sender.send_prologue(None).await.unwrap();
                (sender, control.payload_codec)
            });

        // Send data only after generate() returns through wait(), so cleanup on
        // success cannot be hidden by data buffered before the handshake finishes.
        let mut response: ManyOut<Annotated<u64>> = response.unwrap();
        // The first item uses QUIC's priority lane; the second uses its bulk lane.
        for value in [1_u64, 2] {
            sender
                .send(
                    payload_codec
                        .encode(&super::NetworkStreamWrapper {
                            data: Some(Annotated::from_data(value)),
                            complete_final: value == 2,
                        })
                        .unwrap()
                        .into(),
                )
                .await
                .unwrap();
            let item = response
                .next()
                .await
                .expect("QUIC stream ended before delivering data");
            assert!(
                item.error.is_none(),
                "unexpected QUIC response error: {:?}",
                item.error
            );
            assert_eq!(item.data, Some(value));
        }
        sender.finish().await.unwrap();
        assert!(
            response.next().await.is_none(),
            "QUIC stream must end after all data"
        );
    })
    .await
    .expect("QUIC router did not deliver the established response stream");
}

#[tokio::test]
async fn malformed_response_payload_has_backend_protocol_class() {
    for codec in [
        RequestPlanePayloadCodec::Json,
        RequestPlanePayloadCodec::Msgpack,
    ] {
        let (tx, rx) = tokio::sync::mpsc::channel(2);
        let malformed = super::NetworkStreamWrapper {
            data: Some(Annotated::from_data(
                serde_json::json!({"unexpected": "shape"}),
            )),
            complete_final: false,
        };
        tx.send(codec.encode(&malformed).unwrap().into())
            .await
            .unwrap();
        let complete = super::NetworkStreamWrapper::<Annotated<u64>> {
            data: None,
            complete_final: true,
        };
        tx.send(codec.encode(&complete).unwrap().into())
            .await
            .unwrap();
        drop(tx);

        super::REQUEST_PLANE_INFLIGHT.inc();
        let mut response = super::decode_response_stream::<Annotated<u64>>(
            rx.into(),
            Context::new(()).context(),
            std::time::Instant::now(),
            std::time::Instant::now(),
            super::InflightGuard::new(),
            codec,
        );
        tokio::time::timeout(Duration::from_secs(1), async {
            let error = response.next().await.unwrap().error.unwrap();
            assert_eq!(error.class(), super::ErrorClass::BackendProtocol);
            assert!(response.next().await.is_none());
        })
        .await
        .expect("malformed response and completion must be delivered");
    }
}

#[tokio::test]
async fn velo_transport_error_is_reported_only_for_active_requests() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::velo_transport_error_is_reported_only_for_active_requests"
        ),
        &[("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")],
    ) {
        return;
    }
    let runtime = crate::Runtime::from_current().unwrap();
    let service = runtime.velo_response_service().service().await.unwrap();
    for state in ["active", "stopped", "killed", "complete"] {
        let context = Context::new(()).context();
        let registered = service.register_response(context.clone(), false).unwrap();
        let mut sender = service
            .sender(
                Context::new(()).context(),
                registered.connection_info.clone(),
                None,
            )
            .await
            .unwrap();
        sender.send_prologue(None).await.unwrap();
        let receiver = registered.wait().await.unwrap().unwrap();
        if state == "complete" {
            sender
                .send(
                    RequestPlanePayloadCodec::Json
                        .encode(&super::NetworkStreamWrapper::<Annotated<u64>> {
                            data: None,
                            complete_final: true,
                        })
                        .unwrap()
                        .into(),
                )
                .await
                .unwrap();
        }
        sender.abort().await.unwrap();
        match state {
            "stopped" => context.stop_generating(),
            "killed" => context.kill(),
            _ => {}
        }
        super::REQUEST_PLANE_INFLIGHT.inc();
        let mut response = super::decode_response_stream::<Annotated<u64>>(
            receiver.rx,
            context,
            std::time::Instant::now(),
            std::time::Instant::now(),
            super::InflightGuard::new(),
            RequestPlanePayloadCodec::Json,
        );
        if state == "active" {
            assert_eq!(
                response.next().await.unwrap().error.unwrap().error_type(),
                ErrorType::Disconnected
            );
        }
        assert!(
            response.next().await.is_none(),
            "unexpected error after {state}"
        );
    }
    runtime.velo_response_service().shutdown().await;
}

#[test]
fn legacy_worker_without_codec_metadata_receives_json() {
    let worker = Instance {
        component: "worker".to_string(),
        endpoint: "generate".to_string(),
        namespace: "default".to_string(),
        instance_id: 42,
        transport: TransportType::Nats("worker.generate".to_string()),
        device_type: None,
        request_plane_codec: None,
    };
    let payload_codec = payload_codec_for_worker(Some(&worker));
    assert_eq!(payload_codec, RequestPlanePayloadCodec::Json);

    let request = TestRequest { value: 123 };
    let buffer = build_request_envelope(
        &Context::new(()),
        ConnectionInfo {
            transport: "tcp".to_string(),
            info: "{}".to_string(),
        },
        None,
        Some(&request),
        payload_codec,
    )
    .expect("legacy-worker request envelope should encode");
    let message = TwoPartCodec::default()
        .decode_message(buffer)
        .expect("request envelope should decode");

    let control: RequestControlMessage = serde_json::from_slice(&message.header).unwrap();
    assert_eq!(control.payload_codec, RequestPlanePayloadCodec::Json);
    assert_eq!(
        serde_json::from_slice::<TestRequest>(&message.data).unwrap(),
        request
    );
}

#[test]
fn request_envelope_matches_two_part_wire_bytes() {
    let context = Context::new(());
    let payload = "x".repeat(1024 * 1024);
    let conn = || ConnectionInfo {
        transport: "tcp".to_string(),
        info: "{}".to_string(),
    };
    for codec in [
        RequestPlanePayloadCodec::Json,
        RequestPlanePayloadCodec::Msgpack,
    ] {
        for request in [Some(&payload), None] {
            let many_in = request.is_none();
            let frame =
                build_request_envelope(&context, conn(), many_in.then(conn), request, codec)
                    .unwrap();
            let mut control = base_control_message(context.metadata().clone());
            control.id = context.id().to_string();
            control.connection_info = conn();
            control.payload_codec = codec;
            if many_in {
                control.request_type = RequestType::ManyIn;
                control.request_stream_connection_info = Some(conn());
            }
            let header = serialize_control_message(&control).unwrap();
            let body = request
                .map(|r| codec.encode(r).unwrap())
                .unwrap_or_default();
            // Both encoders share the prefix writer, so check the wire layout independently.
            assert_eq!(&frame[..8], &(header.len() as u64).to_be_bytes());
            assert_eq!(&frame[8..16], &(body.len() as u64).to_be_bytes());
            let (wire_header, wire_body) = frame[24..].split_at(header.len());
            assert_eq!(wire_header, header.as_slice());
            assert_eq!(wire_body, body.as_slice());
            let checksum = if cfg!(debug_assertions) {
                xxhash_rust::xxh3::xxh3_64(&frame[24..])
            } else {
                0
            };
            assert_eq!(&frame[16..24], &checksum.to_be_bytes());
        }
    }
}

#[test]
fn serialize_control_message_succeeds_under_limit() {
    let mut metadata = BTreeMap::new();
    metadata.insert("x-tiny-blob".to_string(), "alpha".to_string());

    let ctrl = serialize_control_message(&base_control_message(metadata))
        .expect("control message should serialize under the limit");
    assert!(ctrl.len() <= CONTROL_MESSAGE_MAX_BYTES);
}

#[test]
fn serialize_control_message_errors_over_limit() {
    let mut metadata = BTreeMap::new();
    metadata.insert(
        "x-large-blob".to_string(),
        "x".repeat(CONTROL_MESSAGE_MAX_BYTES),
    );

    let err = serialize_control_message(&base_control_message(metadata))
        .expect_err("oversized control message should fail")
        .to_string();
    assert!(err.contains("request control message too large"));
    assert!(err.contains(&CONTROL_MESSAGE_MAX_BYTES.to_string()));
}

#[test]
fn propagated_first_response_guard_is_taken_once() {
    let (guard_dropped_tx, mut guard_dropped_rx) = oneshot::channel();
    let mut source_context = Context::new(());
    attach_first_response_guard(
        &mut source_context,
        Arc::new(DropSignal(Some(guard_dropped_tx))),
    );
    let mut derived_context = Context::new(());
    propagate_first_response_guard(&source_context, &mut derived_context).unwrap();

    let source_guard = source_context
        .get::<FirstResponseGuard>(FIRST_RESPONSE_GUARD_CONTEXT_KEY)
        .unwrap();
    let derived_guard = derived_context
        .get::<FirstResponseGuard>(FIRST_RESPONSE_GUARD_CONTEXT_KEY)
        .unwrap();
    let retained = derived_guard.take().expect("derived context should win");
    assert!(source_guard.take().is_none());

    drop(retained);
    assert_eq!(guard_dropped_rx.try_recv(), Ok(()));
}

#[tokio::test]
async fn first_response_guard_defers_cancellation_until_prologue() {
    #[derive(Serialize)]
    struct SignalsDrop {
        value: u64,
        #[serde(skip)]
        _dropped: DropSignal,
    }

    struct CapturingClient(tokio::sync::mpsc::Sender<ConnectionInfo>);

    #[async_trait::async_trait]
    impl RequestPlaneClient for CapturingClient {
        async fn send_request(
            &self,
            _address: String,
            payload: bytes::Bytes,
            _headers: Headers,
        ) -> anyhow::Result<bytes::Bytes> {
            let message = TwoPartCodec::default().decode_message(payload)?;
            let control: RequestControlMessage = serde_json::from_slice(&message.header)?;
            self.0.send(control.connection_info).await?;
            Ok(bytes::Bytes::new())
        }

        fn transport_name(&self) -> &'static str {
            "capturing"
        }

        fn is_healthy(&self) -> bool {
            true
        }
    }

    temp_env::async_with_vars(
        [
            ("DYN_TCP_RESPONSE_STREAM_HOST", Some("127.0.0.1")),
            ("DYN_VELO_RESPONSE_TRANSPORT", Some("tcp")),
            ("DYN_TCP_TLS_CERT_PATH", None::<&str>),
            ("DYN_TCP_TLS_KEY_PATH", None),
            ("DYN_TCP_TLS_CLIENT_CA_CERT_PATH", None),
            ("DYN_TCP_TLS_CA_CERT_PATH", None),
            ("DYN_TCP_TLS_INSECURE", None),
            ("DYN_TCP_TLS_CLIENT_CERT_PATH", None),
            ("DYN_TCP_TLS_CLIENT_KEY_PATH", None),
        ],
        async {
            tokio::time::timeout(Duration::from_secs(5), async {
                let runtime = crate::Runtime::from_current().unwrap();
                for velo in [false, true] {
                    let service = if velo {
                        Some(runtime.velo_response_service().service().await.unwrap())
                    } else {
                        None
                    };
                    let server = TcpStreamServer::new(
                        TcpStreamServer::options_builder()
                            .interface(Some("127.0.0.1".to_string()))
                            .build()
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                    let (connection_tx, mut connection_rx) = tokio::sync::mpsc::channel(1);
                    let client = Arc::new(CapturingClient(connection_tx));
                    let router = if let Some(service) = &service {
                        Arc::new(AddressedPushRouter {
                            req_client: client,
                            request_callbacks: server,
                            responses: super::ResponseServer::Registered(service.clone()),
                        })
                    } else {
                        AddressedPushRouter::new(client, server).unwrap()
                    };
                    let (guard_dropped_tx, mut guard_dropped_rx) = oneshot::channel();
                    let (request_dropped_tx, mut request_dropped_rx) = oneshot::channel();
                    let mut request = Context::new(AddressedRequest::new(
                        SignalsDrop {
                            value: 1,
                            _dropped: DropSignal(Some(request_dropped_tx)),
                        },
                        "worker".into(),
                    ));
                    attach_first_response_guard(
                        &mut request,
                        Arc::new(DropSignal(Some(guard_dropped_tx))),
                    );
                    let context = request.context();
                    let generation = tokio::spawn(async move {
                        let response: ManyOut<Annotated<u64>> = router.generate(request).await?;
                        Ok::<_, anyhow::Error>(response)
                    });
                    let connection_info = connection_rx.recv().await.unwrap();
                    // The frame is sent: the typed request is gone, the guard is not.
                    assert_eq!(request_dropped_rx.try_recv(), Ok(()));
                    assert_eq!(guard_dropped_rx.try_recv(), Err(TryRecvError::Empty));
                    let worker_context = Context::with_id_and_metadata(
                        (),
                        context.id().to_string(),
                        Default::default(),
                    )
                    .context();
                    let (mut tcp_sender, mut velo_sender) = if let Some(service) = service {
                        (
                            None,
                            Some(
                                service
                                    .sender(worker_context.clone(), connection_info, None)
                                    .await
                                    .unwrap(),
                            ),
                        )
                    } else {
                        (
                            Some(
                                TcpClient::create_response_stream(
                                    worker_context.clone(),
                                    connection_info,
                                    None,
                                )
                                .await
                                .unwrap(),
                            ),
                            None,
                        )
                    };

                    for kill in [false, true] {
                        if kill {
                            context.kill();
                        } else {
                            context.stop_generating();
                        }
                        tokio::time::pause();
                        tokio::time::advance(Duration::from_millis(100)).await;
                        tokio::time::resume();
                        assert!(!worker_context.is_stopped());
                        assert_eq!(guard_dropped_rx.try_recv(), Err(TryRecvError::Empty));
                        assert!(!generation.is_finished());
                    }

                    if let Some(sender) = &mut tcp_sender {
                        sender
                            .send_prologue(Some("worker setup failed".into()))
                            .await
                            .unwrap();
                    } else {
                        velo_sender
                            .as_mut()
                            .unwrap()
                            .send_prologue(Some(
                                crate::pipeline::network::StreamPrologueError::from_message(
                                    "worker setup failed",
                                ),
                            ))
                            .await
                            .unwrap();
                    }
                    let mut response = generation.await.unwrap().unwrap();
                    assert!(response.context().is_killed());
                    assert!(response.next().await.is_none());
                    guard_dropped_rx.await.unwrap();
                }
                runtime.velo_response_service().shutdown().await;
            })
            .await
            .expect("guarded dispatch did not complete after the error prologue");
        },
    )
    .await;
}

#[tokio::test]
async fn first_response_guard_outlives_cancelled_dispatch_waiter() {
    let (raw_tx, raw_rx) = tokio::sync::mpsc::channel(1);
    let response_context = Context::new(()).context();
    let (dispatch_started_tx, dispatch_started_rx) = oneshot::channel();
    let (release_dispatch_tx, release_dispatch_rx) = oneshot::channel();
    let (guard_dropped_tx, mut guard_dropped_rx) = oneshot::channel();
    let mut source_context = Context::new(());
    attach_first_response_guard(
        &mut source_context,
        Arc::new(DropSignal(Some(guard_dropped_tx))),
    );
    let mut derived_context = Context::new(());
    propagate_first_response_guard(&source_context, &mut derived_context).unwrap();
    let guard = derived_context
        .get::<FirstResponseGuard>(FIRST_RESPONSE_GUARD_CONTEXT_KEY)
        .unwrap()
        .take()
        .unwrap();
    drop(source_context);
    drop(derived_context);
    let permits = Arc::new(Semaphore::new(1));
    let permit = try_acquire_retained_dispatch_permit(&permits).unwrap();

    let waiter = tokio::spawn(dispatch_with_first_response_guard(
        async move {
            let _ = dispatch_started_tx.send(());
            let _ = release_dispatch_rx.await;
            let response: ManyOut<Annotated<u64>> =
                ResponseStream::new(Box::pin(ReceiverStream::new(raw_rx)), response_context);
            Ok(response)
        },
        guard,
        permit,
        None,
    ));

    dispatch_started_rx.await.unwrap();
    waiter.abort();
    let _ = waiter.await;
    assert_eq!(guard_dropped_rx.try_recv(), Err(TryRecvError::Empty));
    let error = try_acquire_retained_dispatch_permit(&permits).unwrap_err();
    assert!(match_error_chain(
        error.as_ref(),
        &[ErrorType::ResourceExhausted],
        &[],
    ));

    release_dispatch_tx.send(()).unwrap();
    raw_tx.send(Annotated::from_data(1_u64)).await.unwrap();
    tokio::time::timeout(Duration::from_secs(1), guard_dropped_rx)
        .await
        .expect("source guard was not released after the first worker response")
        .unwrap();
    let released_permit = tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            if let Ok(permit) = try_acquire_retained_dispatch_permit(&permits) {
                break permit;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("retained dispatch permit was not released");
    drop(released_permit);
}

/// The retained deadline starts at the ACK. On expiry the caller gets a
/// `ResponseTimeout` while the detached dispatch keeps its guard and permit
/// until the worker's first response.
#[tokio::test]
async fn retained_establish_timeout_starts_at_ack_and_keeps_guard() {
    let (raw_tx, raw_rx) = tokio::sync::mpsc::channel(1);
    let response_context = Context::new(()).context();
    let (acked_tx, acked_rx) = oneshot::channel();
    let (ack_tx, ack_rx) = oneshot::channel::<()>();
    let (release_dispatch_tx, release_dispatch_rx) = oneshot::channel::<()>();
    let (guard_dropped_tx, mut guard_dropped_rx) = oneshot::channel();
    let permits = Arc::new(Semaphore::new(1));
    let permit = try_acquire_retained_dispatch_permit(&permits).unwrap();
    let timeout = Duration::from_millis(100);

    let mut waiter = tokio::spawn(dispatch_with_first_response_guard(
        async move {
            let _ = ack_rx.await;
            let _ = acked_tx.send(());
            let _ = release_dispatch_rx.await;
            let response: ManyOut<Annotated<u64>> =
                ResponseStream::new(Box::pin(ReceiverStream::new(raw_rx)), response_context);
            Ok(response)
        },
        Arc::new(DropSignal(Some(guard_dropped_tx))),
        permit,
        Some((timeout, acked_rx)),
    ));

    assert!(
        tokio::time::timeout(timeout * 3, &mut waiter)
            .await
            .is_err(),
        "time before the ACK must not count against the establish timeout"
    );

    ack_tx.send(()).unwrap();
    let error = tokio::time::timeout(Duration::from_secs(5), waiter)
        .await
        .expect("waiter did not time out after the ACK")
        .unwrap()
        .expect_err("dispatch without a response stream must time out");
    assert!(
        match_error_chain(error.as_ref(), &[ErrorType::ResponseTimeout], &[]),
        "expected ResponseTimeout, got: {error}"
    );
    assert_eq!(guard_dropped_rx.try_recv(), Err(TryRecvError::Empty));
    assert!(try_acquire_retained_dispatch_permit(&permits).is_err());

    release_dispatch_tx.send(()).unwrap();
    raw_tx.send(Annotated::from_data(1_u64)).await.unwrap();
    tokio::time::timeout(Duration::from_secs(1), guard_dropped_rx)
        .await
        .expect("guard was not released after the first worker response")
        .unwrap();
}

/// A retained dispatch that fails before the ACK reports its own error,
/// not a response timeout.
#[tokio::test]
async fn retained_establish_timeout_passes_through_pre_ack_error() {
    let (acked_tx, acked_rx) = oneshot::channel::<()>();
    let permits = Arc::new(Semaphore::new(1));
    let permit = try_acquire_retained_dispatch_permit(&permits).unwrap();
    let (guard_dropped_tx, _guard_dropped_rx) = oneshot::channel();

    let error = tokio::time::timeout(
        Duration::from_secs(5),
        dispatch_with_first_response_guard::<_, Annotated<u64>>(
            async move {
                drop(acked_tx);
                Err(anyhow::anyhow!(
                    crate::error::DynamoError::builder()
                        .error_type(ErrorType::ConnectionTimeout)
                        .message("request plane send timed out")
                        .build()
                ))
            },
            Arc::new(DropSignal(Some(guard_dropped_tx))),
            permit,
            Some((Duration::from_millis(50), acked_rx)),
        ),
    )
    .await
    .expect("waiter must resolve with the dispatch error")
    .expect_err("dispatch error must propagate");
    assert!(
        match_error_chain(error.as_ref(), &[ErrorType::ConnectionTimeout], &[]),
        "expected the dispatch error, got: {error}"
    );
    assert!(
        !match_error_chain(error.as_ref(), &[ErrorType::ResponseTimeout], &[]),
        "a pre-ACK failure must not be reported as a response timeout"
    );
}

#[tokio::test]
async fn dropping_handed_off_tail_closes_upstream() {
    let (raw_tx, raw_rx) = tokio::sync::mpsc::channel(1);
    let response_context = Context::new(()).context();
    let (guard_dropped_tx, guard_dropped_rx) = oneshot::channel();
    let permits = Arc::new(Semaphore::new(1));
    let permit = try_acquire_retained_dispatch_permit(&permits).unwrap();
    let mut response = dispatch_with_first_response_guard(
        async move {
            let response: ManyOut<Annotated<u64>> =
                ResponseStream::new(Box::pin(ReceiverStream::new(raw_rx)), response_context);
            Ok(response)
        },
        Arc::new(DropSignal(Some(guard_dropped_tx))),
        permit,
        None,
    )
    .await
    .unwrap();

    raw_tx.send(Annotated::from_data(1_u64)).await.unwrap();
    assert_eq!(response.next().await.unwrap().data, Some(1));
    tokio::time::timeout(Duration::from_secs(1), guard_dropped_rx)
        .await
        .expect("source guard was not released after the first worker response")
        .unwrap();

    drop(response);
    tokio::time::timeout(Duration::from_secs(1), raw_tx.closed())
        .await
        .expect("dropping the caller stream did not close the upstream tail");
}
