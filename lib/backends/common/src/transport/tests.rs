// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cell::Cell;
use std::io;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::transport::pool::connect_pool_with;
use crate::transport::{GrpcChannelPool, GrpcEndpoint, GrpcTransportConfig, lazy_channel};
use crate::{BackendError, ErrorType};
use tokio::net::UnixListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tokio::time::{Instant, sleep, timeout};
use tokio_stream::wrappers::UnixListenerStream;
use tonic::codegen::http;
use tonic::transport::Channel;
use tonic_health::pb::HealthCheckRequest;
use tonic_health::pb::health_check_response::ServingStatus;
use tonic_health::pb::health_client::HealthClient;
use tower::util::MapRequestLayer;

#[test]
fn traced_request_uses_the_current_span_and_only_w3c_headers() {
    use tracing_subscriber::layer::SubscriberExt;

    let _interest = crate::test_utils::tracing_interest_guard();
    tracing::subscriber::with_default(tracing_subscriber::registry(), || {
        tracing::info_span!("engine.generate").in_scope(|| {
            assert!(super::traced_request(()).metadata().is_empty());
        });
    });

    let subscriber =
        tracing_subscriber::registry().with(dynamo_runtime::logging::DistributedTraceIdLayer);
    tracing::subscriber::with_default(subscriber, || {
        for (trace_id, span_id) in [
            ("00000000000000000000000000000000", "b7ad6b7169203331"),
            ("0af7651916cd43dd8448eb211c80319c", "0000000000000000"),
            ("0AF7651916CD43DD8448EB211C80319C", "b7ad6b7169203331"),
        ] {
            let span = tracing::info_span!(
                "engine.generate",
                trace_id,
                span_id,
                tracestate = "vendor=one"
            );
            let request = span.in_scope(|| super::traced_request(()));
            assert!(request.metadata().is_empty());
        }
        for (tracestate, expected) in [
            (Some("vendor=opaque"), Some("vendor=opaque")),
            (None, None),
            (Some("vendor=bad\r\nother=header"), None),
            (Some("invalid"), None),
        ] {
            let span = tracing::info_span!(
                "engine.generate",
                trace_id = "0af7651916cd43dd8448eb211c80319c",
                parent_id = "1111111111111111",
                span_id = "b7ad6b7169203331",
                trace_flags = "01",
                tracestate,
                request_id = "internal",
                x_request_id = "external",
            );
            let request = span.in_scope(|| super::traced_request(()));
            let metadata = request.metadata();
            assert_eq!(metadata.len(), if expected.is_some() { 2 } else { 1 });
            assert_eq!(
                metadata.get("traceparent").unwrap(),
                "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
            );
            assert_eq!(
                metadata.get("tracestate").map(|v| v.to_str().unwrap()),
                expected
            );
        }
    });
}

fn config() -> GrpcTransportConfig {
    GrpcTransportConfig {
        connections: NonZeroUsize::new(3).unwrap(),
        connect_attempt_timeout: Duration::from_millis(80),
        retry_interval: Duration::from_millis(10),
        startup_deadline: Duration::from_millis(100),
        ..GrpcTransportConfig::default()
    }
}

#[test]
fn as_parameters_the_durations_are_whole_seconds_and_a_missing_key_keeps_the_default() {
    let parameters: GrpcTransportConfig = serde_json::from_str(
        r#"{"connections": 2, "connect_attempt_timeout_secs": 7, "startup_deadline_secs": 11}"#,
    )
    .unwrap();
    assert_eq!(
        parameters,
        GrpcTransportConfig {
            connections: NonZeroUsize::new(2).unwrap(),
            connect_attempt_timeout: Duration::from_secs(7),
            startup_deadline: Duration::from_secs(11),
            ..GrpcTransportConfig::default()
        }
    );
    assert_eq!(
        serde_json::from_str::<GrpcTransportConfig>("{}").unwrap(),
        GrpcTransportConfig::default()
    );
    // The key carries its unit, and a mistyped one fails.
    assert!(serde_json::from_str::<GrpcTransportConfig>(r#"{"retry_interval": 1}"#).is_err());
    // A zero fails here, when the parameters are resolved, as it does on the sidecars' flags.
    for zero in [
        r#"{"connections": 0}"#,
        r#"{"max_message_size_bytes": 0}"#,
        r#"{"connect_attempt_timeout_secs": 0}"#,
        r#"{"retry_interval_secs": 0}"#,
        r#"{"startup_deadline_secs": 0}"#,
    ] {
        assert!(
            serde_json::from_str::<GrpcTransportConfig>(zero).is_err(),
            "{zero}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn failed_connection_retries_then_pool_contains_every_slot() {
    let attempts = Cell::new(0);
    let started = Instant::now();
    let channels = connect_pool_with("test", "in-memory", config(), false, |slot, timeout| {
        assert_eq!(timeout, Duration::from_millis(80));
        let attempt = attempts.get();
        attempts.set(attempt + 1);
        async move {
            if attempt == 0 {
                Err(io::Error::other("initial failure"))
            } else {
                Ok(slot)
            }
        }
    })
    .await
    .unwrap();
    assert_eq!(channels, vec![1, 2, 3]);
    assert_eq!(attempts.get(), 4);
    assert_eq!(started.elapsed(), Duration::from_millis(10));
}

#[tokio::test(start_paused = true)]
async fn later_pool_slots_share_the_original_deadline() {
    let observed = std::cell::RefCell::new(Vec::new());
    let started = Instant::now();
    let error = connect_pool_with("test", "in-memory", config(), false, |slot, timeout| {
        observed.borrow_mut().push((slot, timeout));
        async move {
            if slot == 1 {
                sleep(Duration::from_millis(70)).await;
                Ok(slot)
            } else {
                std::future::pending::<Result<usize, io::Error>>().await
            }
        }
    })
    .await
    .unwrap_err();
    assert_eq!(started.elapsed(), Duration::from_millis(100));
    assert_eq!(
        *observed.borrow(),
        vec![
            (1, Duration::from_millis(80)),
            (2, Duration::from_millis(30)),
            (3, Duration::from_millis(30))
        ]
    );
    assert_eq!(
        error.error_type(),
        ErrorType::Backend(BackendError::CannotConnect)
    );
    assert!(error.to_string().contains("pool slot 2"));
    assert!(error.to_string().contains("exceeded the startup deadline"));
}

#[tokio::test(start_paused = true)]
async fn retry_wait_is_capped_and_last_failure_is_preserved() {
    let mut transport = config();
    transport.retry_interval = Duration::from_millis(60);
    let attempts = Cell::new(0);
    let started = Instant::now();
    let error = connect_pool_with("test", "in-memory", transport, false, |_, _| {
        let attempt = attempts.get();
        attempts.set(attempt + 1);
        async move {
            Err::<(), _>(io::Error::other(if attempt == 0 {
                "initial connection failure"
            } else {
                "latest connection failure"
            }))
        }
    })
    .await
    .unwrap_err();
    assert_eq!(started.elapsed(), Duration::from_millis(100));
    assert_eq!(attempts.get(), 2);
    assert!(error.to_string().contains("latest connection failure"));
    assert!(!error.to_string().contains("initial connection failure"));
    assert!(error.to_string().contains("after 2 attempts"));
}

/// A gRPC server on a Unix socket, as an engine in the sidecar's pod serves
/// one. It reports its health as `SERVING`.
struct UnixServer {
    /// The `:authority` of every request it has served.
    authorities: Arc<Mutex<Vec<String>>>,
    shutdown: Option<oneshot::Sender<()>>,
    task: JoinHandle<()>,
}

impl UnixServer {
    fn serve(path: &Path) -> Self {
        let incoming = UnixListenerStream::new(UnixListener::bind(path).expect("bind socket"));
        let (_, health) = tonic_health::server::health_reporter();
        let authorities = Arc::new(Mutex::new(Vec::new()));
        let seen = authorities.clone();
        let record_authority = move |request: http::Request<tonic::body::Body>| {
            let authority = request.uri().authority().map(ToString::to_string);
            seen.lock().unwrap().extend(authority);
            request
        };
        let (shutdown, shutdown_rx) = oneshot::channel();
        let task = tokio::spawn(async move {
            tonic::transport::Server::builder()
                .layer(MapRequestLayer::new(record_authority))
                .add_service(health)
                .serve_with_incoming_shutdown(incoming, async {
                    let _ = shutdown_rx.await;
                })
                .await
                .expect("serve on the Unix socket");
        });
        Self {
            authorities,
            shutdown: Some(shutdown),
            task,
        }
    }

    /// Stops serving and closes every connection, as an exiting engine does.
    /// The socket file stays behind, as it does when a process exits.
    async fn stop(mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        timeout(Duration::from_secs(5), &mut self.task)
            .await
            .expect("the server stops")
            .expect("the server task");
    }
}

async fn health(channel: Channel) -> Result<i32, String> {
    HealthClient::new(channel)
        .check(HealthCheckRequest {
            service: String::new(),
        })
        .await
        .map(|response| response.into_inner().status)
        .map_err(|status| status.to_string())
}

/// The engine creates its socket only once it has started, so the sidecar
/// keeps retrying until the socket exists, talks gRPC over every pooled
/// connection, and reconnects on the existing channel after a restart.
#[tokio::test]
async fn a_unix_socket_endpoint_waits_for_its_socket_then_serves_rpcs() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let path = dir.path().join("engine.sock");
    let endpoint = GrpcEndpoint::parse(&format!("unix://{}", path.display()), "--test-endpoint")
        .expect("valid Unix socket endpoint");
    let transport = GrpcTransportConfig {
        connections: NonZeroUsize::new(2).unwrap(),
        connect_attempt_timeout: Duration::from_millis(500),
        retry_interval: Duration::from_millis(10),
        startup_deadline: Duration::from_secs(5),
        ..GrpcTransportConfig::default()
    };
    let server_path = path.clone();
    let server = tokio::spawn(async move {
        sleep(Duration::from_millis(100)).await;
        UnixServer::serve(&server_path)
    });

    assert!(
        !path.exists(),
        "the socket must not exist before connecting"
    );
    let pool = GrpcChannelPool::connect("test", &endpoint, transport, false)
        .await
        .expect("connect once the socket exists");
    assert_eq!(pool.len(), 2);
    for _ in 0..pool.len() {
        assert_eq!(
            health(pool.next_channel())
                .await
                .expect("health over the socket"),
            ServingStatus::Serving as i32
        );
    }
    let server = server.await.expect("server");
    assert_eq!(
        *server.authorities.lock().unwrap(),
        ["localhost", "localhost"],
        "a Unix socket has no host, so requests name `localhost` as gRPC does"
    );
    server.stop().await;

    let channel = pool.next_channel();
    assert!(
        health(channel.clone()).await.is_err(),
        "an engine that has exited does not answer"
    );
    std::fs::remove_file(&path).expect("remove the stale socket");
    let server = UnixServer::serve(&path);
    timeout(Duration::from_secs(5), async {
        while health(channel.clone()).await.is_err() {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the channel reconnects to the restarted engine");
    server.stop().await;
}

/// A lazily connected channel reaches an engine on a Unix socket, once the engine serves
/// it. Tonic gives a custom connector a placeholder URI for such an endpoint, so dialing
/// it through the TCP connector would never open the socket.
#[tokio::test]
async fn a_lazy_channel_dials_a_unix_socket() {
    let dir = tempfile::tempdir().expect("temporary directory");
    let path = dir.path().join("engine.sock");
    let endpoint = GrpcEndpoint::parse(&format!("unix://{}", path.display()), "--test-endpoint")
        .expect("valid Unix socket endpoint");
    let channel = lazy_channel(&endpoint, |endpoint| {
        endpoint.connect_timeout(Duration::from_millis(500))
    })
    .expect("a lazy channel");
    assert!(
        health(channel.clone()).await.is_err(),
        "nothing serves the socket yet"
    );

    let server = UnixServer::serve(&path);
    assert_eq!(
        health(channel).await.expect("health over the socket"),
        ServingStatus::Serving as i32
    );
    assert_eq!(*server.authorities.lock().unwrap(), ["localhost"]);
    server.stop().await;
}

/// The same channel over TCP, through the connector that rejects a self-connect.
#[tokio::test]
async fn a_lazy_channel_dials_a_tcp_endpoint() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let address = listener.local_addr().expect("address");
    let (_, service) = tonic_health::server::health_reporter();
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener)),
    );
    let endpoint = GrpcEndpoint::parse(&address.to_string(), "--test-endpoint").unwrap();
    let channel = lazy_channel(&endpoint, |endpoint| endpoint).expect("a lazy channel");
    assert_eq!(
        health(channel).await.expect("health over TCP"),
        ServingStatus::Serving as i32
    );
}

#[test]
fn a_zero_duration_is_rejected() {
    GrpcTransportConfig::default().validate().unwrap();
    let zero = Duration::ZERO;
    let defaults = GrpcTransportConfig::default();
    for (field, config) in [
        (
            "retry_interval",
            GrpcTransportConfig {
                retry_interval: zero,
                ..defaults
            },
        ),
        (
            "connect_attempt_timeout",
            GrpcTransportConfig {
                connect_attempt_timeout: zero,
                ..defaults
            },
        ),
        (
            "startup_deadline",
            GrpcTransportConfig {
                startup_deadline: zero,
                ..defaults
            },
        ),
    ] {
        let error = config.validate().unwrap_err();
        assert!(error.to_string().contains(field), "{field}: {error}");
    }
}
