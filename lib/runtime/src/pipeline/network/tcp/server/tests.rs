// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::engine::AsyncEngineContextProvider;
use crate::error::{BackendError, DynamoError, ErrorType};
use crate::pipeline::Context;
use crate::pipeline::network::DEFAULT_SEND_BUFFER_COUNT;
use crate::pipeline::network::tcp::client::TcpClient;
use crate::pipeline::network::tombstones::TOMBSTONE_TTL;
use crate::tls_utils::test_certs::self_signed_pair;
use crate::utils::ip_resolver::test_support::{ProbeOutcome, StubResolver};
use std::net::IpAddr;
use tokio::io::{AsyncWriteExt, ReadHalf, WriteHalf};
use tokio::net::TcpStream;

fn lookup_from<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    move |name| {
        vars.iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.to_string())
    }
}

#[test]
fn call_home_keepalive_defaults_when_unset() {
    let ka = CallHomeKeepalive::from_lookup(|_| None).expect("enabled by default");
    assert_eq!(ka.idle, Duration::from_secs(30));
    assert_eq!(ka.interval, Duration::from_secs(10));
    assert_eq!(ka.retries, 3);
    assert_eq!(ka.user_timeout(), Duration::from_secs(60));
}

#[test]
fn call_home_keepalive_zero_idle_disables() {
    use crate::config::environment_names::tcp_response_stream as env;
    let vars = [(env::DYN_TCP_RESPONSE_STREAM_KEEPALIVE_SECS, "0")];
    assert_eq!(CallHomeKeepalive::from_lookup(lookup_from(&vars)), None);
}

#[test]
fn call_home_keepalive_parses_overrides_and_clamps_to_one() {
    use crate::config::environment_names::tcp_response_stream as env;
    let vars = [
        (env::DYN_TCP_RESPONSE_STREAM_KEEPALIVE_SECS, " 5 "),
        (env::DYN_TCP_RESPONSE_STREAM_KEEPALIVE_INTERVAL_SECS, "0"),
        (env::DYN_TCP_RESPONSE_STREAM_KEEPALIVE_RETRIES, "0"),
    ];
    let ka = CallHomeKeepalive::from_lookup(lookup_from(&vars)).unwrap();
    assert_eq!(ka.idle, Duration::from_secs(5));
    assert_eq!(ka.interval, Duration::from_secs(1));
    assert_eq!(ka.retries, 1);
    assert_eq!(ka.user_timeout(), Duration::from_secs(6));
}

#[test]
fn call_home_keepalive_invalid_values_use_defaults() {
    use crate::config::environment_names::tcp_response_stream as env;
    let vars = [
        (env::DYN_TCP_RESPONSE_STREAM_KEEPALIVE_SECS, "abc"),
        (env::DYN_TCP_RESPONSE_STREAM_KEEPALIVE_INTERVAL_SECS, "-1"),
        (env::DYN_TCP_RESPONSE_STREAM_KEEPALIVE_RETRIES, ""),
    ];
    assert_eq!(
        CallHomeKeepalive::from_lookup(lookup_from(&vars)),
        CallHomeKeepalive::from_lookup(|_| None)
    );
}

#[test]
fn call_home_keepalive_sets_user_timeout_only_for_responses() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let _client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (accepted, _) = listener.accept().unwrap();
    let ka = CallHomeKeepalive {
        idle: Duration::from_secs(7),
        interval: Duration::from_secs(2),
        retries: 4,
    };
    ka.apply(SockRef::from(&accepted)).unwrap();

    let sock = SockRef::from(&accepted);
    assert!(sock.keepalive().unwrap());
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        assert_eq!(sock.keepalive_time().unwrap(), Duration::from_secs(7));
        assert_eq!(sock.keepalive_interval().unwrap(), Duration::from_secs(2));
        assert_eq!(sock.keepalive_retries().unwrap(), 4);
    }
    #[cfg(target_os = "linux")]
    assert_eq!(sock.tcp_user_timeout().unwrap(), None);

    let response_timeout = ka.response_user_timeout(SockRef::from(&accepted));
    #[cfg(target_os = "linux")]
    {
        response_timeout.unwrap().apply().unwrap();
        assert_eq!(
            sock.tcp_user_timeout().unwrap(),
            Some(Duration::from_secs(15))
        );
    }
    #[cfg(not(target_os = "linux"))]
    assert!(response_timeout.is_none());
}

/// Connected loopback pair whose accepted (frontend) side has keepalive,
/// plus the response-only user timeout when `response` is set.
fn keepalive_pair(
    ka: CallHomeKeepalive,
    response: bool,
) -> (std::net::TcpStream, std::net::TcpStream) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let peer = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (frontend, _) = listener.accept().unwrap();
    ka.apply(SockRef::from(&frontend)).unwrap();
    if response && let Some(timeout) = ka.response_user_timeout(SockRef::from(&frontend)) {
        timeout.apply().unwrap();
    }
    (frontend, peer)
}

const SHORT_KEEPALIVE: CallHomeKeepalive = CallHomeKeepalive {
    idle: Duration::from_secs(1),
    interval: Duration::from_secs(1),
    retries: 1,
};

/// A live worker that sends nothing for longer than the whole keepalive
/// budget (for example a long non-streaming generation) must keep its stream.
#[test]
fn call_home_keepalive_keeps_silent_live_peer() {
    use std::io::{Read, Write};
    let (mut frontend, mut peer) = keepalive_pair(SHORT_KEEPALIVE, true);
    std::thread::sleep(SHORT_KEEPALIVE.user_timeout() * 2);

    assert!(SockRef::from(&frontend).take_error().unwrap().is_none());
    peer.write_all(b"final-frame").unwrap();
    frontend
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut buf = [0u8; 11];
    frontend.read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"final-frame");
}

/// The frontend only writes small control frames (`Stop`/`Kill`) on a
/// response stream. A live worker that never reads them must keep its
/// stream: its kernel acknowledges the bytes into the receive buffer, so no
/// data stays unacknowledged and `TCP_USER_TIMEOUT` never starts. (A peer
/// whose receive window stays at zero can be aborted by `TCP_USER_TIMEOUT`
/// on newer kernels; control frames are far too small to fill the window.)
#[test]
fn call_home_keepalive_keeps_peer_not_reading_control_frames() {
    use std::io::{Read, Write};
    let (mut frontend, mut peer) = keepalive_pair(SHORT_KEEPALIVE, true);
    for _ in 0..4 {
        frontend.write_all(br#"{"kill":null}"#).unwrap();
    }
    std::thread::sleep(SHORT_KEEPALIVE.user_timeout() * 2);
    assert!(SockRef::from(&frontend).take_error().unwrap().is_none());

    peer.write_all(b"final-frame").unwrap();
    frontend
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut buf = [0u8; 11];
    frontend.read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"final-frame");
    peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut control = [0u8; 4 * 13];
    peer.read_exact(&mut control).unwrap();
}

/// A request stream carries bulk input that a busy worker can stop reading,
/// which holds the receive window at zero. Keepalive must not close it;
/// `TCP_USER_TIMEOUT` would on Linux 6.14 and later.
#[test]
fn call_home_keepalive_keeps_request_stream_with_full_window() {
    use std::io::{ErrorKind, Read, Write};
    let (mut frontend, mut peer) = keepalive_pair(SHORT_KEEPALIVE, false);
    frontend.set_nonblocking(true).unwrap();
    let chunk = [0u8; 64 * 1024];
    let mut sent = 0usize;
    loop {
        match frontend.write(&chunk) {
            Ok(n) => sent += n,
            Err(e) if e.kind() == ErrorKind::WouldBlock => break,
            Err(e) => panic!("write failed: {e}"),
        }
    }
    std::thread::sleep(SHORT_KEEPALIVE.user_timeout() * 2);
    assert!(SockRef::from(&frontend).take_error().unwrap().is_none());

    peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut received = vec![0u8; sent];
    peer.read_exact(&mut received).unwrap();
}

#[test]
fn build_tls_acceptor_no_env_vars_is_plaintext() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::build_tls_acceptor_no_env_vars_is_plaintext"
        ),
        &[],
    ) {
        return;
    }

    // Also clear the client-CA var: ambient it would turn this into an error
    // (client CA without a server cert/key) instead of plaintext.
    temp_env::with_vars_unset(
        [
            "DYN_TCP_TLS_CERT_PATH",
            "DYN_TCP_TLS_KEY_PATH",
            "DYN_TCP_TLS_CLIENT_CA_CERT_PATH",
        ],
        || {
            assert!(TcpStreamServer::build_tls_acceptor().unwrap().is_none());
        },
    );
}

#[test]
fn build_tls_acceptor_partial_config_errors() {
    if crate::test_utils::run_isolated(
        concat!(module_path!(), "::build_tls_acceptor_partial_config_errors"),
        &[],
    ) {
        return;
    }

    let (cert, key) = self_signed_pair();
    let cert_str = cert.path().to_str().unwrap();
    let key_str = key.path().to_str().unwrap();
    // only cert
    temp_env::with_vars(
        [
            ("DYN_TCP_TLS_CERT_PATH", Some(cert_str)),
            ("DYN_TCP_TLS_KEY_PATH", None),
        ],
        || assert!(TcpStreamServer::build_tls_acceptor().is_err()),
    );
    // only key
    temp_env::with_vars(
        [
            ("DYN_TCP_TLS_CERT_PATH", None),
            ("DYN_TCP_TLS_KEY_PATH", Some(key_str)),
        ],
        || assert!(TcpStreamServer::build_tls_acceptor().is_err()),
    );
}

#[test]
fn build_tls_acceptor_both_paths_is_tls() {
    if crate::test_utils::run_isolated(
        concat!(module_path!(), "::build_tls_acceptor_both_paths_is_tls"),
        &[],
    ) {
        return;
    }

    let (cert, key) = self_signed_pair();
    temp_env::with_vars(
        [
            ("DYN_TCP_TLS_CERT_PATH", Some(cert.path().to_str().unwrap())),
            ("DYN_TCP_TLS_KEY_PATH", Some(key.path().to_str().unwrap())),
        ],
        || assert!(TcpStreamServer::build_tls_acceptor().unwrap().is_some()),
    );
}

#[test]
fn build_tls_acceptor_with_client_ca_is_mtls() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::build_tls_acceptor_with_client_ca_is_mtls"
        ),
        &[],
    ) {
        return;
    }

    // A client CA turns the response-stream server into an mTLS acceptor.
    let (cert, key) = self_signed_pair();
    temp_env::with_vars(
        [
            ("DYN_TCP_TLS_CERT_PATH", Some(cert.path().to_str().unwrap())),
            ("DYN_TCP_TLS_KEY_PATH", Some(key.path().to_str().unwrap())),
            (
                "DYN_TCP_TLS_CLIENT_CA_CERT_PATH",
                Some(cert.path().to_str().unwrap()),
            ),
        ],
        || assert!(TcpStreamServer::build_tls_acceptor().unwrap().is_some()),
    );
}

#[test]
fn build_tls_acceptor_client_ca_without_server_identity_errors() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::build_tls_acceptor_client_ca_without_server_identity_errors"
        ),
        &[],
    ) {
        return;
    }

    let (cert, _key) = self_signed_pair();
    temp_env::with_vars(
        [
            ("DYN_TCP_TLS_CERT_PATH", None),
            ("DYN_TCP_TLS_KEY_PATH", None),
            (
                "DYN_TCP_TLS_CLIENT_CA_CERT_PATH",
                Some(cert.path().to_str().unwrap()),
            ),
        ],
        || assert!(TcpStreamServer::build_tls_acceptor().is_err()),
    );
}

async fn registered_tcp_info(server: &TcpStreamServer) -> TcpStreamConnectionInfo {
    let context = Context::new(());
    let stream_options = StreamOptions::builder()
        .context(context.context())
        .enable_request_stream(false)
        .enable_response_stream(true)
        .build()
        .unwrap();

    let pending_connection = server.register(stream_options).await;
    let connection_info = pending_connection
        .recv_stream
        .as_ref()
        .unwrap()
        .connection_info
        .clone();
    connection_info.try_into().unwrap()
}

#[tokio::test]
async fn wildcard_bind_advertises_concrete_ipv4_with_bound_port() {
    for host in ["0.0.0.0", "::ffff:0.0.0.0", " [::ffff:0.0.0.0] "] {
        let mut resolver = StubResolver::not_found();
        resolver
            .interfaces
            .push(("eth0", "192.0.2.20".parse().unwrap()));
        let options = ServerOptions::builder()
            .port(0)
            .interface(Some(host.to_string()))
            .build()
            .unwrap();
        let server = TcpStreamServer::new_with_resolver(options, resolver)
            .await
            .unwrap();

        let tcp_info = registered_tcp_info(&server).await;
        let socket_addr: SocketAddr = tcp_info.address.parse().unwrap();
        assert_eq!(socket_addr.ip(), "192.0.2.20".parse::<IpAddr>().unwrap());
        assert_ne!(socket_addr.port(), 0);
        assert!(!socket_addr.ip().is_unspecified());
        // The advertised port must belong to the real wildcard listener.
        let _connection = tokio::net::TcpStream::connect(SocketAddr::new(
            std::net::Ipv4Addr::LOCALHOST.into(),
            socket_addr.port(),
        ))
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn tcp_server_preserves_interface_enumeration_error() {
    let mut resolver = StubResolver::not_found();
    resolver.interface_error = Some(ProbeOutcome::Platform("test-platform"));
    let options = ServerOptions::builder().port(0).build().unwrap();
    let error = TcpStreamServer::new_with_resolver(options, resolver)
        .await
        .err()
        .expect("an interface enumeration failure must be returned");

    let error = error.to_string();
    assert!(
        error.contains("failed to enumerate network interfaces"),
        "{error}"
    );
    assert!(error.contains("test-platform"), "{error}");
}

#[tokio::test]
async fn test_tcp_stream_server_default_behavior() {
    // Test that TcpStreamServer::new works with default options
    // This verifies normal operation when IP detection succeeds
    let options = ServerOptions::default();
    let result = TcpStreamServer::new(options).await;

    assert!(
        result.is_ok(),
        "TcpStreamServer::new should succeed with default options"
    );

    let server = result.unwrap();

    let tcp_info = registered_tcp_info(&server).await;
    let socket_addr = tcp_info.address.parse::<std::net::SocketAddr>().unwrap();

    // Should have a valid port assigned
    assert!(
        socket_addr.port() > 0,
        "Server should be assigned a valid port number"
    );

    println!(
        "Server created successfully with address: {}",
        tcp_info.address
    );
}

/// The data-plane channel helper sizes the mpsc buffer from
/// `send_buffer_count` — this is the value `process_request_stream` /
/// `process_response_stream` feed it. `max_capacity()` reflects the
/// channel's configured buffer, so a custom value and the default both
/// reach the channel. Guards against regressing back to a hard-coded 64.
#[test]
fn data_plane_channel_capacity_matches_send_buffer_count() {
    let (tx, _rx) = data_plane_channel::<()>(7);
    assert_eq!(tx.max_capacity(), 7);

    let (tx, _rx) = data_plane_channel::<()>(DEFAULT_SEND_BUFFER_COUNT);
    assert_eq!(tx.max_capacity(), 64);

    // A misconfigured 0 must clamp to 1, not panic (mpsc::channel(0) panics).
    let (tx, _rx) = data_plane_channel::<()>(0);
    assert_eq!(tx.max_capacity(), 1);
}

/// `register` must thread `StreamOptions::send_buffer_count` through to the
/// stored `RequestedSendConnection` / `RequestedRecvConnection` (the
/// registration structs `process_*_stream` later destructure to size the
/// channel). Verified here against the real registration path.
#[tokio::test]
async fn register_threads_send_buffer_count_into_connection_structs() {
    let server = TcpStreamServer::new(ServerOptions::default())
        .await
        .expect("server");
    let context = Context::new(());
    let options = StreamOptions::builder()
        .context(context.context())
        .enable_request_stream(true)
        .enable_response_stream(true)
        .send_buffer_count(7)
        .build()
        .unwrap();

    let _pending = server.register(options).await;

    let state = server.state.lock();
    assert_eq!(state.tx_subjects.len(), 1, "one request stream registered");
    assert_eq!(state.rx_subjects.len(), 1, "one response stream registered");
    assert!(
        state.tx_subjects.values().all(|c| c.send_buffer_count == 7),
        "send_buffer_count must reach RequestedSendConnection"
    );
    assert!(
        state.rx_subjects.values().all(|c| c.send_buffer_count == 7),
        "send_buffer_count must reach RequestedRecvConnection"
    );
}

#[tokio::test]
async fn test_tcp_stream_server_fallback_to_loopback() {
    // Test fallback behavior using a mock resolver that always fails
    // This guarantees the fallback logic is triggered

    let options = ServerOptions::builder().port(0).build().unwrap();

    // Use the failing resolver to force the fallback
    let result = TcpStreamServer::new_with_resolver(options, StubResolver::not_found()).await;
    assert!(
        result.is_ok(),
        "Server creation should succeed with fallback even when IP detection fails"
    );

    let server = result.unwrap();

    let tcp_info = registered_tcp_info(&server).await;
    let socket_addr = tcp_info.address.parse::<std::net::SocketAddr>().unwrap();

    // With the failing resolver, fallback should ALWAYS be used
    let ip = socket_addr.ip();
    assert!(
        ip.is_loopback(),
        "Should use loopback when IP detection fails"
    );

    // Verify it's specifically 127.0.0.1 (the fallback value from the patch)
    assert_eq!(
        ip,
        std::net::IpAddr::V4(std::net::Ipv4Addr::new(127, 0, 0, 1)),
        "Fallback should use exactly 127.0.0.1, got: {}",
        ip
    );

    println!("SUCCESS: Fallback to 127.0.0.1 was confirmed: {}", ip);

    // The server should work with the fallback IP
    assert!(socket_addr.port() > 0, "Server should have a valid port");
}

#[tokio::test]
async fn configured_ip_literals_bind_and_format_addresses() {
    let ipv6_available = std::net::TcpListener::bind("[::1]:0").is_ok();

    for (host, expected_ip) in [
        ("127.0.0.1", "127.0.0.1".parse::<IpAddr>().unwrap()),
        ("::1", "::1".parse::<IpAddr>().unwrap()),
        (" 127.0.0.1 ", "127.0.0.1".parse::<IpAddr>().unwrap()),
        (" [::1]\t", "::1".parse::<IpAddr>().unwrap()),
        ("::ffff:127.0.0.1", "127.0.0.1".parse::<IpAddr>().unwrap()),
        (" lo ", "127.0.0.1".parse::<IpAddr>().unwrap()),
        (" lo:1 ", "127.0.0.1".parse::<IpAddr>().unwrap()),
    ] {
        if expected_ip.is_ipv6() && !ipv6_available {
            eprintln!("skipping IPv6 bind because this host does not support IPv6 loopback");
            continue;
        }

        let mut resolver = StubResolver::not_found();
        resolver
            .interfaces
            .push(("lo:1", "127.0.0.1".parse().unwrap()));
        let server = TcpStreamServer::new_with_resolver(
            ServerOptions {
                port: 0,
                interface: Some(host.to_string()),
            },
            resolver,
        )
        .await
        .unwrap();
        let context = Context::new(());
        let pending = server
            .register(
                StreamOptions::builder()
                    .context(context.context())
                    .enable_request_stream(false)
                    .enable_response_stream(true)
                    .build()
                    .unwrap(),
            )
            .await;
        let connection_info = pending.recv_stream.unwrap().connection_info;
        let tcp_info: TcpStreamConnectionInfo = connection_info.try_into().unwrap();
        let address = tcp_info.address.parse::<SocketAddr>().unwrap();

        assert_eq!(address, server.local_address().unwrap());
        assert_eq!(address.ip(), expected_ip);
        assert_ne!(address.port(), 0);
        if expected_ip.is_ipv6() {
            assert!(tcp_info.address.starts_with('['));
        }
    }
}

/// Create a test server using the failing IP resolver (falls back to loopback).
async fn test_server() -> Arc<TcpStreamServer> {
    TcpStreamServer::new_with_resolver(
        ServerOptions::builder().port(0).build().unwrap(),
        StubResolver::not_found(),
    )
    .await
    .unwrap()
}

/// Helper: register a response stream and extract its subject string.
async fn register_and_get_subject(
    server: &TcpStreamServer,
) -> (
    String,
    tokio::sync::oneshot::Receiver<Result<super::StreamReceiver, StreamPrologueError>>,
) {
    let context = Context::new(());
    let options = StreamOptions::builder()
        .context(context.context())
        .enable_request_stream(false)
        .enable_response_stream(true)
        .build()
        .unwrap();

    let pending = server.register(options).await;
    let recv_stream = pending.recv_stream.unwrap();
    let (conn_info, provider) = recv_stream.into_parts();
    let tcp_info: TcpStreamConnectionInfo = conn_info.try_into().unwrap();
    (tcp_info.subject, provider)
}

/// Convenience constructor so tests don't repeat the struct literal.
fn make_eid(
    namespace: &str,
    component: &str,
    endpoint: &str,
    instance_id: u64,
) -> EndpointInstanceId {
    EndpointInstanceId {
        namespace: namespace.to_string(),
        component: component.to_string(),
        endpoint: endpoint.to_string(),
        instance_id,
    }
}

/// Helper: register a bidirectional pair (both request + response halves)
/// and return both subjects + their providers.
async fn register_and_get_bidi_subjects(
    server: &TcpStreamServer,
) -> (
    String,
    tokio::sync::oneshot::Receiver<Result<super::StreamSender, StreamPrologueError>>,
    String,
    tokio::sync::oneshot::Receiver<Result<super::StreamReceiver, StreamPrologueError>>,
) {
    let context = Context::new(());
    let options = StreamOptions::builder()
        .context(context.context())
        .enable_request_stream(true)
        .enable_response_stream(true)
        .build()
        .unwrap();

    let pending = server.register(options).await;
    let send_stream = pending.send_stream.unwrap();
    let recv_stream = pending.recv_stream.unwrap();
    let (send_info, send_provider) = send_stream.into_parts();
    let (recv_info, recv_provider) = recv_stream.into_parts();
    let send_tcp_info: TcpStreamConnectionInfo = send_info.try_into().unwrap();
    let recv_tcp_info: TcpStreamConnectionInfo = recv_info.try_into().unwrap();
    (
        send_tcp_info.subject,
        send_provider,
        recv_tcp_info.subject,
        recv_provider,
    )
}

/// `cancel_instance_streams` must drop the request-stream oneshot too,
/// not just the response-stream one. Without the tagged tracker this test
/// would hang on `send_provider.await` because the tx_subjects entry
/// would leak past instance removal.
#[tokio::test]
async fn test_cancel_instance_streams_drops_both_bidi_halves() {
    let server = test_server().await;
    let (send_subj, send_provider, recv_subj, recv_provider) =
        register_and_get_bidi_subjects(&server).await;

    let id = make_eid("ns", "comp", "generate", 7);
    assert!(
        server
            .associate_instance(&recv_subj, Some(&send_subj), &id)
            .await,
        "fresh instance must not be tombstoned"
    );

    let cancelled = server.cancel_instance_streams(&id).await;
    assert_eq!(cancelled, 2, "both request + response halves must count");

    assert!(
        recv_provider.await.is_err(),
        "recv provider should resolve with RecvError"
    );
    assert!(
        send_provider.await.is_err(),
        "send provider should resolve with RecvError after instance cancellation"
    );
}

/// Pre-tombstoning an instance must drop both halves of a later
/// `associate_instance(recv, Some(send), id)` call, not just the recv.
#[tokio::test]
async fn test_associate_instance_tombstone_cancels_both_bidi_halves() {
    let server = test_server().await;
    let id = make_eid("ns", "comp", "generate", 8);
    // Pre-tombstone the instance.
    server.cancel_instance_streams(&id).await;

    let (send_subj, send_provider, recv_subj, recv_provider) =
        register_and_get_bidi_subjects(&server).await;

    assert!(
        !server
            .associate_instance(&recv_subj, Some(&send_subj), &id)
            .await,
        "tombstoned instance must reject association"
    );

    assert!(recv_provider.await.is_err());
    assert!(send_provider.await.is_err());
}

#[tokio::test]
async fn test_cancel_instance_streams_multiple_subjects() {
    let server = test_server().await;

    let (subj1, prov1) = register_and_get_subject(&server).await;
    let (subj2, prov2) = register_and_get_subject(&server).await;
    let (subj3, prov3) = register_and_get_subject(&server).await;

    let id10 = make_eid("ns", "comp", "generate", 10);
    let id20 = make_eid("ns", "comp", "generate", 20);

    // Associate first two with instance 10, third with instance 20
    assert!(server.associate_instance(&subj1, None, &id10).await);
    assert!(server.associate_instance(&subj2, None, &id10).await);
    assert!(server.associate_instance(&subj3, None, &id20).await);

    // Cancel instance 10 -- should cancel 2 subjects
    let cancelled = server.cancel_instance_streams(&id10).await;
    assert_eq!(cancelled, 2);

    assert!(prov1.await.is_err());
    assert!(prov2.await.is_err());

    // Instance 20 should be unaffected -- cancel it separately
    let cancelled = server.cancel_instance_streams(&id20).await;
    assert_eq!(cancelled, 1);
    assert!(prov3.await.is_err());
}

#[tokio::test]
async fn test_cancel_recv_stream_cleans_up_instance_tracking() {
    let server = test_server().await;

    let (subject, _provider) = register_and_get_subject(&server).await;
    let id = make_eid("ns", "comp", "generate", 42);
    assert!(server.associate_instance(&subject, None, &id).await);

    // Cancel the individual subject
    server.cancel_recv_stream(&subject).await;

    // Instance should have no remaining subjects
    let cancelled = server.cancel_instance_streams(&id).await;
    assert_eq!(
        cancelled, 0,
        "Instance tracking should have been cleaned up"
    );
}

#[tokio::test]
async fn test_registered_stream_drop_runs_cleanup() {
    let server = test_server().await;

    // Register a response stream but DON'T call into_parts -- just drop it
    let context = Context::new(());
    let options = StreamOptions::builder()
        .context(context.context())
        .enable_request_stream(false)
        .enable_response_stream(true)
        .build()
        .unwrap();

    let pending = server.register(options).await;
    let recv_stream = pending.recv_stream.unwrap();

    // Get the subject before dropping
    let tcp_info: TcpStreamConnectionInfo = recv_stream.connection_info.clone().try_into().unwrap();
    let subject = tcp_info.subject.clone();

    // Verify it's in rx_subjects
    {
        let state = server.state.lock();
        assert!(state.rx_subjects.contains_key(&subject));
    }

    // Drop the RegisteredStream -- RAII cleanup should fire
    drop(recv_stream);

    // Give the spawned cleanup task a moment to run
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    // Verify it's been removed from rx_subjects
    {
        let state = server.state.lock();
        assert!(
            !state.rx_subjects.contains_key(&subject),
            "RAII cleanup should have removed the rx_subjects entry"
        );
    }
}

#[tokio::test]
async fn test_registered_stream_into_parts_disarms_cleanup() {
    let server = test_server().await;

    let context = Context::new(());
    let options = StreamOptions::builder()
        .context(context.context())
        .enable_request_stream(false)
        .enable_response_stream(true)
        .build()
        .unwrap();

    let pending = server.register(options).await;
    let recv_stream = pending.recv_stream.unwrap();

    let tcp_info: TcpStreamConnectionInfo = recv_stream.connection_info.clone().try_into().unwrap();
    let subject = tcp_info.subject.clone();

    // Call into_parts to disarm the cleanup
    let (_conn_info, _provider) = recv_stream.into_parts();

    // Give any potential cleanup a moment to run
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    // The entry should still be in rx_subjects (cleanup was disarmed)
    {
        let state = server.state.lock();
        assert!(
            state.rx_subjects.contains_key(&subject),
            "into_parts() should disarm the RAII cleanup"
        );
    }
}

#[tokio::test]
async fn test_dropped_registered_stream_wait_cleans_instance_indexes() {
    let server = test_server().await;
    let context = Context::new(());
    let options = StreamOptions::builder()
        .context(context.context())
        .enable_request_stream(false)
        .enable_response_stream(true)
        .build()
        .unwrap();

    let pending = server.register(options).await;
    let recv_stream = pending.recv_stream.unwrap();
    let tcp_info: TcpStreamConnectionInfo = recv_stream.connection_info.clone().try_into().unwrap();
    let subject = tcp_info.subject;
    let instance = make_eid("ns", "comp", "generate", 42);
    assert!(server.associate_instance(&subject, None, &instance).await);

    let mut wait = Box::pin(recv_stream.wait());
    assert!(futures::poll!(wait.as_mut()).is_pending());
    drop(wait);

    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        loop {
            let cleaned = {
                let state = server.state.lock();
                !state.rx_subjects.contains_key(&subject)
                    && !state.rx_cancellations.contains_key(&subject)
                    && !state.subject_instance.contains_key(&subject)
                    && !state.instance_subjects.contains_key(&instance)
            };
            if cleaned {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("cancelled wait did not clean response registration indexes");
}

#[tokio::test]
async fn test_clear_tombstone_allows_new_associations() {
    let server = test_server().await;

    let id = make_eid("ns", "comp", "generate", 42);

    server.cancel_instance_streams(&id).await;
    server.clear_instance_tombstone(&id).await;

    // Now associate should work normally (subject NOT cancelled).
    let (subject, _provider) = register_and_get_subject(&server).await;
    assert!(server.associate_instance(&subject, None, &id).await);

    // Subject should be tracked, not cancelled.
    let cancelled = server.cancel_instance_streams(&id).await;
    assert_eq!(
        cancelled, 1,
        "After clearing tombstone, subjects should be tracked normally"
    );
}

#[tokio::test]
async fn test_cancel_does_not_affect_sibling_endpoint() {
    // Regression: cancelling "generate" must not cancel "prefill" subjects
    // that share the same instance_id (same backend runtime).
    let server = test_server().await;

    let (gen_subj, gen_prov) = register_and_get_subject(&server).await;
    let (pre_subj, pre_prov) = register_and_get_subject(&server).await;

    let gen_id = make_eid("ns", "comp", "generate", 42);
    let pre_id = make_eid("ns", "comp", "prefill", 42);

    assert!(server.associate_instance(&gen_subj, None, &gen_id).await);
    assert!(server.associate_instance(&pre_subj, None, &pre_id).await);

    // Cancel only the "generate" endpoint's subjects.
    let cancelled = server.cancel_instance_streams(&gen_id).await;
    assert_eq!(
        cancelled, 1,
        "Only the generate subject should be cancelled"
    );
    assert!(gen_prov.await.is_err());

    // prefill must still be tracked.
    let still_pending = server.cancel_instance_streams(&pre_id).await;
    assert_eq!(still_pending, 1, "prefill subject should still be tracked");
    assert!(pre_prov.await.is_err());
}

#[tokio::test]
async fn test_tombstone_is_endpoint_scoped() {
    // Tombstoning "generate" must not prevent new associations on "prefill"
    // for the same instance_id.
    let server = test_server().await;

    let gen_id = make_eid("ns", "comp", "generate", 42);
    let pre_id = make_eid("ns", "comp", "prefill", 42);

    server.cancel_instance_streams(&gen_id).await;

    // A new subject for "generate" should be rejected.
    let (gen_subj, gen_prov) = register_and_get_subject(&server).await;
    assert!(
        !server.associate_instance(&gen_subj, None, &gen_id).await,
        "generate should be tombstoned"
    );
    assert!(gen_prov.await.is_err());

    // A new subject for "prefill" with the same instance_id should be accepted.
    let (pre_subj, _pre_prov) = register_and_get_subject(&server).await;
    assert!(
        server.associate_instance(&pre_subj, None, &pre_id).await,
        "prefill tombstone is independent; subject should be tracked"
    );
    let count = server.cancel_instance_streams(&pre_id).await;
    assert_eq!(count, 1, "prefill subject should be tracked normally");
}

#[tokio::test]
async fn test_cancel_does_not_affect_different_component() {
    // Regression: two services with different (namespace, component) but the
    // same endpoint name and the same pod-backed instance_id must not interfere,
    // even though they share a single TcpStreamServer runtime.
    let server = test_server().await;

    let (subj_a, prov_a) = register_and_get_subject(&server).await;
    let (subj_b, prov_b) = register_and_get_subject(&server).await;

    // Same endpoint name + instance_id, different namespace/component.
    let id_a = make_eid("ns-a", "comp-a", "generate", 42);
    let id_b = make_eid("ns-b", "comp-b", "generate", 42);

    assert!(server.associate_instance(&subj_a, None, &id_a).await);
    assert!(server.associate_instance(&subj_b, None, &id_b).await);

    // Cancel service A -- only subj_a should be affected.
    let cancelled = server.cancel_instance_streams(&id_a).await;
    assert_eq!(cancelled, 1, "Only service-A subject should be cancelled");
    assert!(prov_a.await.is_err());

    // Service B subject must still be pending.
    let still_tracked = server.cancel_instance_streams(&id_b).await;
    assert_eq!(still_tracked, 1, "Service-B subject should be unaffected");
    assert!(prov_b.await.is_err());
}

#[tokio::test(start_paused = true)]
async fn test_tombstone_expires_after_ttl() {
    // After TOMBSTONE_TTL elapses, a previously-tombstoned identity must
    // accept new associations again. Pruning itself is covered by the
    // shared `tombstones` tests.
    let server = test_server().await;

    let id = make_eid("ns", "comp", "generate", 42);

    // Tombstone the identity.
    server.cancel_instance_streams(&id).await;
    assert!(server.state.lock().removed_instances.contains(&id));

    // Advance past the TTL.
    tokio::time::advance(TOMBSTONE_TTL + Duration::from_secs(1)).await;

    // associate_instance for the same identity should now succeed (no
    // longer tombstoned). Any new subject must be tracked normally.
    let (subject, _provider) = register_and_get_subject(&server).await;
    assert!(
        server.associate_instance(&subject, None, &id).await,
        "tombstone older than TTL should not block association"
    );
}

#[tokio::test(start_paused = true)]
async fn test_tombstone_within_ttl_blocks_associate() {
    // Regression net for the original tombstone fix: a tombstone younger
    // than TTL must still cancel late-arriving associate_instance() calls.
    let server = test_server().await;

    let id = make_eid("ns", "comp", "generate", 42);
    server.cancel_instance_streams(&id).await;

    // Advance only a small fraction of the TTL.
    tokio::time::advance(Duration::from_secs(1)).await;

    let (subject, provider) = register_and_get_subject(&server).await;
    assert!(
        !server.associate_instance(&subject, None, &id).await,
        "tombstone within TTL must still block association"
    );
    assert!(provider.await.is_err());
}

#[tokio::test]
async fn test_clear_tombstone_only_affects_named_identity() {
    // Documents the monotonic-lease invariant: `clear_instance_tombstone`
    // for one EndpointInstanceId must not touch a sibling entry. With etcd
    // lease IDs this defensive code rarely fires (new lease = new
    // EndpointInstanceId), but the per-key scope must hold.
    let server = test_server().await;

    let id_a = make_eid("ns", "comp", "generate", 1);
    let id_b = make_eid("ns", "comp", "generate", 2);

    server.cancel_instance_streams(&id_a).await;
    server.clear_instance_tombstone(&id_b).await;

    assert!(
        server.state.lock().removed_instances.contains(&id_a),
        "clearing a different identity must not remove id_a's tombstone"
    );
}

#[tokio::test]
async fn test_tombstone_scoped_to_full_identity() {
    // A tombstone on (ns-a, comp-a, generate, 42) must not block
    // associations on (ns-b, comp-b, generate, 42).
    let server = test_server().await;

    let id_a = make_eid("ns-a", "comp-a", "generate", 42);
    let id_b = make_eid("ns-b", "comp-b", "generate", 42);

    // Tombstone only service A.
    server.cancel_instance_streams(&id_a).await;

    // Service A is tombstoned — new association is rejected.
    let (subj_a, prov_a) = register_and_get_subject(&server).await;
    assert!(!server.associate_instance(&subj_a, None, &id_a).await);
    assert!(prov_a.await.is_err());

    // Service B with same endpoint name + instance_id must be accepted.
    let (subj_b, _prov_b) = register_and_get_subject(&server).await;
    assert!(
        server.associate_instance(&subj_b, None, &id_b).await,
        "Different namespace/component must not be tombstoned"
    );
    assert_eq!(server.cancel_instance_streams(&id_b).await, 1);
}

type TestFramedRead = FramedRead<ReadHalf<TcpStream>, TwoPartCodec>;
type TestFramedWrite = FramedWrite<WriteHalf<TcpStream>, TwoPartCodec>;
type TestResponseStream = (TestFramedRead, TestFramedWrite, StreamReceiver);

/// Stand up a TcpStreamServer, register a response stream, connect a
/// client, drive the handshake + prologue, and return the client-side
/// framed reader/writer along with the receiver.
async fn open_registered_response_stream() -> TestResponseStream {
    let options = ServerOptions::builder().port(0).build().unwrap();
    let server = TcpStreamServer::new_with_resolver(options, StubResolver::not_found())
        .await
        .unwrap();
    let context = Context::new(());
    let stream_options = StreamOptions::builder()
        .context(context.context())
        .enable_request_stream(false)
        .enable_response_stream(true)
        .build()
        .unwrap();
    let pending_connection = server.register(stream_options).await;
    let registered_stream = pending_connection.recv_stream.unwrap();
    let (connection_info, stream_provider) = registered_stream.into_parts();
    let tcp_info: TcpStreamConnectionInfo = connection_info.try_into().unwrap();

    let stream = TcpStream::connect(&tcp_info.address).await.unwrap();
    let (read_half, write_half) = tokio::io::split(stream);
    let framed_reader = FramedRead::new(read_half, TwoPartCodec::default());
    let mut framed_writer = FramedWrite::new(write_half, TwoPartCodec::default());

    let handshake = CallHomeHandshake {
        subject: tcp_info.subject,
        stream_type: StreamType::Response,
    };
    framed_writer
        .send(TwoPartMessage::from_header(
            serde_json::to_vec(&handshake).unwrap().into(),
        ))
        .await
        .unwrap();
    framed_writer
        .send(TwoPartMessage::from_header(
            serde_json::to_vec(&ResponseStreamPrologue {
                error: None,
                typed_error: None,
            })
            .unwrap()
            .into(),
        ))
        .await
        .unwrap();

    // SAFETY (test-only): healthy localhost handshake always resolves all
    // three layers; a panic here means the harness is broken.
    let receiver = tokio::time::timeout(std::time::Duration::from_secs(1), stream_provider)
        .await
        .expect("server should establish response stream within timeout")
        .expect("stream provider should not be dropped")
        .expect("response stream should be accepted");

    (framed_reader, framed_writer, receiver)
}

async fn recv_control_message(framed_reader: &mut TestFramedRead) -> ControlMessage {
    // SAFETY (test-only): a misbehaving server in any of these layers is
    // exactly the harness failure we want surfaced as a test panic.
    let message = tokio::time::timeout(std::time::Duration::from_secs(1), framed_reader.next())
        .await
        .expect("server should send a control message within timeout")
        .expect("server should not close before sending control")
        .expect("control message should decode");
    let (header, data) = message.optional_parts();
    assert!(data.is_none(), "control message should not contain data");
    serde_json::from_slice(header.expect("control header missing").as_ref()).unwrap()
}

/// Sending an unexpected control message (Stop or Kill from the data
/// direction) is a protocol violation. The server's
/// network_receive_handler must reply with ControlMessage::Kill on
/// that stream alone, not panic.
#[tokio::test]
async fn test_tcp_stream_server_sends_kill_on_unexpected_control_message() {
    let (mut framed_reader, mut framed_writer, _receiver) = open_registered_response_stream().await;

    framed_writer
        .send(TwoPartMessage::from_header(
            serde_json::to_vec(&ControlMessage::Stop).unwrap().into(),
        ))
        .await
        .unwrap();

    assert_eq!(
        recv_control_message(&mut framed_reader).await,
        ControlMessage::Kill,
        "unexpected control message should kill only this stream"
    );
}

#[tokio::test]
async fn test_tcp_stream_server_sends_kill_when_prologue_wait_is_cancelled() {
    let server = test_server().await;
    let context = Context::new(());
    let options = StreamOptions::builder()
        .context(context.context())
        .enable_request_stream(false)
        .enable_response_stream(true)
        .build()
        .unwrap();
    let pending = server.register(options).await;
    let registered_stream = pending.recv_stream.unwrap();
    let (connection_info, stream_provider) = registered_stream.into_parts();
    let tcp_info: TcpStreamConnectionInfo = connection_info.try_into().unwrap();
    let subject = tcp_info.subject.clone();
    let instance = make_eid("ns", "comp", "generate", 42);
    assert!(server.associate_instance(&subject, None, &instance).await);

    let stream = TcpStream::connect(&tcp_info.address).await.unwrap();
    let (read_half, write_half) = tokio::io::split(stream);
    let mut framed_reader = FramedRead::new(read_half, TwoPartCodec::default());
    let mut framed_writer = FramedWrite::new(write_half, TwoPartCodec::default());
    let handshake = CallHomeHandshake {
        subject: subject.clone(),
        stream_type: StreamType::Response,
    };
    framed_writer
        .send(TwoPartMessage::from_header(
            serde_json::to_vec(&handshake).unwrap().into(),
        ))
        .await
        .unwrap();

    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        while server.state.lock().rx_subjects.contains_key(&subject) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("server did not accept response call-home");

    assert_eq!(server.cancel_instance_streams(&instance).await, 1);
    assert!(
        time::timeout(Duration::from_secs(1), stream_provider)
            .await
            .expect("worker removal must unblock the response handshake")
            .is_err()
    );
    assert_eq!(
        recv_control_message(&mut framed_reader).await,
        ControlMessage::Kill,
        "cancelling the prologue wait should stop worker generation"
    );
    let state = server.state.lock();
    assert!(!state.rx_subjects.contains_key(&subject));
    assert!(!state.rx_cancellations.contains_key(&subject));
    assert!(!state.subject_instance.contains_key(&subject));
    assert!(!state.instance_subjects.contains_key(&instance));
}

/// Cover both orderings at the boundary between a pending handshake and an
/// established response. Reading a prologue alone must not defeat removal.
#[tokio::test]
async fn response_prologue_acceptance_is_ordered_with_worker_removal() {
    let server = test_server().await;
    for removal_first in [true, false] {
        let instance = make_eid("ns", "comp", "generate", u64::from(removal_first));
        let (subject, _provider) = register_and_get_subject(&server).await;
        assert!(server.associate_instance(&subject, None, &instance).await);
        let pending = TcpStreamServer::take_response_stream(&server.state, &subject).unwrap();
        let guard = ResponseRegistrationGuard {
            state: server.state.clone(),
            subject: subject.clone(),
            is_active: true,
        };

        if removal_first {
            assert_eq!(server.cancel_instance_streams(&instance).await, 1);
            assert!(
                !guard.accept(),
                "a cancelled handshake must not be accepted"
            );
            assert!(pending.cancellation.is_cancelled());
        } else {
            assert!(guard.accept());
            assert_eq!(server.cancel_instance_streams(&instance).await, 0);
            assert!(!pending.cancellation.is_cancelled());
        }

        let state = server.state.lock();
        assert!(!state.rx_cancellations.contains_key(&subject));
        assert!(!state.subject_instance.contains_key(&subject));
        assert!(!state.instance_subjects.contains_key(&instance));
    }
}

/// A peer that never reads Kill must not delay the requester or retain the
/// handshake registration. Its socket cleanup must also have a deadline.
#[tokio::test(start_paused = true)]
async fn cancelled_handshake_unblocks_before_stalled_cleanup() {
    let server = test_server().await;
    let instance = make_eid("ns", "comp", "generate", 42);
    let (subject, provider) = register_and_get_subject(&server).await;
    assert!(server.associate_instance(&subject, None, &instance).await);
    let pending = TcpStreamServer::take_response_stream(&server.state, &subject).unwrap();
    let guard = ResponseRegistrationGuard {
        state: server.state.clone(),
        subject: subject.clone(),
        is_active: true,
    };
    // One byte cannot hold a framed Kill; retaining the unread peer stalls send().
    let (socket, _peer) = tokio::io::duplex(1);
    let writer = FramedWrite::new(Box::new(socket) as BoxWrite, TwoPartCodec::default());
    let cleanup = tokio::spawn(cancel_response_handshake(
        pending.connection,
        Some(guard),
        writer,
    ));

    assert!(
        time::timeout(Duration::from_millis(50), provider)
            .await
            .expect("requester must be released before network cleanup")
            .is_err()
    );
    assert!(
        !cleanup.is_finished(),
        "peer should still be blocking the Kill write"
    );
    {
        let state = server.state.lock();
        assert!(!state.rx_cancellations.contains_key(&subject));
        assert!(!state.subject_instance.contains_key(&subject));
        assert!(!state.instance_subjects.contains_key(&instance));
    }
    time::advance(HANDSHAKE_CANCEL_CLEANUP_TIMEOUT).await;
    time::timeout(Duration::from_millis(50), cleanup)
        .await
        .expect("network cleanup must stop at its deadline")
        .unwrap();
}

/// A framing/decode error from the worker side is unrecoverable for
/// this stream but must not panic the worker. Server should send Kill
/// and tear down only this connection.
#[tokio::test]
async fn test_tcp_stream_server_sends_kill_on_read_error() {
    let (mut framed_reader, framed_writer, _receiver) = open_registered_response_stream().await;

    let mut raw_writer = framed_writer.into_inner();
    raw_writer.write_all(&[0u8; 8]).await.unwrap();
    raw_writer.shutdown().await.unwrap();

    assert_eq!(
        recv_control_message(&mut framed_reader).await,
        ControlMessage::Kill,
        "framing read error should kill only this stream"
    );
}

/// Sentinel is supposed to be header-only. A misbehaving client that
/// attaches a data payload must not panic the worker via assert!().
#[tokio::test]
async fn test_tcp_stream_server_sends_kill_on_sentinel_with_data() {
    let (mut framed_reader, mut framed_writer, _receiver) = open_registered_response_stream().await;

    let header = serde_json::to_vec(&ControlMessage::Sentinel)
        .unwrap()
        .into();
    framed_writer
        .send(TwoPartMessage::from_parts(
            header,
            Bytes::from_static(b"unexpected payload"),
        ))
        .await
        .unwrap();

    assert_eq!(
        recv_control_message(&mut framed_reader).await,
        ControlMessage::Kill,
        "Sentinel with data should kill only this stream"
    );
}

/// The prologue must be a HeaderOnly frame. A non-HeaderOnly prologue
/// (data-only or mixed) must surface as Err to the requester rather
/// than panic the worker.
#[tokio::test]
async fn test_tcp_stream_server_returns_error_on_invalid_prologue() {
    let options = ServerOptions::builder().port(0).build().unwrap();
    let server = TcpStreamServer::new_with_resolver(options, StubResolver::not_found())
        .await
        .unwrap();
    let context = Context::new(());
    let stream_options = StreamOptions::builder()
        .context(context.context())
        .enable_request_stream(false)
        .enable_response_stream(true)
        .build()
        .unwrap();
    let pending_connection = server.register(stream_options).await;
    let registered_stream = pending_connection.recv_stream.unwrap();
    let (connection_info, stream_provider) = registered_stream.into_parts();
    let tcp_info: TcpStreamConnectionInfo = connection_info.try_into().unwrap();

    let stream = TcpStream::connect(&tcp_info.address).await.unwrap();
    let (_read_half, write_half) = tokio::io::split(stream);
    let mut framed_writer = FramedWrite::new(write_half, TwoPartCodec::default());

    let handshake = CallHomeHandshake {
        subject: tcp_info.subject,
        stream_type: StreamType::Response,
    };
    framed_writer
        .send(TwoPartMessage::from_header(
            serde_json::to_vec(&handshake).unwrap().into(),
        ))
        .await
        .unwrap();

    // Send a data-only frame in the prologue slot.
    framed_writer
        .send(TwoPartMessage::from_data(Bytes::from_static(
            b"not a prologue",
        )))
        .await
        .unwrap();

    let outcome = tokio::time::timeout(std::time::Duration::from_secs(1), stream_provider)
        .await
        .expect("stream provider should resolve quickly")
        .expect("stream provider channel should not be dropped");
    // StreamReceiver doesn't impl Debug, so we can't use `.expect_err`.
    match outcome {
        Err(err) => assert!(
            err.contains("malformed prologue"),
            "expected malformed-prologue error, got: {err}"
        ),
        Ok(_) => panic!("invalid prologue should produce an error, but got Ok"),
    }
}

/// A prologue from a newer worker may carry an `ErrorType` this build does
/// not know; its legacy error must still reach the requester.
#[tokio::test]
async fn test_unknown_typed_error_preserves_the_legacy_prologue_error() {
    let options = ServerOptions::builder().port(0).build().unwrap();
    let server = TcpStreamServer::new_with_resolver(options, StubResolver::not_found())
        .await
        .unwrap();
    let context = Context::new(());
    let stream_options = StreamOptions::builder()
        .context(context.context())
        .enable_request_stream(false)
        .enable_response_stream(true)
        .build()
        .unwrap();
    let pending_connection = server.register(stream_options).await;
    let (connection_info, stream_provider) = pending_connection.recv_stream.unwrap().into_parts();
    let tcp_info: TcpStreamConnectionInfo = connection_info.try_into().unwrap();

    let stream = TcpStream::connect(&tcp_info.address).await.unwrap();
    let (_read_half, write_half) = tokio::io::split(stream);
    let mut framed_writer = FramedWrite::new(write_half, TwoPartCodec::default());

    let handshake = CallHomeHandshake {
        subject: tcp_info.subject,
        stream_type: StreamType::Response,
    };
    framed_writer
        .send(TwoPartMessage::from_header(
            serde_json::to_vec(&handshake).unwrap().into(),
        ))
        .await
        .unwrap();

    // Correctly framed HeaderOnly, but the typed error names a variant this
    // build does not know.
    framed_writer
        .send(TwoPartMessage::from_header(Bytes::from_static(
            br#"{"error":"Generate Error: boom","typed_error":{"error_type":"VariantFromTheFuture","message":"boom"}}"#,
        )))
        .await
        .unwrap();

    let outcome = tokio::time::timeout(std::time::Duration::from_secs(5), stream_provider)
        .await
        .expect("stream provider should resolve quickly")
        .expect("the oneshot must be notified, not dropped");

    // `StreamReceiver` is not `Debug`, so match instead of `expect_err`.
    match outcome {
        Err(err) => {
            assert_eq!(err.message, "Generate Error: boom");
            assert!(err.typed_error.is_none());
        }
        Ok(_) => panic!("an error prologue must not yield a usable stream"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_concurrent_response_registration_and_call_home() {
    const STREAMS: usize = 128;

    let result = time::timeout(Duration::from_secs(20), async {
        let server = test_server().await;
        let mut pending_streams = Vec::with_capacity(STREAMS);
        let mut client_tasks = Vec::with_capacity(STREAMS);

        for idx in 0..STREAMS {
            let context = Context::new(());
            let options = StreamOptions::builder()
                .context(context.context())
                .enable_request_stream(false)
                .enable_response_stream(true)
                .build()
                .unwrap();

            let pending = server.register(options).await;
            let registered_stream = pending.recv_stream.unwrap();
            let (connection_info, stream_provider) = registered_stream.into_parts();
            let client_context =
                Context::with_id_and_metadata((), context.id().to_string(), Default::default());
            let payload = Bytes::from(format!("payload-{idx}"));

            pending_streams.push((idx, payload.clone(), stream_provider));
            client_tasks.push(tokio::spawn(async move {
                let mut sender = TcpClient::create_response_stream(
                    client_context.context(),
                    connection_info,
                    None,
                )
                .await
                .unwrap();
                sender.send_prologue(None).await.unwrap();
                sender.send(payload).await.unwrap();
            }));
        }

        for task in client_tasks {
            task.await.unwrap();
        }

        for (idx, expected, stream_provider) in pending_streams {
            let mut stream = stream_provider.await.unwrap().unwrap();
            let actual = stream.rx.recv().await.unwrap();
            assert_eq!(actual, expected, "payload mismatch for stream {idx}");
        }
    })
    .await;

    assert!(
        result.is_ok(),
        "concurrent response registration and call-home timed out"
    );
}

#[tokio::test]
async fn test_response_stream_cancellation_before_prologue() {
    temp_env::async_with_vars(
        [
            ("DYN_TCP_TLS_CERT_PATH", None::<&str>),
            ("DYN_TCP_TLS_KEY_PATH", None),
            ("DYN_TCP_TLS_CLIENT_CA_CERT_PATH", None),
            ("DYN_TCP_TLS_CA_CERT_PATH", None),
            ("DYN_TCP_TLS_INSECURE", None),
            ("DYN_TCP_TLS_CLIENT_CERT_PATH", None),
            ("DYN_TCP_TLS_CLIENT_KEY_PATH", None),
        ],
        async {
            let server = test_server().await;
            for action in [Some(ControlMessage::Stop), Some(ControlMessage::Kill), None] {
                tokio::time::timeout(Duration::from_secs(5), async {
                    let context = Context::new(()).context();
                    let options = StreamOptions::builder()
                        .context(context.clone())
                        .enable_request_stream(false)
                        .enable_response_stream(true)
                        .build()
                        .unwrap();
                    let pending = server.register(options).await;
                    let (connection_info, stream_provider) =
                        pending.recv_stream.unwrap().into_parts();
                    let worker_context = Context::with_id_and_metadata(
                        (),
                        context.id().to_string(),
                        Default::default(),
                    )
                    .context();
                    let sender = TcpClient::create_response_stream(
                        worker_context.clone(),
                        connection_info,
                        None,
                    )
                    .await
                    .unwrap();

                    let stream_provider = match action {
                        Some(ControlMessage::Stop) => {
                            context.stop_generating();
                            Some(stream_provider)
                        }
                        Some(ControlMessage::Kill) => {
                            context.kill();
                            Some(stream_provider)
                        }
                        None => {
                            drop(stream_provider);
                            assert!(!context.is_stopped());
                            None
                        }
                        Some(ControlMessage::Sentinel) => unreachable!(),
                    };
                    if let Some(stream_provider) = stream_provider {
                        let failure = match stream_provider.await.unwrap() {
                            Err(failure) => failure,
                            Ok(_) => {
                                panic!("cancellation must not establish a response stream")
                            }
                        };
                        assert_eq!(
                            failure.typed_error.as_ref().map(|error| error.error_type()),
                            Some(ErrorType::Cancelled)
                        );
                    }
                    worker_context.stopped().await;
                    sender.tx.closed().await;
                    assert_eq!(
                        worker_context.is_killed(),
                        action != Some(ControlMessage::Stop)
                    );
                })
                .await
                .unwrap_or_else(|_| panic!("cancellation before prologue timed out: {action:?}"));
            }
        },
    )
    .await;
}

/// A worker that refuses a request before producing any response bytes must
/// keep its error type all the way to the requesting side.
#[tokio::test]
async fn test_typed_prologue_error_survives_to_requester() {
    let server = test_server().await;
    let context = Context::new(());
    let options = StreamOptions::builder()
        .context(context.context())
        .enable_request_stream(false)
        .enable_response_stream(true)
        .build()
        .unwrap();

    let pending = server.register(options).await;
    let (connection_info, stream_provider) = pending.recv_stream.unwrap().into_parts();
    let client_context =
        Context::with_id_and_metadata((), context.id().to_string(), Default::default());

    let worker_error = DynamoError::builder()
        .error_type(ErrorType::Backend(BackendError::InvalidArgument))
        .message("multimodal input is not supported by this backend")
        .build();

    let mut sender =
        TcpClient::create_response_stream(client_context.context(), connection_info, None)
            .await
            .unwrap();
    sender
        .send_prologue_typed(Some(StreamPrologueError::new(
            "Generate Error: multimodal input is not supported by this backend",
            worker_error,
        )))
        .await
        .unwrap();

    let outcome = tokio::time::timeout(std::time::Duration::from_secs(5), stream_provider)
        .await
        .expect("stream provider should resolve quickly")
        .expect("stream provider channel should not be dropped");

    // `StreamReceiver` is not `Debug`, so match instead of `expect_err`.
    let prologue_error = match outcome {
        Err(err) => err,
        Ok(_) => panic!("an error prologue must not yield a usable stream"),
    };
    assert_eq!(
        prologue_error.typed_error.as_ref().map(|e| e.error_type()),
        Some(ErrorType::Backend(BackendError::InvalidArgument)),
        "the worker's error type must survive the prologue round trip"
    );
}

// ==================== request_stream_send_handler integration tests ====================
//
// These exercise the closing-message contract of `request_stream_send_handler`
// end-to-end: register a request stream, dial it as a raw client (so we can
// inspect frames directly), then trigger each of the exit branches and
// assert which ControlMessage arrives on the wire.

use futures::SinkExt;

/// Register a request stream and dial it with a raw client. Returns the
/// framed reader on the raw client side, the StreamSender held by the
/// upstream, and the upstream's engine context (so the test can drive
/// kill / stop externally).
async fn register_and_dial_request_stream(
    server: &TcpStreamServer,
) -> (
    FramedRead<tokio::io::ReadHalf<TcpStream>, TwoPartCodec>,
    super::StreamSender,
    Arc<dyn AsyncEngineContext>,
) {
    let upstream_ctx = Context::new(()).context();
    let options = StreamOptions::builder()
        .context(upstream_ctx.clone())
        .enable_request_stream(true)
        .enable_response_stream(false)
        .build()
        .unwrap();

    let pending = server.register(options).await;
    let send_stream = pending.send_stream.unwrap();
    let (conn_info, send_provider) = send_stream.into_parts();
    let tcp_info: TcpStreamConnectionInfo = conn_info.try_into().unwrap();

    let raw = TcpStream::connect(&tcp_info.address).await.unwrap();
    let (read_half, write_half) = tokio::io::split(raw);
    let framed_reader = FramedRead::new(read_half, TwoPartCodec::default());
    let mut framed_writer = FramedWrite::new(write_half, TwoPartCodec::default());

    let handshake = super::CallHomeHandshake {
        subject: tcp_info.subject.clone(),
        stream_type: StreamType::Request,
    };
    let handshake_bytes = serde_json::to_vec(&handshake).unwrap();
    framed_writer
        .send(TwoPartMessage::from_header(handshake_bytes.into()))
        .await
        .unwrap();
    drop(framed_writer);

    let sender = send_provider.await.unwrap().unwrap();
    (framed_reader, sender, upstream_ctx)
}

/// Pull frames off the raw client reader until the first `ControlMessage`
/// arrives, ignoring any DataOnly frames before it. Returns the variant.
async fn next_control_message(
    reader: &mut FramedRead<tokio::io::ReadHalf<TcpStream>, TwoPartCodec>,
) -> ControlMessage {
    loop {
        let frame = reader
            .next()
            .await
            .expect("socket closed before control message arrived")
            .expect("decode error");
        if let Some(header) = frame.header() {
            return serde_json::from_slice::<ControlMessage>(header)
                .expect("invalid control message bytes");
        }
        // DataOnly frame — skip and keep reading.
    }
}

/// Dropping the upstream's StreamSender drains `request_rx` and the server
/// emits [`ControlMessage::Sentinel`] as the closing frame.
#[tokio::test]
async fn test_request_stream_sends_sentinel_on_clean_drop() {
    let server = test_server().await;
    let (mut reader, sender, _ctx) = register_and_dial_request_stream(&server).await;

    drop(sender);

    let ctrl = next_control_message(&mut reader).await;
    assert!(
        matches!(ctrl, ControlMessage::Sentinel),
        "clean drain should emit Sentinel, got {ctrl:?}"
    );
}

/// `context.kill()` makes the server emit [`ControlMessage::Kill`] before
/// shutting down the write half.
#[tokio::test]
async fn test_request_stream_sends_kill_on_context_killed() {
    let server = test_server().await;
    let (mut reader, _sender, ctx) = register_and_dial_request_stream(&server).await;

    ctx.kill();

    let ctrl = next_control_message(&mut reader).await;
    assert!(
        matches!(ctrl, ControlMessage::Kill),
        "context.kill() should emit Kill, got {ctrl:?}"
    );
}

/// `context.stop()` makes the server emit [`ControlMessage::Stop`] before
/// shutting down the write half.
#[tokio::test]
async fn test_request_stream_sends_stop_on_context_stopped() {
    let server = test_server().await;
    let (mut reader, _sender, ctx) = register_and_dial_request_stream(&server).await;

    ctx.stop();

    let ctrl = next_control_message(&mut reader).await;
    assert!(
        matches!(ctrl, ControlMessage::Stop),
        "context.stop() should emit Stop, got {ctrl:?}"
    );
}

// ---- accept-loop backoff under resource exhaustion (issue #11822) ----

#[cfg(unix)]
fn emfile_error() -> std::io::Error {
    std::io::Error::from_raw_os_error(libc::EMFILE)
}

#[cfg(unix)]
#[test]
fn accept_backoff_classifies_all_exhaustion_errnos() {
    for errno in [libc::EMFILE, libc::ENFILE, libc::ENOBUFS, libc::ENOMEM] {
        let err = std::io::Error::from_raw_os_error(errno);
        assert_eq!(
            AcceptBackoff::classify(&err),
            AcceptFailure::Exhaustion,
            "errno {errno} must classify as exhaustion"
        );
    }
    // Ordinary errors stay on the immediate-retry path.
    let ordinary = std::io::Error::from(std::io::ErrorKind::ConnectionAborted);
    assert_eq!(AcceptBackoff::classify(&ordinary), AcceptFailure::Ordinary,);
}

#[cfg(unix)]
#[test]
fn accept_backoff_grows_resets_and_rate_limits() {
    let mut backoff = AcceptBackoff::default();
    let now = std::time::Instant::now();

    // Delay doubles per consecutive failure and saturates at the ceiling.
    let delays: Vec<Duration> = (0..12)
        .map(|_| backoff.record_exhaustion(now).delay)
        .collect();
    assert!(delays[0] > Duration::ZERO);
    let sat = delays
        .iter()
        .position(|d| *d == ACCEPT_BACKOFF_MAX_DELAY)
        .expect("delay reaches the ceiling");
    for pair in delays[..=sat].windows(2) {
        assert!(
            pair[1] > pair[0],
            "delay must grow: {:?} -> {:?}",
            pair[0],
            pair[1]
        );
    }
    assert!(delays[sat..].iter().all(|d| *d == ACCEPT_BACKOFF_MAX_DELAY));

    // A successful accept resets the schedule to the initial delay.
    backoff.record_success(|| now);
    assert_eq!(
        backoff.record_exhaustion(now).delay,
        ACCEPT_BACKOFF_INITIAL_DELAY,
    );

    // The summary is rate-limited: one emission per interval, carrying the
    // count of failures suppressed since the previous one.
    let t0 = std::time::Instant::now();
    let mut backoff = AcceptBackoff::default();
    let emitted: Vec<Option<u64>> = (0..50)
        .map(|_| backoff.record_exhaustion(t0).log_suppressed)
        .collect();
    assert_eq!(emitted.iter().filter(|e| e.is_some()).count(), 1);
    assert_eq!(emitted[0], Some(0));

    let t1 = t0 + ACCEPT_BACKOFF_LOG_INTERVAL + Duration::from_millis(1);
    assert_eq!(
        backoff.record_exhaustion(t1).log_suppressed,
        Some(49),
        "next emission reports every failure suppressed since the last one",
    );

    // Recovery shares the rate-limit window with the failure summary, so a
    // flapping listener cannot emit a recovery line per accept.
    let mut backoff = AcceptBackoff::default();
    let t0 = std::time::Instant::now();
    assert_eq!(backoff.record_exhaustion(t0).log_suppressed, Some(0));
    backoff.record_exhaustion(t0);
    backoff.record_exhaustion(t0);
    assert_eq!(
        backoff.record_success(|| t0),
        None,
        "recovery inside the log window must not emit",
    );
    backoff.record_exhaustion(t0);
    assert_eq!(
        backoff.record_success(|| t0 + ACCEPT_BACKOFF_LOG_INTERVAL),
        Some(3),
        "after the window elapses the recovery emits with the rolled-forward count",
    );
}

#[cfg(unix)]
#[tokio::test]
async fn accept_backoff_socket_recovers_after_injected_exhaustion() {
    use crate::metrics::transport_metrics::TCP_ACCEPT_BACKOFF_TOTAL;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral listener");
    let addr = listener.local_addr().expect("local_addr");

    let mut backoff = AcceptBackoff::default();
    let counter_before = TCP_ACCEPT_BACKOFF_TOTAL.get();

    let started = std::time::Instant::now();
    let mut expected_total = Duration::ZERO;
    for _ in 0..3 {
        expected_total += handle_accept_error(&emfile_error(), &mut backoff).await;
    }
    assert!(expected_total >= ACCEPT_BACKOFF_INITIAL_DELAY * 3);
    assert!(
        started.elapsed() >= expected_total,
        "the accept loop must sleep, not spin; elapsed {:?}",
        started.elapsed(),
    );
    assert!(TCP_ACCEPT_BACKOFF_TOTAL.get() >= counter_before + 3.0);

    let client = tokio::spawn(async move { tokio::net::TcpStream::connect(addr).await });
    let (accepted, _peer) = tokio::time::timeout(Duration::from_secs(5), listener.accept())
        .await
        .expect("listener should still accept after backing off")
        .expect("accept should succeed");
    let _client = client.await.expect("client task").expect("client connect");
    drop(accepted);

    backoff.record_success(std::time::Instant::now);
    assert_eq!(
        backoff.record_exhaustion(std::time::Instant::now()).delay,
        ACCEPT_BACKOFF_INITIAL_DELAY,
    );
}
