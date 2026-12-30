// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::utils::ip_resolver::test_support::StubResolver;
use tokio::time::Duration;

/// Engine callback whose renders block until the test releases them, and
/// which reports each render start, so the tests never sleep-and-hope.
fn held_registry() -> (
    crate::metrics::MetricsRegistry,
    tokio::sync::mpsc::UnboundedReceiver<()>,
    std::sync::mpsc::Sender<()>,
) {
    let registry = crate::metrics::MetricsRegistry::new();
    let (started_tx, started_rx) = tokio::sync::mpsc::unbounded_channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = std::sync::Mutex::new(release_rx);
    registry.add_expfmt_callback(Arc::new(move || {
        let _ = started_tx.send(());
        release_rx.lock().unwrap().recv().expect("release");
        Ok("engine_metric 1\n".to_string())
    }));
    (registry, started_rx, release_tx)
}

/// A scrape that arrives while a render is in flight waits on the runtime,
/// not in the blocking pool, and then renders once for every later arrival
/// to share; cancelling the active request does not release the gate.
#[test]
fn scrapes_queue_on_the_gate_and_share_the_next_render() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(2)
        .enable_all()
        .build()
        .expect("runtime");
    rt.block_on(async {
        let (registry, mut started, release) = held_registry();
        let last = Arc::new(tokio::sync::Mutex::new(LastScrape::default()));
        let scrape = |last: &Arc<tokio::sync::Mutex<LastScrape>>| {
            let (last, registry) = (last.clone(), registry.clone());
            // Sample arrival here: the task's first poll can land after the next render starts.
            let requested_at = Instant::now();
            tokio::spawn(async move { render_scrape_at(last, registry, requested_at).await })
        };

        // First scrape starts a render, then its request is cancelled.
        let first = scrape(&last);
        tokio::time::timeout(Duration::from_secs(5), started.recv())
            .await
            .expect("first render started")
            .expect("started");
        first.abort();
        let _ = tokio::time::timeout(Duration::from_secs(5), first)
            .await
            .expect("cancelled scrape settled");
        assert!(
            last.try_lock().is_err(),
            "cancelling the request must not release the gate"
        );

        // Two scrapes arrive during that render. They must wait on the gate,
        // leaving the pool's other thread free for unrelated work.
        let second = scrape(&last);
        let third = scrape(&last);
        tokio::time::timeout(Duration::from_secs(5), tokio::task::spawn_blocking(|| ()))
            .await
            .expect("a waiting scrape occupied a blocking thread")
            .expect("probe");

        // Releasing the cancelled render lets the second scrape render; the
        // third arrived before that render started and shares it.
        release.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(5), started.recv())
            .await
            .expect("second render started")
            .expect("started");
        release.send(()).unwrap();
        let second = tokio::time::timeout(Duration::from_secs(5), second)
            .await
            .expect("second scrape finished")
            .expect("task")
            .expect("render");
        let third = tokio::time::timeout(Duration::from_secs(5), third)
            .await
            .expect("third scrape finished")
            .expect("task")
            .expect("render");
        assert_eq!(second, third);
        assert!(
            std::str::from_utf8(&second)
                .unwrap()
                .contains("engine_metric 1")
        );
        assert!(
            started.try_recv().is_err(),
            "the third scrape must share the second render, not start its own"
        );
    });
}

#[test]
fn advertised_address_stays_in_the_bound_family() {
    let mut resolver = StubResolver::not_found();
    resolver.interfaces = vec![
        ("lo", "127.0.0.1".parse().unwrap()),
        ("eth0", "2001:db8::20".parse().unwrap()),
    ];

    let advertised = advertised_socket_addr("0.0.0.0:8080".parse().unwrap(), &resolver)
        .expect("wildcard advertisement should resolve");

    assert_eq!(advertised, "127.0.0.1:8080".parse().unwrap());
}

#[cfg(unix)]
#[tokio::test]
async fn test_rebinding_listener_serves_again_after_listener_shutdown() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();

    let shutdown_result = socket2::SockRef::from(&listener).shutdown(std::net::Shutdown::Both);

    let mut rebinding = RebindingTcpListener::new(listener, address, Duration::from_millis(10));

    if let Err(error) = shutdown_result {
        eprintln!("skipping: this platform refused shutdown on a listening socket: {error}");
        return;
    }

    let accepted = tokio::spawn(async move { rebinding.accept().await });

    let mut accepted = accepted;
    let mut clients = Vec::new();
    let peer = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let Ok(stream) = tokio::net::TcpStream::connect(address).await else {
                tokio::time::sleep(Duration::from_millis(10)).await;
                continue;
            };
            let client_addr = stream.local_addr().unwrap();
            clients.push((stream, client_addr));
            tokio::select! {
                result = &mut accepted => {
                    let (_io, peer) = result.expect("accept task should not panic");
                    return peer;
                }
                _ = tokio::time::sleep(Duration::from_millis(50)) => {}
            }
        }
    })
    .await
    .expect("listener should rebind and accept connections again");

    assert!(
        clients.iter().any(|(_, client_addr)| *client_addr == peer),
        "accepted connection should be one we opened"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn test_rebinding_listener_keeps_trying_after_a_rebind_fails() {
    let holder = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let contested_address = holder.local_addr().unwrap();

    let broken = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let shutdown_result = socket2::SockRef::from(&broken).shutdown(std::net::Shutdown::Both);

    let mut rebinding =
        RebindingTcpListener::new(broken, contested_address, Duration::from_millis(10));

    if let Err(error) = shutdown_result {
        eprintln!("skipping: this platform refused shutdown on a listening socket: {error}");
        return;
    }

    let accepted = tokio::spawn(async move { rebinding.accept().await });

    tokio::time::sleep(Duration::from_millis(100)).await;
    drop(holder);

    let client = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Ok(stream) = tokio::net::TcpStream::connect(contested_address).await {
                return stream;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("listener should rebind once the address is free again");

    let (_io, peer) = tokio::time::timeout(Duration::from_secs(5), accepted)
        .await
        .expect("accept should return once a later rebind succeeds")
        .expect("accept task should not panic");

    assert_eq!(
        peer,
        client.local_addr().unwrap(),
        "accepted connection should be the one we opened"
    );
}

#[cfg(unix)]
#[test]
fn test_resource_exhaustion_does_not_look_like_a_dead_listener() {
    for code in [libc::ENFILE, libc::ENOBUFS] {
        let error = io::Error::from_raw_os_error(code);
        assert!(
            is_resource_exhaustion_error(&error),
            "errno {code} should be treated as a process resource shortage, got {:?}",
            error.kind()
        );
        assert!(
            !is_connection_error(&error),
            "errno {code} is not a dead connection"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn test_pending_network_errors_leave_the_listener_usable() {
    for code in [
        libc::ENETDOWN,
        libc::EPROTO,
        libc::ENOPROTOOPT,
        libc::EHOSTDOWN,
        libc::ENONET,
        libc::EHOSTUNREACH,
        libc::EOPNOTSUPP,
        libc::ENETUNREACH,
    ] {
        let error = io::Error::from_raw_os_error(code);
        assert!(
            is_connection_error(&error),
            "errno {code} should retry accept"
        );
    }
}

#[tokio::test]
async fn test_rebinding_listener_shutdown_interrupts_failed_rebinds() {
    let holder = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let listener = RebindingTcpListener {
        address: holder.local_addr().unwrap(),
        listener: None,
        rebind_backoff: Duration::from_secs(60),
    };
    let cancel_token = CancellationToken::new();
    let observer = cancel_token.clone();
    let server = tokio::spawn(async move {
        axum::serve(listener, Router::new())
            .with_graceful_shutdown(observer.cancelled_owned())
            .await
            .unwrap();
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        !server.is_finished(),
        "server should keep retrying the held address"
    );
    cancel_token.cancel();
    tokio::time::timeout(Duration::from_secs(1), server)
        .await
        .expect("shutdown should interrupt the 60-second rebind backoff")
        .expect("server task should not panic");
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn test_rebinding_listener_preserves_backlog_during_resource_exhaustion() {
    const CHILD_ENV: &str = "DYNAMO_TEST_LISTENER_EMFILE_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        // Descriptor limits are process-wide; isolate this test from sibling tests.
        let output = tokio::time::timeout(
            Duration::from_secs(15),
            tokio::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "system_status_server::tests::test_rebinding_listener_preserves_backlog_during_resource_exhaustion",
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .kill_on_drop(true)
                .output(),
        )
        .await
        .expect("descriptor-exhaustion child should finish promptly")
        .expect("test child should start");
        assert!(
            output.status.success(),
            "descriptor-exhaustion child failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        return;
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let client = tokio::net::TcpStream::connect(address).await.unwrap();
    let peer = client.local_addr().unwrap();

    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: limit is writable and correctly aligned. Only this child is affected.
    assert_eq!(
        unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) },
        0
    );
    limit.rlim_cur = limit.rlim_cur.min(96);
    // SAFETY: limit is initialized; the soft limit is lowered without changing the hard limit.
    assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limit) }, 0);

    let mut descriptors = Vec::new();
    loop {
        match std::fs::File::open("/dev/null") {
            Ok(file) => descriptors.push(file),
            Err(error) => {
                assert_eq!(error.raw_os_error(), Some(libc::EMFILE));
                break;
            }
        }
    }
    let error = listener.accept().await.unwrap_err();
    assert_eq!(error.raw_os_error(), Some(libc::EMFILE));

    let backoff = Duration::from_millis(200);
    let mut rebinding = RebindingTcpListener::new(listener, address, backoff);
    let started = tokio::time::Instant::now();
    let accepted = rebinding.accept();
    tokio::pin!(accepted);
    assert!(
        tokio::time::timeout(Duration::from_millis(50), accepted.as_mut())
            .await
            .is_err(),
        "accept should wait during descriptor exhaustion"
    );
    drop(descriptors);

    // A fresh bind rules out lingering descriptor pressure as the cause of AddrInUse.
    let _control = TcpListener::bind("127.0.0.1:0").await.unwrap();
    assert_eq!(
        TcpListener::bind(address).await.unwrap_err().kind(),
        io::ErrorKind::AddrInUse,
        "the original listening address should remain held"
    );
    let (_stream, accepted_peer) = tokio::time::timeout(Duration::from_secs(2), accepted)
        .await
        .expect("the queued connection should survive the shortage");
    assert!(
        started.elapsed() >= backoff,
        "accept should finish its resource-shortage backoff before retrying"
    );
    assert_eq!(accepted_peer, peer);
}
