// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::fmt;
use std::io;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use dynamo_global_view_broadcaster::{Frame, PoolViewBroadcaster};
use tokio::sync::mpsc;
use tokio::time::timeout;

/// Formats like an `anyhow` chain: the cause is only in the alternate form.
struct ChainedError;

impl fmt::Display for ChainedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if f.alternate() {
            write!(
                f,
                "connect to Global Router: tcp connect error: Connection timed out"
            )
        } else {
            write!(f, "connect to Global Router")
        }
    }
}

#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl io::Write for Captured {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn attach_failure_log_includes_the_error_chain() {
    let captured = Captured::default();
    let writer = captured.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);

    let broadcaster = PoolViewBroadcaster::<&'static str, u64>::new();
    let (_directory_tx, directory_rx) = tokio::sync::watch::channel(HashSet::from(["a"]));
    let (attempts_tx, mut attempts_rx) = mpsc::unbounded_channel();
    let run = broadcaster.run(directory_rx, move |_router: &'static str| {
        let attempts_tx = attempts_tx.clone();
        async move {
            let _ = attempts_tx.send(());
            Err::<mpsc::Sender<Frame<&'static str, u64>>, _>(ChainedError)
        }
    });
    let logged = async {
        attempts_rx.recv().await.unwrap();
        loop {
            let log = String::from_utf8(captured.0.lock().unwrap().clone()).unwrap();
            if log.contains("Global view attach failed") {
                return log;
            }
            tokio::task::yield_now().await;
        }
    };
    let log = tokio::select! {
        _ = run => panic!("run stopped while the directory is open"),
        log = timeout(Duration::from_secs(2), logged) => log.unwrap(),
    };

    assert!(
        log.contains("tcp connect error: Connection timed out"),
        "{log}"
    );
}
