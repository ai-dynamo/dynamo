// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The relay of "prefilled" from a draft decoder to a target decoder.
//!
//! The session adapter gives the session descriptor to the frontend at
//! "ready", before the draft decoder has the draft state of the prompt. The
//! target decoder can thus start its work early, but it must not ask for
//! draft tokens before "prefilled". Only the adapter gets that message, on
//! the session connection. The target decoder asks the relay for it:
//!
//! ```text
//!  target decoder                    relay                 draft decoder
//!       |--- {"request_id":N} -------->|                         |
//!       |                              |<-- {"prefilled":N} -----|
//!       |<-- {"prefilled":N} ----------|
//!       |          (the relay closes the connection)
//! ```
//!
//! The relay answers immediately when "prefilled" came first. When it does
//! not know the session, or the session ends before "prefilled", it closes
//! the connection and sends no line.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use dynamo_backend_common::DynamoError;
use dynamo_backend_common::error::invalid_argument;
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio::time::{sleep, timeout};
use tokio_util::sync::CancellationToken;

/// The largest request line that the relay reads.
const REQUEST_LIMIT: u64 = 256;
/// The limit for a client to send its request line.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// For each open session, the receiver that shows if "prefilled" came.
type Sessions = Arc<Mutex<HashMap<u64, watch::Receiver<bool>>>>;

pub(crate) struct PrefilledRelay {
    /// `<host>:<port>` at which a target decoder reaches the relay.
    endpoint: String,
    sessions: Sessions,
}

impl PrefilledRelay {
    /// Listens on `port` of all addresses of this host. With port 0 the
    /// system selects a free port. The relay stops when `stop` is cancelled.
    pub(crate) async fn bind(
        host: &str,
        port: u16,
        stop: CancellationToken,
    ) -> Result<Self, DynamoError> {
        let listener = TcpListener::bind(("0.0.0.0", port))
            .await
            .and_then(|listener| Ok((listener.local_addr()?.port(), listener)));
        let (port, listener) = listener.map_err(|error| {
            invalid_argument(format!(
                "could not listen on port {port} for the relay of \"prefilled\": {error}"
            ))
        })?;
        let relay = Self {
            endpoint: format!("{host}:{port}"),
            sessions: Sessions::default(),
        };
        tokio::spawn(accept(listener, Arc::clone(&relay.sessions), stop));
        tracing::info!(
            endpoint = relay.endpoint,
            "The relay of \"prefilled\" listens"
        );
        Ok(relay)
    }

    pub(crate) fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Makes the session `request_id` known to the relay until the returned
    /// value drops.
    pub(crate) fn session(&self, request_id: u64) -> RelayedSession {
        let (prefilled, receiver) = watch::channel(false);
        self.sessions
            .lock()
            .expect("relay sessions mutex")
            .insert(request_id, receiver);
        RelayedSession {
            request_id,
            prefilled,
            sessions: Arc::clone(&self.sessions),
        }
    }
}

/// A session that the relay knows. When it drops, each client that waits for
/// the session gets a closed connection.
pub(crate) struct RelayedSession {
    request_id: u64,
    prefilled: watch::Sender<bool>,
    sessions: Sessions,
}

impl RelayedSession {
    /// Tells the clients of the session that "prefilled" came.
    pub(crate) fn prefilled(&self) {
        self.prefilled.send_replace(true);
    }
}

impl Drop for RelayedSession {
    fn drop(&mut self) {
        self.sessions
            .lock()
            .expect("relay sessions mutex")
            .remove(&self.request_id);
    }
}

async fn accept(listener: TcpListener, sessions: Sessions, stop: CancellationToken) {
    loop {
        let accepted = tokio::select! {
            _ = stop.cancelled() => return,
            accepted = listener.accept() => accepted,
        };
        match accepted {
            Ok((socket, _)) => {
                tokio::spawn(answer(socket, Arc::clone(&sessions)));
            }
            Err(error) => {
                tracing::warn!(%error, "The relay of \"prefilled\" could not accept a connection");
                sleep(Duration::from_millis(100)).await;
            }
        }
    }
}

/// Serves one client: one request line, then at most one reply line.
async fn answer(socket: TcpStream, sessions: Sessions) {
    let (reader, mut writer) = socket.into_split();
    let mut line = String::new();
    let mut reader = BufReader::new(reader).take(REQUEST_LIMIT);
    if !matches!(
        timeout(REQUEST_TIMEOUT, reader.read_line(&mut line)).await,
        Ok(Ok(_))
    ) {
        return;
    }
    let request_id = serde_json::from_str::<Value>(&line)
        .ok()
        .and_then(|request| request["request_id"].as_u64());
    let receiver = request_id.and_then(|request_id| {
        sessions
            .lock()
            .expect("relay sessions mutex")
            .get(&request_id)
            .cloned()
    });
    let (Some(request_id), Some(mut receiver)) = (request_id, receiver) else {
        return;
    };
    // The wait fails when the session ends first.
    if receiver.wait_for(|prefilled| *prefilled).await.is_ok() {
        let reply = format!("{{\"prefilled\":{request_id}}}\n");
        let _ = writer.write_all(reply.as_bytes()).await;
    }
}
