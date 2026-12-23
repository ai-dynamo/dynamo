// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A Redis stand-in for tests of the stores that use [`Connection`].

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use redis::Client;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::sync::{Notify, watch};

use crate::Connection;

/// How a [`StandIn`] answers. Connection `n` (from 0) refuses AUTH while
/// `n < refuse_auth` and SELECT while `n < refuse_select`. With `hold`,
/// each SELECT waits until the test sends `true` on `release`.
#[derive(Default)]
pub struct Plan {
    pub refuse_auth: usize,
    pub refuse_select: usize,
    pub hold: bool,
}

/// A Redis stand-in that counts its connections. It speaks enough of the
/// protocol for the connection setup (AUTH, SELECT), GET and EVALSHA.
pub struct StandIn {
    pub url: String,
    accepted: Arc<AtomicUsize>,
    /// The next GET or EVALSHA fails with WRONGTYPE, once.
    pub fail_next: Arc<AtomicBool>,
    /// Notified when a SELECT arrives.
    pub selected: Arc<Notify>,
    pub release: watch::Sender<bool>,
}

impl StandIn {
    pub async fn start(plan: Plan) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("redis://user:secret@{}/1", listener.local_addr().unwrap());
        let accepted = Arc::new(AtomicUsize::new(0));
        let fail_next = Arc::new(AtomicBool::new(false));
        let selected = Arc::new(Notify::new());
        let (release, released) = watch::channel(!plan.hold);
        let plan = Arc::new(plan);
        let (counter, fail, seen) = (accepted.clone(), fail_next.clone(), selected.clone());
        tokio::spawn(async move {
            while let Ok((socket, _)) = listener.accept().await {
                let number = counter.fetch_add(1, Ordering::SeqCst);
                let (plan, fail, seen) = (plan.clone(), fail.clone(), seen.clone());
                let mut released = released.clone();
                tokio::spawn(async move {
                    let mut socket = BufReader::new(socket);
                    let mut line = String::new();
                    while socket.read_line(&mut line).await.unwrap_or(0) > 0 {
                        let arguments: usize = line[1..].trim().parse().unwrap();
                        let mut command = String::new();
                        for index in 0..arguments * 2 {
                            line.clear();
                            socket.read_line(&mut line).await.unwrap();
                            if index == 1 {
                                command = line.trim().to_uppercase();
                            }
                        }
                        let reply: &[u8] = match command.as_str() {
                            "AUTH" if number < plan.refuse_auth => {
                                b"-WRONGPASS invalid username-password pair or user is disabled.\r\n"
                            }
                            "SELECT" => {
                                seen.notify_one();
                                let _ = released.wait_for(|open| *open).await;
                                if number < plan.refuse_select {
                                    b"-NOPERM this user has no permissions to run the 'select' command\r\n"
                                } else {
                                    b"+OK\r\n"
                                }
                            }
                            "GET" | "EVALSHA" if fail.swap(false, Ordering::SeqCst) => {
                                b"-WRONGTYPE Operation against a key holding the wrong kind of value\r\n"
                            }
                            "GET" => b"$-1\r\n",
                            "EVALSHA" => b"*0\r\n",
                            _ => b"+OK\r\n",
                        };
                        if socket.get_mut().write_all(reply).await.is_err() {
                            break;
                        }
                        line.clear();
                    }
                });
            }
        });
        Self {
            url,
            accepted,
            fail_next,
            selected,
            release,
        }
    }

    pub fn accepted(&self) -> usize {
        self.accepted.load(Ordering::SeqCst)
    }

    pub fn connection(&self) -> Connection {
        Connection::new(
            Client::open(self.url.as_str()).unwrap(),
            Duration::from_secs(2),
        )
    }
}
