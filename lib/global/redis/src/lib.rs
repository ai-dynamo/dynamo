// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Redis connection that the Global Router stores share.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use futures::FutureExt;
use futures::future::{BoxFuture, Shared};
use redis::aio::MultiplexedConnection;
use redis::{AsyncConnectionConfig, Client, RedisResult};

#[cfg(any(test, feature = "testing"))]
pub mod testing;

/// One shared Redis connection, cached only after its setup (AUTH, SELECT)
/// succeeds. A rejected setup is not cached, so the next call connects again.
/// `ConnectionManager` keeps a failed setup until the process restarts.
pub struct Connection {
    client: Client,
    config: AsyncConnectionConfig,
    current: Mutex<Current>,
}

type Attempt = Shared<BoxFuture<'static, RedisResult<MultiplexedConnection>>>;

#[derive(Default)]
struct Current {
    generation: u64,
    state: State,
}

#[derive(Default)]
enum State {
    #[default]
    Idle,
    /// Concurrent callers await this one attempt. A cancelled caller leaves it
    /// here, so the next caller continues it within its connect timeout.
    Connecting(Attempt),
    Ready(MultiplexedConnection),
}

impl Connection {
    pub fn new(client: Client, timeout: Duration) -> Self {
        Self {
            client,
            config: AsyncConnectionConfig::new()
                .set_connection_timeout(Some(timeout))
                .set_response_timeout(Some(timeout)),
            current: Mutex::default(),
        }
    }

    fn current(&self) -> MutexGuard<'_, Current> {
        self.current.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The cached connection, or the result of the one connection attempt in
    /// progress. The generation identifies the connection for `check`.
    pub async fn get(&self) -> RedisResult<(u64, MultiplexedConnection)> {
        let (generation, attempt) = {
            let mut current = self.current();
            let attempt = match &current.state {
                State::Ready(connection) => return Ok((current.generation, connection.clone())),
                State::Connecting(attempt) => Some(attempt.clone()),
                State::Idle => None,
            };
            let attempt = attempt.unwrap_or_else(|| {
                let (client, config) = (self.client.clone(), self.config.clone());
                let attempt = async move {
                    client
                        .get_multiplexed_async_connection_with_config(&config)
                        .await
                }
                .boxed()
                .shared();
                current.generation += 1;
                current.state = State::Connecting(attempt.clone());
                attempt
            });
            (current.generation, attempt)
        };
        let result = attempt.await;
        let mut current = self.current();
        if current.generation == generation && matches!(current.state, State::Connecting(_)) {
            current.state = match &result {
                Ok(connection) => State::Ready(connection.clone()),
                Err(_) => State::Idle,
            };
        }
        result.map(|connection| (generation, connection))
    }

    /// Drops the connection after an error that breaks it, unless a newer
    /// connection replaced it. The failed command is not sent again, because
    /// its outcome can be unknown.
    pub fn check<T>(&self, generation: u64, result: RedisResult<T>) -> RedisResult<T> {
        if let Err(error) = &result
            && error.is_unrecoverable_error()
        {
            let mut current = self.current();
            if current.generation == generation && matches!(current.state, State::Ready(_)) {
                current.state = State::Idle;
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use futures::future::join_all;
    use redis::RedisError;

    use crate::testing::{Plan, StandIn};

    #[tokio::test]
    async fn concurrent_callers_share_one_connection_attempt() {
        let server = StandIn::start(Plan {
            refuse_select: 1,
            ..Plan::default()
        })
        .await;
        let connection = server.connection();

        // 32 callers share one refused setup. It is not cached.
        let results = join_all((0..32).map(|_| connection.get())).await;
        assert!(results.iter().all(Result::is_err));
        assert_eq!(server.accepted(), 1);

        // The next 32 share one new connection, and a warm call opens none.
        let results = join_all((0..32).map(|_| connection.get())).await;
        let generations: HashSet<u64> = results
            .into_iter()
            .map(|result| result.unwrap().0)
            .collect();
        assert_eq!(generations.len(), 1);
        connection.get().await.unwrap();
        assert_eq!(server.accepted(), 2);
    }

    #[tokio::test]
    async fn a_cancelled_caller_leaves_the_attempt_usable() {
        let server = StandIn::start(Plan {
            hold: true,
            ..Plan::default()
        })
        .await;
        let connection = server.connection();

        let mut first = Box::pin(connection.get());
        tokio::select! {
            _ = &mut first => panic!("the stand-in holds SELECT"),
            _ = server.selected.notified() => {}
        }
        drop(first);
        server.release.send_replace(true);
        assert!(connection.get().await.is_ok());
        assert_eq!(server.accepted(), 1);
    }

    #[tokio::test]
    async fn a_late_failure_keeps_the_newer_connection() {
        let server = StandIn::start(Plan::default()).await;
        let connection = server.connection();
        let dropped = || {
            Err::<(), _>(RedisError::from(std::io::Error::from(
                std::io::ErrorKind::BrokenPipe,
            )))
        };

        let (old, _) = connection.get().await.unwrap();
        assert!(connection.check(old, dropped()).is_err());
        let (newer, _) = connection.get().await.unwrap();
        assert_ne!(newer, old);
        // A command on the old connection fails after the newer one exists.
        assert!(connection.check(old, dropped()).is_err());
        assert_eq!(connection.get().await.unwrap().0, newer);
        assert_eq!(server.accepted(), 2);
    }
}
