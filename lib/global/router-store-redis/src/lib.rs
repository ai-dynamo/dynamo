// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Redis persistence for Global Router session affinity.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_global_common::PoolId;
use dynamo_global_router::affinity::{
    AffinityBinding, AffinityError, AffinityKey, AffinityStore, Expected, WriteOutcome,
};
use futures::FutureExt;
use futures::future::{BoxFuture, Shared};
use redis::aio::MultiplexedConnection;
use redis::{AsyncConnectionConfig, Client, RedisError, RedisResult, Script};
use serde::{Deserialize, Serialize};

// Retain expired revisions for conditional replacement before Redis reclaims them.
const RETENTION_SECS: u64 = 60 * 60;

const COMPARE_EXCHANGE: &str = r#"
local key = KEYS[1]
local condition = ARGV[1]
if condition == 'absent' then
    if redis.call('EXISTS', key) ~= 0 then return 0 end
elseif condition == 'revision' then
    local current = redis.call('GET', key)
    if not current then return 0 end
    local ok, record = pcall(cjson.decode, current)
    if not ok or type(record) ~= 'table' or record.revision ~= ARGV[2] then
        return 0
    end
end
redis.call('SET', key, ARGV[3], 'EXAT', ARGV[4])
return 1
"#;

/// Affinity operations against one Redis primary endpoint.
pub struct RedisAffinityStore {
    connection: Connection,
    compare_exchange: Script,
}

/// One shared Redis connection, cached only after its setup (AUTH, SELECT)
/// succeeds. A rejected setup is not cached, so the next call connects again.
/// `ConnectionManager` keeps a failed setup until the process restarts.
struct Connection {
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
    fn new(client: Client, timeout: Duration) -> Self {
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
    async fn get(&self) -> RedisResult<(u64, MultiplexedConnection)> {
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
    fn check<T>(&self, generation: u64, result: RedisResult<T>) -> RedisResult<T> {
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

impl RedisAffinityStore {
    /// Connects lazily so a Redis outage uses the router's normal fail-open path.
    pub fn new(url: &str, timeout: Duration) -> Result<Self, AffinityError> {
        if !(url.starts_with("redis://") || url.starts_with("rediss://")) {
            return Err(invalid_url());
        }
        // Redis uses rustls's process default, which is ambiguous when both
        // ring and aws-lc-rs are compiled in.
        if url.starts_with("rediss://") {
            let _ = rustls::crypto::ring::default_provider().install_default();
        }
        let client = Client::open(url).map_err(|_| invalid_url())?;
        Ok(Self {
            connection: Connection::new(client, timeout),
            compare_exchange: Script::new(COMPARE_EXCHANGE),
        })
    }
}

fn invalid_url() -> AffinityError {
    AffinityError::Configuration("expected a valid redis:// or rediss:// URL".into())
}

fn backend(error: RedisError) -> AffinityError {
    AffinityError::Backend(format!("Redis: {error}"))
}

fn key(key: &AffinityKey) -> String {
    let mut hasher = blake3::Hasher::new_derive_key("dynamo.global_router.redis.affinity.v1");
    for part in [
        &*key.scope,
        &key.tenant,
        &key.policy,
        &key.model,
        &key.session,
    ] {
        hasher.update(&(part.len() as u64).to_be_bytes());
        hasher.update(part.as_bytes());
    }
    format!("dynamo:affinity:v1:{}", hasher.finalize().to_hex())
}

#[derive(Serialize, Deserialize)]
struct Record<'a> {
    schema_version: u8,
    pool: PoolId,
    revision: std::borrow::Cow<'a, str>,
    updated_at: u64,
    expires_at: u64,
}

fn decode(payload: &[u8]) -> Result<AffinityBinding, AffinityError> {
    let record: Record<'_> = serde_json::from_slice(payload)
        .map_err(|_| AffinityError::InvalidRecord("invalid Redis record JSON".into()))?;
    if record.schema_version != 1
        || record.revision.is_empty()
        || record.pool.as_str().is_empty()
        || record.updated_at >= record.expires_at
    {
        return Err(AffinityError::InvalidRecord(
            "invalid Redis record version or binding fields".into(),
        ));
    }
    Ok(AffinityBinding {
        pool: record.pool,
        revision: record.revision.into_owned(),
        updated_at: record.updated_at,
        expires_at: record.expires_at,
    })
}

#[async_trait]
impl AffinityStore for RedisAffinityStore {
    async fn read(
        &self,
        affinity_key: &AffinityKey,
    ) -> Result<Option<AffinityBinding>, AffinityError> {
        let (generation, mut connection) = self.connection.get().await.map_err(backend)?;
        let result = redis::cmd("GET")
            .arg(key(affinity_key))
            .query_async(&mut connection)
            .await;
        let payload: Option<Vec<u8>> =
            self.connection.check(generation, result).map_err(|error| {
                if error.code() == Some("WRONGTYPE") {
                    AffinityError::InvalidRecord("unexpected Redis key type".into())
                } else {
                    backend(error)
                }
            })?;
        payload.as_deref().map(decode).transpose()
    }

    async fn compare_exchange(
        &self,
        affinity_key: &AffinityKey,
        expected: &Expected,
        binding: &AffinityBinding,
    ) -> Result<WriteOutcome, AffinityError> {
        let (condition, revision) = match expected {
            Expected::Absent => ("absent", ""),
            Expected::Revision(revision) => ("revision", revision.as_str()),
            Expected::Unreadable => ("repair", ""),
        };
        let payload = serde_json::to_vec(&Record {
            schema_version: 1,
            pool: binding.pool.clone(),
            revision: binding.revision.as_str().into(),
            updated_at: binding.updated_at,
            expires_at: binding.expires_at,
        })
        .map_err(|_| AffinityError::InvalidRecord("cannot encode Redis affinity binding".into()))?;
        let (generation, mut connection) = self.connection.get().await.map_err(backend)?;
        let result = self
            .compare_exchange
            .key(key(affinity_key))
            .arg(condition)
            .arg(revision)
            .arg(payload)
            .arg(binding.expires_at.saturating_add(RETENTION_SECS))
            .invoke_async(&mut connection)
            .await;
        let applied: bool = self.connection.check(generation, result).map_err(backend)?;
        Ok(if applied {
            WriteOutcome::Applied
        } else {
            WriteOutcome::Conflict
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use futures::future::join_all;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;
    use tokio::sync::{Notify, watch};

    use super::*;

    /// How a [`StandIn`] answers. Connection `n` (from 0) refuses AUTH while
    /// `n < refuse_auth` and SELECT while `n < refuse_select`. With `hold`,
    /// each SELECT waits until the test sends `true` on `release`.
    #[derive(Default)]
    struct Plan {
        refuse_auth: usize,
        refuse_select: usize,
        hold: bool,
    }

    /// A Redis stand-in that counts its connections. It speaks enough of the
    /// protocol for the connection setup (AUTH, SELECT), GET and EVALSHA.
    struct StandIn {
        url: String,
        accepted: Arc<AtomicUsize>,
        /// The next GET or EVALSHA fails with WRONGTYPE, once.
        fail_next: Arc<AtomicBool>,
        /// Notified when a SELECT arrives.
        selected: Arc<Notify>,
        release: watch::Sender<bool>,
    }

    impl StandIn {
        async fn start(plan: Plan) -> Self {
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

        fn accepted(&self) -> usize {
            self.accepted.load(Ordering::SeqCst)
        }

        fn connection(&self) -> Connection {
            Connection::new(
                Client::open(self.url.as_str()).unwrap(),
                Duration::from_secs(2),
            )
        }
    }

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

    #[tokio::test]
    async fn recovers_after_a_rejected_setup_and_keeps_the_connection_on_command_errors() {
        let server = StandIn::start(Plan {
            refuse_auth: 1,
            refuse_select: 2,
            ..Plan::default()
        })
        .await;
        let store = RedisAffinityStore::new(&server.url, Duration::from_secs(2)).unwrap();
        let affinity_key = AffinityKey {
            scope: "scope".into(),
            tenant: "tenant".into(),
            policy: "headroom-v1".into(),
            model: "model".into(),
            session: "session".into(),
        };
        let read = || async { store.read(&affinity_key).await.map_err(|e| e.to_string()) };

        // One store recovers from a refused AUTH, then from a refused SELECT.
        let refused = read().await.unwrap_err();
        assert!(refused.contains("WRONGPASS"), "{refused}");
        let refused = read().await.unwrap_err();
        assert!(refused.contains("refused to switch database"), "{refused}");
        assert_eq!(read().await, Ok(None));
        assert_eq!(server.accepted(), 3);

        // A command error keeps the connection.
        server.fail_next.store(true, Ordering::SeqCst);
        assert!(matches!(
            store.read(&affinity_key).await,
            Err(AffinityError::InvalidRecord(_))
        ));
        assert_eq!(read().await, Ok(None));
        assert_eq!(server.accepted(), 3);
    }

    #[tokio::test]
    #[ignore = "requires a local Redis server (GLOBAL_ROUTER_TEST_REDIS_URL)"]
    async fn replicas_compare_exchange_and_repair_expired_bindings() {
        let url = std::env::var("GLOBAL_ROUTER_TEST_REDIS_URL").unwrap();
        let first = RedisAffinityStore::new(&url, Duration::from_secs(2)).unwrap();
        let second = RedisAffinityStore::new(&url, Duration::from_secs(2)).unwrap();
        let scope = uuid::Uuid::new_v4().to_string();
        let affinity_key = AffinityKey {
            scope: scope.into(),
            tenant: "tenant".into(),
            policy: "headroom-v1".into(),
            model: "model".into(),
            session: "session".into(),
        };
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let mut binding = AffinityBinding {
            pool: serde_json::from_str("\"pool\"").unwrap(),
            revision: "expired".into(),
            updated_at: now - 2,
            expires_at: now - 1,
        };
        assert_eq!(first.read(&affinity_key).await.unwrap(), None);
        let (a, b) = tokio::join!(
            first.compare_exchange(&affinity_key, &Expected::Absent, &binding),
            second.compare_exchange(&affinity_key, &Expected::Absent, &binding)
        );
        assert!(matches!(
            (a.unwrap(), b.unwrap()),
            (WriteOutcome::Applied, WriteOutcome::Conflict)
                | (WriteOutcome::Conflict, WriteOutcome::Applied)
        ));
        assert_eq!(
            second.read(&affinity_key).await.unwrap(),
            Some(binding.clone())
        );

        let other_tenant = AffinityKey {
            tenant: "another-tenant".into(),
            ..affinity_key.clone()
        };
        assert_eq!(second.read(&other_tenant).await.unwrap(), None);

        let expected = Expected::Revision(binding.revision.clone());
        binding.revision = "renewed".into();
        binding.updated_at = now;
        binding.expires_at = now + 60;
        assert_eq!(
            second
                .compare_exchange(&affinity_key, &expected, &binding)
                .await
                .unwrap(),
            WriteOutcome::Applied
        );
        assert_eq!(
            first
                .compare_exchange(&affinity_key, &expected, &binding)
                .await
                .unwrap(),
            WriteOutcome::Conflict
        );

        let redis_key = key(&affinity_key);
        let (_, mut connection) = second.connection.get().await.unwrap();
        let ttl: u64 = redis::cmd("TTL")
            .arg(&redis_key)
            .query_async(&mut connection)
            .await
            .unwrap();
        assert!((RETENTION_SECS..=RETENTION_SECS + 60).contains(&ttl));
        redis::cmd("SET")
            .arg(&redis_key)
            .arg("broken")
            .exec_async(&mut connection)
            .await
            .unwrap();
        assert!(matches!(
            first.read(&affinity_key).await,
            Err(AffinityError::InvalidRecord(_))
        ));
        assert_eq!(
            first
                .compare_exchange(&affinity_key, &Expected::Unreadable, &binding)
                .await
                .unwrap(),
            WriteOutcome::Applied
        );
        assert_eq!(second.read(&affinity_key).await.unwrap(), Some(binding));
        redis::cmd("DEL")
            .arg(&redis_key)
            .exec_async(&mut connection)
            .await
            .unwrap();
    }
}
