// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared registration directories using Redis hash field leases (Redis 7.4+).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use anyhow::Context;
use async_trait::async_trait;
use dynamo_global_common::{PoolKey, RouterRegistration, RouterReplica, RouterReplicaId};
use dynamo_global_redis::Connection;
use redis::{Client, RedisResult, Script};
use serde::de::DeserializeOwned;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::pool_discovery::{
    Completeness, Directory, DiscoveryError, Lease, PoolListing, PoolRegistrar, PoolRegistration,
    RouterRegistrar, Snapshot, WatchEvent, WatchStream,
};

use super::clock::millis;
use super::memory::{listing, sorted};

const IO_TIMEOUT: Duration = Duration::from_secs(3);
const ROUTER_ID_RETENTION: Duration = Duration::from_secs(7 * 24 * 60 * 60);

const WRITE: &str = r#"
local field = ARGV[1]
local function can_write(key, payload, ttl)
    return redis.acl_check_cmd('HSET', key, field, payload)
        and redis.acl_check_cmd('HPEXPIRE', key, ttl, 'FIELDS', 1, field)
end
local function write(key, payload, ttl)
    redis.call('HSET', key, field, payload)
    redis.call('HPEXPIRE', key, ttl, 'FIELDS', 1, field)
end
if #KEYS == 2 then
    local endpoint = redis.call('HGET', KEYS[2], field)
    if endpoint and endpoint ~= ARGV[4] then return 0 end
end
-- Redis does not roll back a failed script. Check both keys and commands
-- before HSET resets an existing field's expiry.
if not can_write(KEYS[1], ARGV[2], ARGV[3])
    or (#KEYS == 2 and not can_write(KEYS[2], ARGV[4], ARGV[5])) then
    return redis.error_reply('NOPERM cannot write leased registration')
end
write(KEYS[1], ARGV[2], ARGV[3])
if #KEYS == 2 then
    write(KEYS[2], ARGV[4], ARGV[5])
end
return 1
"#;

const READ: &str = r#"
local entries = redis.call('HGETALL', KEYS[1])
local rows = {}
-- Also checks for hash-field expiry support when the hash is empty.
if #entries == 0 then redis.call('HPTTL', KEYS[1], 'FIELDS', 1, '') end
for i = 1, #entries, 2 do
    local ttl = redis.call('HPTTL', KEYS[1], 'FIELDS', 1, entries[i])[1]
    if ttl > 0 then
        rows[#rows + 1] = {entries[i], entries[i + 1], ttl}
    end
end
return rows
"#;

pub struct RedisRegistrationStore {
    pools: Arc<Registry>,
    routers: Arc<Registry>,
    router_endpoints: String,
}

impl RedisRegistrationStore {
    pub fn new(
        url: &str,
        namespace: &str,
        lease: Lease,
        poll_interval: Duration,
    ) -> anyhow::Result<Self> {
        let invalid_url = || anyhow::anyhow!("expected a valid redis:// or rediss:// URL");
        anyhow::ensure!(
            url.starts_with("redis://") || url.starts_with("rediss://"),
            invalid_url()
        );
        // Redis uses rustls's process default, which is ambiguous when both
        // ring and aws-lc-rs are compiled in.
        if url.starts_with("rediss://") {
            let _ = rustls::crypto::ring::default_provider().install_default();
        }
        let client = Client::open(url).map_err(|_| invalid_url())?;
        anyhow::ensure!(
            !namespace.trim().is_empty(),
            "Redis namespace must be nonempty"
        );
        let connection = Arc::new(Connection::new(client, IO_TIMEOUT));
        let namespace = blake3::hash(namespace.as_bytes()).to_hex();
        let prefix = format!("dynamo:discovery:v1:{{{namespace}}}");
        Ok(Self {
            pools: Arc::new(Registry::new(
                connection.clone(),
                format!("{prefix}:pools"),
                lease,
                poll_interval,
            )),
            routers: Arc::new(Registry::new(
                connection,
                format!("{prefix}:routers"),
                lease,
                poll_interval,
            )),
            router_endpoints: format!("{prefix}:router-endpoints"),
        })
    }
}

struct Registry {
    connection: Arc<Connection>,
    key: String,
    lease: Lease,
    poll_interval: Duration,
    completeness: Mutex<CompletenessState>,
    write: Script,
    read: Script,
}

struct CompletenessState {
    complete_at: Instant,
    failed: bool,
}

type Leased<T> = BTreeMap<String, (T, Instant)>;

impl Registry {
    fn new(
        connection: Arc<Connection>,
        key: String,
        lease: Lease,
        poll_interval: Duration,
    ) -> Self {
        Self {
            connection,
            key,
            lease,
            poll_interval,
            completeness: Mutex::new(CompletenessState {
                complete_at: Instant::now() + lease.duration(),
                failed: false,
            }),
            write: Script::new(WRITE),
            read: Script::new(READ),
        }
    }

    async fn write(
        &self,
        field: &str,
        payload: Vec<u8>,
        endpoint: Option<(&str, &str)>,
    ) -> Result<Lease, DiscoveryError> {
        let mut write = self.write.prepare_invoke();
        write
            .key(&self.key)
            .arg(field)
            .arg(payload)
            .arg(millis(self.lease.duration()));
        if let Some((key, url)) = endpoint {
            write.key(key).arg(url).arg(millis(ROUTER_ID_RETENTION));
        }
        let result = async {
            let (generation, mut connection) = self.connection.get().await?;
            let result = write.invoke_async::<bool>(&mut connection).await;
            self.connection.check(generation, result)
        }
        .await;
        match result {
            Ok(true) => Ok(self.lease),
            Ok(false) => Err(DiscoveryError::Rejected(
                "replica ID already belongs to another endpoint; use a new incarnation ID".into(),
            )),
            Err(error) => {
                self.mark_failed();
                Err(DiscoveryError::Unavailable(
                    anyhow::Error::new(error).context("writing Redis registration"),
                ))
            }
        }
    }

    fn mark_failed(&self) {
        self.completeness
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .failed = true;
    }

    async fn observations<R, T>(
        &self,
        convert: fn(R) -> T,
    ) -> Result<(Leased<T>, Completeness), DiscoveryError>
    where
        R: DeserializeOwned,
    {
        let started = Instant::now();
        let result: RedisResult<Vec<(String, Vec<u8>, u64)>> = async {
            let (generation, mut connection) = self.connection.get().await?;
            let result = self.read.key(&self.key).invoke_async(&mut connection).await;
            self.connection.check(generation, result)
        }
        .await;
        let rows = result
            .context("reading Redis registrations")
            .and_then(|rows| {
                rows.into_iter()
                    .map(|(field, payload, ttl)| {
                        let registration = serde_json::from_slice(&payload)
                            .context("decoding Redis registration")?;
                        Ok((
                            field,
                            (convert(registration), started + Duration::from_millis(ttl)),
                        ))
                    })
                    .collect::<anyhow::Result<Leased<T>>>()
            })
            .map_err(|error| {
                self.mark_failed();
                DiscoveryError::Unavailable(error)
            })?;
        let mut state = self
            .completeness
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if state.failed {
            state.failed = false;
            state.complete_at = Instant::now() + self.lease.duration();
        }
        let completeness = if started >= state.complete_at {
            Completeness::Exact
        } else {
            Completeness::Estimated
        };
        Ok((rows, completeness))
    }

    async fn list<R, T>(&self, convert: fn(R) -> T) -> Result<Snapshot<T>, DiscoveryError>
    where
        R: DeserializeOwned,
    {
        let (rows, completeness) = self.observations(convert).await?;
        Ok(Snapshot {
            items: rows.into_values().map(|(item, _)| item).collect(),
            completeness,
        })
    }

    async fn watch<R, T, K>(
        self: Arc<Self>,
        convert: fn(R) -> T,
        key: fn(&T) -> K,
        cancel: CancellationToken,
    ) -> Result<WatchStream<T, K>, DiscoveryError>
    where
        R: DeserializeOwned + Send + 'static,
        T: Clone + PartialEq + Send + Sync + 'static,
        K: Send + 'static,
    {
        let (mut previous, mut completeness) = self.observations(convert).await?;
        Ok(Box::pin(async_stream::stream! {
            for (item, _) in previous.values() {
                yield Ok(WatchEvent::Upserted(item.clone()));
            }
            yield Ok(WatchEvent::Resync(snapshot(&previous, completeness)));
            while cancel.run_until_cancelled(tokio::time::sleep(self.poll_interval)).await.is_some() {
                let Some(result) = cancel.run_until_cancelled(self.observations(convert)).await else {
                    break;
                };
                let (current, current_completeness) = match result {
                    Ok(current) => current,
                    Err(error) => {
                        yield Err(error);
                        // Keep the last known registrations only for their remaining leases.
                        let now = Instant::now();
                        let live = previous.iter().filter(|(_, (_, expires))| *expires > now)
                            .map(|(field, value)| (field.clone(), value.clone()))
                            .collect();
                        (live, Completeness::Estimated)
                    }
                };
                for event in changes(&previous, &current, completeness, current_completeness, key) {
                    yield Ok(event);
                }
                previous = current;
                completeness = current_completeness;
            }
        }))
    }
}

fn changes<T: Clone + PartialEq, K>(
    previous: &Leased<T>,
    current: &Leased<T>,
    completeness: Completeness,
    current_completeness: Completeness,
    key: fn(&T) -> K,
) -> Vec<WatchEvent<T, K>> {
    // A Resync replaces all earlier state. Sent alone, it keeps a reader from
    // seeing a complete list with a removal applied before the completeness changes.
    if current_completeness != completeness {
        return vec![WatchEvent::Resync(snapshot(current, current_completeness))];
    }
    let mut events = Vec::new();
    for (field, (item, _)) in previous {
        if !current.contains_key(field) {
            events.push(WatchEvent::Removed(key(item)));
        }
    }
    for (field, (item, _)) in current {
        if previous.get(field).is_none_or(|(prior, _)| prior != item) {
            events.push(WatchEvent::Upserted(item.clone()));
        }
    }
    events
}

fn snapshot<T: Clone>(rows: &Leased<T>, completeness: Completeness) -> Snapshot<T> {
    Snapshot {
        items: rows.values().map(|(item, _)| item.clone()).collect(),
        completeness,
    }
}

fn pool(registration: PoolRegistration) -> PoolListing {
    listing(&registration)
}

fn router(registration: RouterRegistration) -> RouterReplica {
    RouterReplica {
        replica: RouterReplicaId(registration.replica),
        url: registration.url,
    }
}

#[async_trait]
impl PoolRegistrar for RedisRegistrationStore {
    async fn register(&self, registration: PoolRegistration) -> Result<Lease, DiscoveryError> {
        let registration = sorted(registration);
        let field = serde_json::to_string(&registration.key)
            .context("encoding Redis pool key")
            .map_err(DiscoveryError::Unavailable)?;
        let payload = serde_json::to_vec(&registration)
            .context("encoding Redis pool registration")
            .map_err(DiscoveryError::Unavailable)?;
        self.pools.write(&field, payload, None).await
    }
}

#[async_trait]
impl RouterRegistrar for RedisRegistrationStore {
    async fn register_router(
        &self,
        registration: RouterRegistration,
    ) -> Result<Lease, DiscoveryError> {
        registration
            .validate()
            .map_err(|error| DiscoveryError::Rejected(error.to_string()))?;
        let payload = serde_json::to_vec(&registration)
            .context("encoding Redis router registration")
            .map_err(DiscoveryError::Unavailable)?;
        self.routers
            .write(
                &registration.replica,
                payload,
                Some((&self.router_endpoints, registration.url.as_str())),
            )
            .await
    }
}

#[async_trait]
impl Directory<PoolListing, PoolKey> for RedisRegistrationStore {
    async fn list(&self) -> Result<Snapshot<PoolListing>, DiscoveryError> {
        self.pools.list(pool).await
    }

    async fn list_and_watch(
        &self,
        cancel: Option<CancellationToken>,
    ) -> Result<WatchStream<PoolListing, PoolKey>, DiscoveryError> {
        self.pools
            .clone()
            .watch(pool, |item| item.key.clone(), cancel.unwrap_or_default())
            .await
    }
}

#[async_trait]
impl Directory<RouterReplica, RouterReplicaId> for RedisRegistrationStore {
    async fn list(&self) -> Result<Snapshot<RouterReplica>, DiscoveryError> {
        self.routers.list(router).await
    }

    async fn list_and_watch(
        &self,
        cancel: Option<CancellationToken>,
    ) -> Result<WatchStream<RouterReplica, RouterReplicaId>, DiscoveryError> {
        self.routers
            .clone()
            .watch(
                router,
                |item| item.replica.clone(),
                cancel.unwrap_or_default(),
            )
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use dynamo_global_common::PoolLocation;
    use dynamo_global_redis::testing::{Plan, StandIn};
    use futures::StreamExt;

    use super::*;

    #[test]
    fn a_completeness_change_sends_only_the_resync() {
        let now = Instant::now();
        let previous: Leased<u32> =
            BTreeMap::from([("gone".into(), (1, now)), ("kept".into(), (2, now))]);
        let current: Leased<u32> = BTreeMap::from([("kept".into(), (2, now))]);

        let events = changes(
            &previous,
            &current,
            Completeness::Exact,
            Completeness::Estimated,
            |item| *item,
        );
        assert!(
            matches!(events.as_slice(), [WatchEvent::Resync(snapshot)]
                if snapshot.items == [2] && snapshot.completeness == Completeness::Estimated),
            "{events:?}"
        );
        let events = changes(
            &previous,
            &current,
            Completeness::Estimated,
            Completeness::Estimated,
            |item| *item,
        );
        assert!(
            matches!(events.as_slice(), [WatchEvent::Removed(1)]),
            "{events:?}"
        );
    }

    #[tokio::test]
    async fn recovers_after_a_rejected_setup_and_keeps_the_connection_on_command_errors() {
        let server = StandIn::start(Plan {
            refuse_auth: 1,
            refuse_select: 2,
            ..Plan::default()
        })
        .await;
        let store = RedisRegistrationStore::new(
            &server.url,
            "namespace",
            Lease::new(30, 60).unwrap(),
            Duration::from_millis(20),
        )
        .unwrap();
        let pools: &dyn Directory<PoolListing, PoolKey> = &store;
        let routers: &dyn Directory<RouterReplica, RouterReplicaId> = &store;

        // One store recovers from a refused AUTH, then from a refused SELECT.
        let refused = format!("{:?}", pools.list().await.err());
        assert!(refused.contains("WRONGPASS"), "{refused}");
        let refused = format!("{:?}", routers.list().await.err());
        assert!(refused.contains("refused to switch database"), "{refused}");
        assert!(pools.list().await.is_ok());
        assert!(routers.list().await.is_ok());
        assert_eq!(server.accepted(), 3);

        // A command error keeps the connection.
        server.fail_next.store(true, Ordering::SeqCst);
        assert!(pools.list().await.is_err());
        assert!(pools.list().await.is_ok());
        assert_eq!(server.accepted(), 3);
    }

    #[tokio::test]
    #[ignore = "requires a local Redis 7.4+ server (GLOBAL_ROUTER_TEST_REDIS_URL)"]
    async fn replicas_share_registrations_watches_and_router_endpoint_fencing() {
        let url = std::env::var("GLOBAL_ROUTER_TEST_REDIS_URL").unwrap();
        let namespace = uuid::Uuid::new_v4().to_string();
        let lease = Lease::new(30, 60).unwrap();
        let a = RedisRegistrationStore::new(&url, &namespace, lease, Duration::from_millis(20))
            .unwrap();
        let b = RedisRegistrationStore::new(&url, &namespace, lease, Duration::from_millis(20))
            .unwrap();
        let isolated = RedisRegistrationStore::new(
            &url,
            &format!("{namespace}-isolated"),
            lease,
            Duration::from_millis(20),
        )
        .unwrap();

        let pool_directory: &dyn Directory<PoolListing, PoolKey> = &b;
        let cancel = CancellationToken::new();
        let mut watch = pool_directory
            .list_and_watch(Some(cancel.clone()))
            .await
            .unwrap();
        assert!(
            matches!(watch.next().await, Some(Ok(WatchEvent::Resync(snapshot))) if snapshot.items.is_empty())
        );

        let registration = PoolRegistration {
            key: PoolKey::new("west", "dynamo", "mocker").unwrap(),
            location: PoolLocation {
                region: "us-west-2".into(),
                availability_zone: None,
                datacenter: None,
            },
            model: "model".into(),
            capabilities: vec!["prefill".into(), "decode".into()],
            frontends: vec![],
            capacity: vec![],
        };
        assert_eq!(a.register(registration.clone()).await.unwrap(), lease);
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(1), watch.next()).await.unwrap(),
            Some(Ok(WatchEvent::Upserted(pool))) if pool.capabilities == ["decode", "prefill"]
        ));
        assert!(
            (&isolated as &dyn Directory<PoolListing, PoolKey>)
                .list()
                .await
                .unwrap()
                .items
                .is_empty()
        );

        let router = RouterRegistration {
            replica: "west/router-1".into(),
            url: "http://router:50051".parse().unwrap(),
        };
        assert_eq!(a.register_router(router.clone()).await.unwrap(), lease);
        let router_directory: &dyn Directory<RouterReplica, RouterReplicaId> = &b;
        assert_eq!(
            router_directory.list().await.unwrap().items,
            vec![super::router(router.clone())]
        );
        let conflicting = RouterRegistration {
            url: "http://other:50051".parse().unwrap(),
            ..router
        };
        assert!(matches!(
            b.register_router(conflicting.clone()).await,
            Err(DiscoveryError::Rejected(_))
        ));

        assert_eq!(a.register(registration.clone()).await.unwrap(), lease);
        // Leases end through Redis, so no assertion depends on sleep timing.
        let (_, mut redis) = a.pools.connection.get().await.unwrap();
        let expire = |key: &str, field: &str| {
            let mut cmd = redis::cmd("HPEXPIRE");
            cmd.arg(key).arg(0).arg("FIELDS").arg(1).arg(field);
            cmd
        };
        expire(&a.routers.key, &conflicting.replica)
            .exec_async(&mut redis)
            .await
            .unwrap();
        assert!(router_directory.list().await.unwrap().items.is_empty());
        assert!(matches!(
            b.register_router(conflicting).await,
            Err(DiscoveryError::Rejected(_))
        ));
        assert_eq!(pool_directory.list().await.unwrap().items.len(), 1);

        expire(
            &a.pools.key,
            &serde_json::to_string(&registration.key).unwrap(),
        )
        .exec_async(&mut redis)
        .await
        .unwrap();
        let removed = tokio::time::timeout(Duration::from_secs(3), async {
            while let Some(event) = watch.next().await {
                if let WatchEvent::Removed(key) = event.unwrap() {
                    return key;
                }
            }
            panic!("watch ended before the lease expired");
        })
        .await
        .unwrap();
        assert_eq!(removed, registration.key);
        assert!(pool_directory.list().await.unwrap().items.is_empty());
        cancel.cancel();
        assert!(watch.next().await.is_none());
    }
}
