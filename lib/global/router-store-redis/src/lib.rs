// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Redis persistence for Global Router session affinity.

use std::time::Duration;

use async_trait::async_trait;
use dynamo_global_common::PoolId;
use dynamo_global_redis::Connection;
use dynamo_global_router::affinity::{
    AffinityBinding, AffinityError, AffinityKey, AffinityStore, Expected, WriteOutcome,
};
use redis::{Client, RedisError, Script};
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
    use std::sync::atomic::Ordering;
    use std::time::{SystemTime, UNIX_EPOCH};

    use dynamo_global_redis::testing::{Plan, StandIn};

    use super::*;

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
