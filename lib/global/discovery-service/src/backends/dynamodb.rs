// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The DynamoDB backend: registrations in one table that every replica
//! shares, in one region or, through a Global Table, in several. Design:
//! `lib/global/discovery-service/docs/dynamodb-store.md`.
//!
//! Each pool is one item ([`keys`]) holding its registration, when it was
//! last renewed, and the lease its writer granted ([`codec`]). Which pools are
//! live, the view each replica keeps, and what watchers are told are the
//! polled store's ([`super::polled`]), which every shared table uses; this
//! module reads and writes the items. DynamoDB's TTL removes items nobody has
//! renewed for a week.
//!
//! With a Global Table, each item records the region of the table replica it
//! was written through, which is the region of the writing store's client.
//!
//! The store keeps pool registrations for every discovery mode. `router_store()`
//! shares this table and client with the separately partitioned router directory.

pub mod codec;
pub mod keys;
pub mod table;

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use crate::pool_discovery::{
    Directory, DiscoveryError, Lease, PoolListing, PoolRegistrar, PoolRegistration, Snapshot,
    WatchStream,
};
use anyhow::bail;
use async_trait::async_trait;
use aws_config::BehaviorVersion;
use aws_sdk_dynamodb::Client;
use aws_sdk_dynamodb::config::Region;
use aws_sdk_dynamodb::config::timeout::TimeoutConfig;
use aws_sdk_dynamodb::types::AttributeValue;
use dynamo_global_common::PoolKey;
use thiserror::Error;
use tokio_util::sync::CancellationToken;
use url::Url;

use super::clock::{Clock, SystemClock};
use super::polled::{PolledConfig, PolledPoolStore, PoolTable, Record, Stored};

/// How long the client waits to connect to DynamoDB.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
/// How long one try of a request may take. A table that stops answering
/// shows up as errors, not as requests that never end.
const ATTEMPT_TIMEOUT: Duration = Duration::from_secs(5);
/// How long a request may take with the SDK's retries.
const OPERATION_TIMEOUT: Duration = Duration::from_secs(15);

/// Where the table is, and how the store reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynamoDbConfig {
    pub table: String,
    /// The region of the table replica to use. `None` takes the SDK's
    /// (`AWS_REGION`, then the shared config).
    pub region: Option<String>,
    /// Another endpoint than the region's, for example dynamodb-local.
    pub endpoint: Option<Url>,
    /// How often a watch reads the table again. At least 10 ms.
    pub poll_interval: Duration,
    /// Clock skew between replicas that a lease allows.
    pub lease_skew: Duration,
    /// With a Global Table, how long past its lease and the skew a pool
    /// stays listed when its last registration was written through another
    /// region's replica: that region's later renewals may still be on their
    /// way. Lists are `Estimated` while such a pool is listed. Zero drops it
    /// when its lease lapses.
    pub replication_grace: Duration,
    /// Create the table in [`DynamoDbPoolStore::connect`] if it does not
    /// exist.
    pub ensure_table: bool,
}

impl DynamoDbConfig {
    /// `table`, with the service's defaults: a 2 s poll, 2 s of skew, 60 s
    /// of replication grace, and no table creation.
    pub fn new(table: impl Into<String>) -> Self {
        Self {
            table: table.into(),
            region: None,
            endpoint: None,
            poll_interval: Duration::from_secs(2),
            lease_skew: Duration::from_secs(2),
            replication_grace: Duration::from_secs(60),
            ensure_table: false,
        }
    }
}

/// Pool registrations in a DynamoDB table. Any number of stores, in any
/// number of processes and regions, may share it.
///
/// Any caller may register any pool: V1 assumes a trusted network, and
/// several PoolRelay replicas may register the same pool. The last write
/// wins, so they must send the same registration, lists in any order. The
/// store warns about a pool whose registration keeps switching between two
/// versions.
pub struct DynamoDbPoolStore {
    store: PolledPoolStore,
    table: Arc<DynamoDbTable>,
    config: DynamoDbConfig,
}

/// The table, as the polled store reads and writes it.
struct DynamoDbTable {
    client: Client,
    table: String,
    /// `DynamoDB table <table>`.
    name: String,
    /// The region of the table replica this store reads and writes, which it
    /// records in each registration. `None` if the client has none.
    region: Option<String>,
}

/// Why [`DynamoDbPoolStore::connect`] failed.
#[derive(Debug, Error)]
pub enum ConnectError {
    /// The configuration cannot work, as when it gives no AWS region. Trying
    /// again does not help.
    #[error(transparent)]
    Config(anyhow::Error),
    /// The table could not be checked or created: DynamoDB or STS did not
    /// answer, access was denied, or the table is missing or not usable.
    /// Trying again may help once that is fixed.
    #[error(transparent)]
    Table(anyhow::Error),
}

impl DynamoDbPoolStore {
    /// Builds the SDK client from the default chain plus `config`, optionally
    /// creates the table, checks it with DescribeTable, and checks that it
    /// may read and write it, so that a store that cannot is never served.
    pub async fn connect(lease: Lease, config: DynamoDbConfig) -> Result<Arc<Self>, ConnectError> {
        let client = client(&config).await.map_err(ConnectError::Config)?;
        if config.ensure_table {
            table::ensure_table(&client, &config.table)
                .await
                .map_err(ConnectError::Table)?;
        }
        table::describe(&client, &config.table, config.endpoint.as_ref())
            .await
            .map_err(ConnectError::Table)?;
        table::check_access(&client, &config.table)
            .await
            .map_err(ConnectError::Table)?;
        Ok(Self::with_client(
            lease,
            config,
            client,
            Arc::new(SystemClock),
        ))
    }

    /// For tests: a store over an existing client and clock. It neither
    /// creates nor checks the table. Its lists are `Estimated` until a lease
    /// has passed on `clock`.
    pub fn with_client(
        lease: Lease,
        config: DynamoDbConfig,
        client: Client,
        clock: Arc<dyn Clock>,
    ) -> Arc<Self> {
        let table = Arc::new(DynamoDbTable {
            region: client.config().region().map(ToString::to_string),
            name: format!("DynamoDB table {}", config.table),
            table: config.table.clone(),
            client,
        });
        let polled = PolledConfig {
            poll_interval: config.poll_interval,
            lease_skew: config.lease_skew,
            replication_grace: config.replication_grace,
        };
        Arc::new(Self {
            store: PolledPoolStore::new(lease, polled, table.clone(), clock),
            table,
            config,
        })
    }

    /// A router directory sharing this pool store's checked table and client.
    pub fn router_store(&self) -> super::routers::RouterStore {
        let config = DynamoDbConfig {
            region: self.table.region.clone(),
            endpoint: None,
            poll_interval: self.store.poll_interval(),
            ensure_table: false,
            ..self.config.clone()
        };
        super::routers::RouterStore::dynamodb(
            self.store.lease(),
            &config,
            self.table.client.clone(),
            self.store.clock(),
        )
    }
}

/// The SDK's default chain for credentials and region, with `config`'s
/// region and endpoint, and timeouts.
async fn client(config: &DynamoDbConfig) -> anyhow::Result<Client> {
    let timeouts = TimeoutConfig::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .operation_attempt_timeout(ATTEMPT_TIMEOUT)
        .operation_timeout(OPERATION_TIMEOUT)
        .build();
    let mut loader = aws_config::defaults(BehaviorVersion::latest()).timeout_config(timeouts);
    if let Some(region) = &config.region {
        loader = loader.region(Region::new(region.clone()));
    }
    let sdk = loader.load().await;
    if sdk.region().is_none() {
        bail!(
            "no AWS region for DynamoDB table {}: set --dynamodb-region or AWS_REGION",
            config.table
        );
    }
    let mut builder = aws_sdk_dynamodb::config::Builder::from(&sdk);
    if let Some(endpoint) = &config.endpoint {
        builder = builder.endpoint_url(endpoint.as_str().trim_end_matches('/'));
    }
    Ok(Client::from_conf(builder.build()))
}

impl DynamoDbTable {
    fn unavailable<E>(&self, doing: &str, error: E) -> DiscoveryError
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        DiscoveryError::Unavailable(
            anyhow::Error::new(error).context(format!("{doing} DynamoDB table {}", self.table)),
        )
    }
}

#[async_trait]
impl PoolTable for DynamoDbTable {
    fn name(&self) -> &str {
        &self.name
    }

    /// DynamoDB would refuse a sort key over its limit with a
    /// `ValidationException` on every heartbeat, which the PoolRelay would
    /// see as an outage.
    fn check(&self, key: &PoolKey) -> Result<(), DiscoveryError> {
        let sort_key = keys::sort_key(key);
        if sort_key.len() > keys::MAX_SORT_KEY_BYTES {
            return Err(DiscoveryError::Rejected(format!(
                "the pool key is {} bytes as a DynamoDB sort key, and DynamoDB allows at most {}",
                sort_key.len(),
                keys::MAX_SORT_KEY_BYTES
            )));
        }
        Ok(())
    }

    /// One `UpdateItem`, which keeps `created_at` without a read.
    async fn write(&self, record: &Record) -> Result<(), DiscoveryError> {
        let encoded = codec::Encoded::from(record);
        let update = codec::update(
            &encoded,
            record.renewed_at_ms,
            record.lease_s,
            self.region.as_deref(),
        );
        self.client
            .update_item()
            .table_name(&self.table)
            .key(keys::PK, AttributeValue::S(keys::POOLS.to_owned()))
            .key(keys::SK, AttributeValue::S(encoded.sort_key.clone()))
            .update_expression(update.expression)
            .set_expression_attribute_names(Some(update.names))
            .set_expression_attribute_values(Some(update.values))
            .send()
            .await
            .map_err(|error| self.unavailable("write to", error))?;
        Ok(())
    }

    /// Every pool's item, read page by page.
    ///
    /// The reads are strongly consistent, so a poll sees every write that
    /// this region's replica of the table took before the poll began. An
    /// eventually consistent read could return an item older than one this
    /// replica already has, and make watchers see the pool change back and
    /// forth. Other regions' writes still arrive by replication.
    async fn read(&self) -> Result<Vec<Stored>, DiscoveryError> {
        let mut stored = Vec::new();
        let mut start = None;
        loop {
            let page = self
                .client
                .query()
                .table_name(&self.table)
                .consistent_read(true)
                .key_condition_expression("#pk = :pk")
                .expression_attribute_names("#pk", keys::PK)
                .expression_attribute_values(":pk", AttributeValue::S(keys::POOLS.to_owned()))
                .set_exclusive_start_key(start)
                .send()
                .await
                .map_err(|error| self.unavailable("query", error))?;
            for item in page.items() {
                match codec::decode(item) {
                    Ok(item) => stored.push(item),
                    Err(error) => tracing::warn!(
                        table = %self.table,
                        error = %format!("{error:#}"),
                        "skipping a pool item that does not decode"
                    ),
                }
            }
            match page.last_evaluated_key {
                Some(last) if !last.is_empty() => start = Some(last),
                _ => return Ok(stored),
            }
        }
    }

    /// The client's region: reads and writes both go to its replica.
    fn read_region(&self) -> Option<String> {
        self.region.clone()
    }
}

impl fmt::Debug for DynamoDbPoolStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamoDbPoolStore")
            .field("table", &self.table.table)
            .field("lease", &self.store.lease())
            .field("poll_interval", &self.store.poll_interval())
            .field("lease_skew", &self.config.lease_skew)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PoolRegistrar for DynamoDbPoolStore {
    /// Stores the registration with this replica's time and lease; see
    /// [`PolledPoolStore`].
    async fn register(&self, registration: PoolRegistration) -> Result<Lease, DiscoveryError> {
        self.store.register(registration).await
    }
}

#[async_trait]
impl Directory<PoolListing, PoolKey> for DynamoDbPoolStore {
    /// The live pools, from this replica's view of the table, which a poll
    /// every [`DynamoDbConfig::poll_interval`] keeps current; see
    /// [`PolledPoolStore`].
    async fn list(&self) -> Result<Snapshot<PoolListing>, DiscoveryError> {
        self.store.list().await
    }

    /// Reads the table, then follows it by polling every
    /// [`DynamoDbConfig::poll_interval`]; see [`PolledPoolStore`].
    async fn list_and_watch(
        &self,
        cancel_token: Option<CancellationToken>,
    ) -> Result<WatchStream<PoolListing, PoolKey>, DiscoveryError> {
        self.store.list_and_watch(cancel_token).await
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;

    use aws_sdk_dynamodb::config::Credentials;
    use aws_sdk_dynamodb::config::retry::RetryConfig;
    use dynamo_global_common::PoolLocation;

    use super::*;
    use crate::backends::clock::ManualClock;

    fn registration(dgd: &str) -> PoolRegistration {
        PoolRegistration {
            key: PoolKey::new("west", "dynamo", dgd).unwrap(),
            location: PoolLocation {
                region: "us-west-2".to_owned(),
                availability_zone: None,
                datacenter: None,
            },
            model: "m1".to_owned(),
            capabilities: Vec::new(),
            frontends: Vec::new(),
            capacity: Vec::new(),
        }
    }

    /// A store whose client talks to a closed local port, with no retries.
    fn unreachable_store() -> Arc<DynamoDbPoolStore> {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let config = aws_sdk_dynamodb::Config::builder()
            .behavior_version(BehaviorVersion::latest())
            .region(Region::new("us-west-2"))
            .endpoint_url(format!("http://127.0.0.1:{port}"))
            .credentials_provider(Credentials::new("test", "test", None, None, "test"))
            .retry_config(RetryConfig::disabled())
            .build();
        DynamoDbPoolStore::with_client(
            Lease::new(5, 15).unwrap(),
            DynamoDbConfig::new("pools"),
            Client::from_conf(config),
            Arc::new(ManualClock::new(1_000)),
        )
    }

    /// DynamoDB refuses a sort key over 1,024 bytes on every write. The store
    /// says so before writing, so the PoolRelay learns why instead of seeing
    /// an outage.
    #[tokio::test]
    async fn a_pool_key_too_long_for_dynamodb_is_rejected() {
        let store = unreachable_store();
        // The sort key is `west#dynamo#` and the name.
        let longest = "d".repeat(keys::MAX_SORT_KEY_BYTES - "west#dynamo#".len());
        let Err(DiscoveryError::Unavailable(_)) = store.register(registration(&longest)).await
        else {
            panic!("a key at the limit should reach the table, which is down");
        };
        let longer = format!("{longest}d");
        let Err(DiscoveryError::Rejected(reason)) = store.register(registration(&longer)).await
        else {
            panic!("expected the key to be rejected");
        };
        assert!(reason.contains("1025 bytes"), "{reason}");
    }

    #[tokio::test]
    async fn an_unreachable_table_is_unavailable() {
        let store = unreachable_store();
        let Err(DiscoveryError::Unavailable(error)) = store.list().await else {
            panic!("expected the table to be unavailable");
        };
        assert!(
            format!("{error:#}").contains("query DynamoDB table pools"),
            "{error:#}"
        );
        let Err(DiscoveryError::Unavailable(error)) = store.register(registration("a")).await
        else {
            panic!("expected the table to be unavailable");
        };
        assert!(
            format!("{error:#}").contains("write to DynamoDB table pools"),
            "{error:#}"
        );
        assert!(store.list_and_watch(None).await.is_err());
        assert!(format!("{store:?}").contains("pools"));
    }
}
