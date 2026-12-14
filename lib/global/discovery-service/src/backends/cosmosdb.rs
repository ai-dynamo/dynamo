// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Azure Cosmos DB for NoSQL backend: registrations in one container
//! that every replica shares, in one region or across the account's
//! regions. Design: `lib/global/discovery-service/docs/cosmosdb-store.md`.
//!
//! Each pool is one item ([`item`]) in a single logical partition, so a
//! poll is one single-partition query. Which pools are live, the view each
//! replica keeps, and what watchers are told are the polled store's
//! ([`super::polled`]), as for DynamoDB; this module reads and writes the
//! items, and keeps router replicas in a second partition of the same
//! container.
//!
//! Each item records the region its write went to, and each replica knows
//! the region its reads come from, both as Cosmos DB reports them for the
//! last request. A pool written to another region than the one a replica
//! reads stays listed for the replication grace past its lease: with one
//! write region, that is every pool for a replica reading another region's
//! replica; with several write regions, it is the pools written elsewhere.

pub(crate) mod item;

use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use async_trait::async_trait;
use azure_core::credentials::TokenCredential;
use azure_core::http::Etag;
use azure_data_cosmos::clients::ContainerClient;
use azure_data_cosmos::feed::FeedScope;
use azure_data_cosmos::models::TimeToLive;
use azure_data_cosmos::options::{
    EndToEndOperationLatencyPolicy, ItemReadOptions, ItemWriteOptions, OperationOptions,
    Precondition, QueryOptions, ReadConsistencyStrategy, Region,
};
use azure_data_cosmos::{AccountReference, CosmosClient, CosmosError, Query, RoutingStrategy};
use dynamo_global_common::PoolKey;
use futures::TryStreamExt;
use serde_json::Value;
use tokio_util::sync::CancellationToken;
use url::Url;

use super::clock::{Clock, SystemClock};
pub use super::dynamodb::ConnectError;
use super::polled::{PolledConfig, PolledPoolStore, PoolTable, Record, Stored};
use crate::pool_discovery::{
    Directory, DiscoveryError, Lease, PoolListing, PoolRegistrar, PoolRegistration, Snapshot,
    WatchStream,
};

/// How long a request may take with the SDK's retries. A container that
/// stops answering shows up as errors, not as requests that never end.
const OPERATION_TIMEOUT: Duration = Duration::from_secs(15);

/// An item that no pool can have, which the startup check replaces to learn
/// whether the store may write, without writing anything.
const ACCESS_CHECK_ID: &str = "access-check";
/// An ETag that no item has.
const NO_ITEM_ETAG: &str = "\"00000000-0000-0000-0000-000000000000\"";

/// How the service authenticates to Cosmos DB, through Microsoft Entra ID.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CosmosCredential {
    /// AKS workload identity, from `AZURE_CLIENT_ID`, `AZURE_TENANT_ID` and
    /// `AZURE_FEDERATED_TOKEN_FILE`.
    #[default]
    WorkloadIdentity,
    /// The host's managed identity: the user-assigned one whose client ID is
    /// `AZURE_CLIENT_ID` if set, otherwise the host's only identity.
    ManagedIdentity,
    /// The Azure CLI or Azure Developer CLI login, for development.
    DeveloperTools,
}

/// Where the container is, and how the store reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CosmosDbConfig {
    /// The account endpoint, as `https://<account>.documents.azure.com:443/`.
    pub endpoint: Url,
    pub database: String,
    pub container: String,
    /// The Azure region this replica runs in, as `eastus`. Requests go to the
    /// account's nearest region first.
    pub region: String,
    pub credential: CosmosCredential,
    /// How often a watch reads the container again. At least 10 ms.
    pub poll_interval: Duration,
    /// Clock skew between replicas that a lease allows.
    pub lease_skew: Duration,
    /// How long past its lease and the skew a pool stays listed when it was
    /// written to another region than the one this replica reads, since
    /// later renewals may still be replicating. Lists are `Estimated`
    /// meanwhile. Zero drops it when its lease lapses.
    pub replication_grace: Duration,
    /// Prepended to the partition key values, so that tests can share a
    /// container. Empty for the service.
    pub partition_prefix: String,
}

impl CosmosDbConfig {
    /// The container, with the service's defaults: workload identity, a 2 s
    /// poll, 2 s of skew and 60 s of replication grace.
    pub fn new(
        endpoint: Url,
        database: impl Into<String>,
        container: impl Into<String>,
        region: impl Into<String>,
    ) -> Self {
        Self {
            endpoint,
            database: database.into(),
            container: container.into(),
            region: region.into(),
            credential: CosmosCredential::default(),
            poll_interval: Duration::from_secs(2),
            lease_skew: Duration::from_secs(2),
            replication_grace: Duration::from_secs(60),
            partition_prefix: String::new(),
        }
    }
}

/// Pool registrations in a Cosmos DB container. Any number of stores, in any
/// number of processes and regions, may share it.
///
/// Any caller may register any pool: V1 assumes a trusted network, and
/// several PoolRelay replicas may register the same pool. The last write
/// wins, so they must send the same registration, lists in any order.
pub struct CosmosDbPoolStore {
    store: PolledPoolStore,
    container: Arc<Container>,
    config: CosmosDbConfig,
}

/// The container, as the pool and router stores share it, with the regions
/// Cosmos DB last served this store's writes and reads from.
pub(crate) struct Container {
    client: ContainerClient,
    /// `Cosmos DB container <database>/<container>`.
    name: String,
    /// The partition key value of pool items.
    pools: String,
    /// The partition key value of router items.
    routers: String,
    write_region: Mutex<Option<String>>,
    read_region: Mutex<Option<String>>,
}

impl CosmosDbPoolStore {
    /// Builds the client and credential from `config`, then checks the
    /// container as [`Self::connect_with_credential`] does.
    pub async fn connect(lease: Lease, config: CosmosDbConfig) -> Result<Arc<Self>, ConnectError> {
        let credential = credential(config.credential).map_err(ConnectError::Config)?;
        Self::connect_with_credential(lease, config, credential).await
    }

    /// Connects with `credential`, checks that the container exists with
    /// partition key path `/pk`, and that the store may read and write it,
    /// so that a store that cannot is never served.
    pub async fn connect_with_credential(
        lease: Lease,
        config: CosmosDbConfig,
        credential: Arc<dyn TokenCredential>,
    ) -> Result<Arc<Self>, ConnectError> {
        let client = container_client(&config, credential)
            .await
            .map_err(ConnectError::Table)?;
        let store = Self::with_container(lease, config, client, Arc::new(SystemClock));
        store.container.check().await.map_err(ConnectError::Table)?;
        Ok(store)
    }

    /// For tests: a store over an existing container client and clock. It
    /// does not check the container. Its lists are `Estimated` until a lease
    /// has passed on `clock`.
    pub fn with_container(
        lease: Lease,
        config: CosmosDbConfig,
        client: ContainerClient,
        clock: Arc<dyn Clock>,
    ) -> Arc<Self> {
        let container = Arc::new(Container {
            client,
            name: format!(
                "Cosmos DB container {}/{}",
                config.database, config.container
            ),
            pools: format!("{}{}", config.partition_prefix, item::POOLS),
            routers: format!("{}{}", config.partition_prefix, item::ROUTERS),
            write_region: Mutex::new(None),
            read_region: Mutex::new(None),
        });
        let polled = PolledConfig {
            poll_interval: config.poll_interval,
            lease_skew: config.lease_skew,
            replication_grace: config.replication_grace,
        };
        let table = Arc::new(Pools(Arc::clone(&container)));
        Arc::new(Self {
            store: PolledPoolStore::new(lease, polled, table, clock),
            container,
            config,
        })
    }

    /// A router directory in this store's container, in its own partition.
    pub fn router_store(&self) -> super::routers::RouterStore {
        super::routers::RouterStore::cosmosdb(
            self.store.lease(),
            Arc::clone(&self.container),
            self.store.clock(),
            self.config.lease_skew,
            self.config.replication_grace,
            self.store.poll_interval(),
        )
    }
}

/// The credential `kind` names.
fn credential(kind: CosmosCredential) -> anyhow::Result<Arc<dyn TokenCredential>> {
    use azure_identity::{
        DeveloperToolsCredential, ManagedIdentityCredential, ManagedIdentityCredentialOptions,
        UserAssignedId, WorkloadIdentityCredential,
    };
    let credential: Arc<dyn TokenCredential> = match kind {
        CosmosCredential::WorkloadIdentity => WorkloadIdentityCredential::new(None)
            .context("set up the workload identity credential")?,
        CosmosCredential::ManagedIdentity => {
            // The SDK takes a user-assigned identity only through its
            // options; AZURE_CLIENT_ID is the usual way to name one.
            let user_assigned_id = std::env::var("AZURE_CLIENT_ID")
                .ok()
                .filter(|id| !id.is_empty())
                .map(UserAssignedId::ClientId);
            ManagedIdentityCredential::new(Some(ManagedIdentityCredentialOptions {
                user_assigned_id,
                ..Default::default()
            }))
            .context("set up the managed identity credential")?
        }
        CosmosCredential::DeveloperTools => {
            DeveloperToolsCredential::new(None).context("set up the developer tools credential")?
        }
    };
    Ok(credential)
}

/// A client for the container, which it opens, so that a missing database or
/// container fails here.
async fn container_client(
    config: &CosmosDbConfig,
    credential: Arc<dyn TokenCredential>,
) -> anyhow::Result<ContainerClient> {
    let mut operation = OperationOptions::default();
    operation.end_to_end_latency_policy =
        Some(EndToEndOperationLatencyPolicy::new(OPERATION_TIMEOUT));
    let client = CosmosClient::builder()
        .with_default_operation_options(operation)
        .build(
            AccountReference::with_credential(config.endpoint.clone().into(), credential),
            RoutingStrategy::ProximityTo(Region::new(config.region.clone())),
        )
        .await
        .with_context(|| format!("connect to the Cosmos DB account {}", config.endpoint))?;
    client
        .database_client(config.database.clone())
        .container_client(config.container.clone(), None)
        .await
        .with_context(|| {
            format!(
                "open Cosmos DB container {}/{}",
                config.database, config.container
            )
        })
}

impl Container {
    /// The region Cosmos DB served this store's last write from, which it
    /// records in the items it writes.
    pub(crate) fn write_region(&self) -> Option<String> {
        lock(&self.write_region).clone()
    }

    /// The region Cosmos DB served this store's last read from.
    pub(crate) fn read_region(&self) -> Option<String> {
        lock(&self.read_region).clone()
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn routers(&self) -> &str {
        &self.routers
    }

    /// The last region a request reached is the one that served it.
    fn learn(slot: &Mutex<Option<String>>, regions: Vec<Region>) {
        if let Some(region) = regions.last() {
            *lock(slot) = Some(region.as_str().to_owned());
        }
    }

    fn learn_write(&self, regions: Vec<Region>) {
        Self::learn(&self.write_region, regions);
    }

    fn learn_read(&self, regions: Vec<Region>) {
        Self::learn(&self.read_region, regions);
    }

    pub(crate) fn unavailable(&self, doing: &str, error: CosmosError) -> DiscoveryError {
        DiscoveryError::Unavailable(
            anyhow::Error::new(error).context(format!("{doing} {}", self.name)),
        )
    }

    /// Reads see the latest write committed in the region they reach, not
    /// only what this client has seen: a poll that returned an older item
    /// than this replica already has would make watchers see the pool change
    /// back and forth.
    fn consistent() -> OperationOptions {
        let mut operation = OperationOptions::default();
        operation.read_consistency_strategy = Some(ReadConsistencyStrategy::LatestCommitted);
        operation
    }

    /// Every item in `partition`, page by page.
    pub(crate) async fn query(&self, partition: &str) -> Result<Vec<Value>, CosmosError> {
        let mut options = QueryOptions::default();
        options.operation = Self::consistent();
        let mut pages = self
            .client
            .query_items::<Value>(
                Query::from("SELECT * FROM c"),
                FeedScope::partition(partition.to_owned()),
                Some(options),
            )
            .await?
            .into_pages();
        let mut items = Vec::new();
        while let Some(page) = pages.try_next().await? {
            self.learn_read(page.diagnostics().regions_contacted());
            items.extend(page.into_items());
        }
        Ok(items)
    }

    /// The item and its ETag, or `None` if there is none.
    pub(crate) async fn read_item(
        &self,
        partition: &str,
        id: &str,
    ) -> Result<Option<(Value, Precondition)>, CosmosError> {
        let options = ItemReadOptions::default().with_operation_options(Self::consistent());
        match self
            .client
            .read_item(partition.to_owned(), id, Some(options))
            .await
        {
            Ok(response) => {
                self.learn_read(response.diagnostics().regions_contacted());
                // Cosmos DB sends an ETag with every item. Without one, the
                // replace that follows fails its precondition, as after a
                // concurrent write.
                let etag = response
                    .headers()
                    .etag()
                    .cloned()
                    .unwrap_or_else(|| Etag::from(NO_ITEM_ETAG));
                let item = response.into_model::<Value>()?;
                Ok(Some((item, Precondition::IfMatch(etag))))
            }
            Err(error) if error.status().is_not_found() => Ok(None),
            Err(error) => Err(error),
        }
    }

    pub(crate) async fn upsert(&self, partition: &str, item: &Value) -> Result<(), CosmosError> {
        let id = item_id(item);
        let response = self
            .client
            .upsert_item(partition.to_owned(), &id, item, None)
            .await?;
        self.learn_write(response.diagnostics().regions_contacted());
        Ok(())
    }

    pub(crate) async fn create(&self, partition: &str, item: &Value) -> Result<(), CosmosError> {
        let id = item_id(item);
        let response = self
            .client
            .create_item(partition.to_owned(), &id, item, None)
            .await?;
        self.learn_write(response.diagnostics().regions_contacted());
        Ok(())
    }

    /// Replaces the item if it still has the ETag in `precondition`.
    pub(crate) async fn replace(
        &self,
        partition: &str,
        item: &Value,
        precondition: Precondition,
    ) -> Result<(), CosmosError> {
        let id = item_id(item);
        let options = ItemWriteOptions::default().with_precondition(precondition);
        let response = self
            .client
            .replace_item(partition.to_owned(), &id, item, Some(options))
            .await?;
        self.learn_write(response.diagnostics().regions_contacted());
        Ok(())
    }

    /// Checks the container's partition key and TTL, that the store may read
    /// it, and that it may write it: a replace of an item that does not
    /// exist answers 404 only to a caller allowed to write, and 403
    /// otherwise, and writes nothing. Both calls also teach the store the
    /// regions it reads and writes.
    async fn check(&self) -> anyhow::Result<()> {
        let properties = self
            .client
            .read(None)
            .await
            .with_context(|| format!("read the properties of {}", self.name))?
            .into_model()
            .with_context(|| format!("read the properties of {}", self.name))?;
        let paths = properties.partition_key.paths();
        if paths.len() != 1 || paths[0] != item::PARTITION_KEY_PATH {
            bail!(
                "{} has partition key {paths:?}; it needs {}",
                self.name,
                item::PARTITION_KEY_PATH
            );
        }
        if properties.default_ttl == TimeToLive::Forever {
            tracing::warn!(
                container = self.name,
                "TTL is off on this container, so pools nobody registers any more are never \
                 deleted; turn it on with a default of -1 (`--ttl -1` to `az cosmosdb sql \
                 container update`)"
            );
        }
        self.query(&self.pools)
            .await
            .with_context(|| format!("read {}", self.name))?;
        let probe = serde_json::json!({ "id": ACCESS_CHECK_ID, "pk": self.pools });
        match self
            .replace(
                &self.pools,
                &probe,
                Precondition::IfMatch(Etag::from(NO_ITEM_ETAG)),
            )
            .await
        {
            Ok(()) => Err(anyhow!(
                "{} holds an item {ACCESS_CHECK_ID} that the access check replaced",
                self.name
            )),
            Err(error) if error.status().is_not_found() || is_precondition_failed(&error) => {
                if let Some(diagnostics) = error.diagnostics() {
                    self.learn_write(diagnostics.regions_contacted());
                }
                Ok(())
            }
            Err(error) => {
                Err(anyhow::Error::new(error).context(format!("check writes to {}", self.name)))
            }
        }
    }
}

fn item_id(item: &Value) -> String {
    item["id"].as_str().unwrap_or_default().to_owned()
}

pub(crate) fn is_precondition_failed(error: &CosmosError) -> bool {
    error.status().status_code() == 412
}

pub(crate) fn is_conflict(error: &CosmosError) -> bool {
    error.status().status_code() == 409
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The pool partition, as the polled store reads and writes it.
struct Pools(Arc<Container>);

#[async_trait]
impl PoolTable for Pools {
    fn name(&self) -> &str {
        self.0.name()
    }

    /// One upsert: the whole item is last writer wins.
    async fn write(&self, record: &Record) -> Result<(), DiscoveryError> {
        let container = &self.0;
        let item = item::encode_pool(
            record,
            &container.pools,
            container.write_region().as_deref(),
        );
        container
            .upsert(&container.pools, &item)
            .await
            .map_err(|error| container.unavailable("write to", error))
    }

    async fn read(&self) -> Result<Vec<Stored>, DiscoveryError> {
        let container = &self.0;
        let items = container
            .query(&container.pools)
            .await
            .map_err(|error| container.unavailable("query", error))?;
        Ok(items
            .iter()
            .filter_map(|item| match item::decode_pool(item) {
                Ok(stored) => Some(stored),
                Err(error) => {
                    tracing::warn!(
                        container = container.name(),
                        error = %format!("{error:#}"),
                        "skipping a pool item that does not decode"
                    );
                    None
                }
            })
            .collect())
    }

    fn read_region(&self) -> Option<String> {
        self.0.read_region()
    }
}

impl fmt::Debug for CosmosDbPoolStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CosmosDbPoolStore")
            .field("container", &self.container.name)
            .field("lease", &self.store.lease())
            .field("poll_interval", &self.store.poll_interval())
            .field("lease_skew", &self.config.lease_skew)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PoolRegistrar for CosmosDbPoolStore {
    /// Stores the registration with this replica's time and lease; see
    /// [`PolledPoolStore`].
    async fn register(&self, registration: PoolRegistration) -> Result<Lease, DiscoveryError> {
        self.store.register(registration).await
    }
}

#[async_trait]
impl Directory<PoolListing, PoolKey> for CosmosDbPoolStore {
    /// The live pools, from this replica's view of the container, which a
    /// poll every [`CosmosDbConfig::poll_interval`] keeps current; see
    /// [`PolledPoolStore`].
    async fn list(&self) -> Result<Snapshot<PoolListing>, DiscoveryError> {
        self.store.list().await
    }

    /// Reads the container, then follows it by polling every
    /// [`CosmosDbConfig::poll_interval`]; see [`PolledPoolStore`].
    async fn list_and_watch(
        &self,
        cancel_token: Option<CancellationToken>,
    ) -> Result<WatchStream<PoolListing, PoolKey>, DiscoveryError> {
        self.store.list_and_watch(cancel_token).await
    }
}
