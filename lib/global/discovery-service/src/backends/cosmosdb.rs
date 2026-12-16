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
//! Each item records the region that took its write, and each read knows
//! the region that served it, both from the reply that ended the request. A
//! pool written to another region than the one a read came from stays listed
//! for the replication grace past its lease: with one write region, that is
//! every pool for a replica reading another region's replica; with several
//! write regions, it is the pools written elsewhere.

pub(crate) mod item;

use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use async_trait::async_trait;
use azure_core::credentials::TokenCredential;
use azure_core::http::Etag;
use azure_data_cosmos::clients::ContainerClient;
use azure_data_cosmos::diagnostics::DiagnosticsContext;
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

/// The item the startup check writes, in a partition of its own after the
/// configured prefix, which no list reads.
const ACCESS_CHECK: &str = "access-check";
/// How long the container keeps the startup check's item.
const ACCESS_CHECK_TTL_SECS: u64 = 60;
/// An ETag that no item has.
const NO_ITEM_ETAG: &str = "\"00000000-0000-0000-0000-000000000000\"";

/// How the service authenticates to Cosmos DB, through Microsoft Entra ID.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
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

/// The container, as the pool and router stores share it, with the region
/// that took this store's last write.
pub(crate) struct Container {
    client: ContainerClient,
    /// `Cosmos DB container <database>/<container>`.
    name: String,
    /// The partition key value of pool items.
    pools: String,
    /// The partition key value of router items.
    routers: String,
    /// The partition key value of the startup check's item.
    checks: String,
    write_region: Mutex<Option<String>>,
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
            checks: format!("{}{ACCESS_CHECK}", config.partition_prefix),
            write_region: Mutex::new(None),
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
    /// The region that took this store's last write, which it records in
    /// the items it writes.
    pub(crate) fn write_region(&self) -> Option<String> {
        lock(&self.write_region).clone()
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn routers(&self) -> &str {
        &self.routers
    }

    /// Records the region that took a write, and returns it.
    fn took_write(&self, diagnostics: &DiagnosticsContext) -> Option<String> {
        let region = serving_region(diagnostics);
        if let Some(region) = &region {
            *lock(&self.write_region) = Some(region.clone());
        }
        region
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

    /// Every item in `partition`, page by page, and the region that served
    /// them: `None` if it is not known for a page, or pages came from
    /// different regions.
    pub(crate) async fn query(
        &self,
        partition: &str,
    ) -> Result<(Vec<Value>, Option<String>), CosmosError> {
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
        let mut regions = Vec::new();
        while let Some(page) = pages.try_next().await? {
            regions.push(serving_region(&page.diagnostics()));
            items.extend(page.into_items());
        }
        let region = match regions.split_first() {
            Some((first, rest)) if rest.iter().all(|region| region == first) => first.clone(),
            _ => None,
        };
        Ok((items, region))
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

    /// Writes `item` whatever is there, and returns the region that took it.
    pub(crate) async fn upsert(
        &self,
        partition: &str,
        item: &Value,
    ) -> Result<Option<String>, CosmosError> {
        let id = item_id(item);
        let response = self
            .client
            .upsert_item(partition.to_owned(), &id, item, None)
            .await?;
        Ok(self.took_write(&response.diagnostics()))
    }

    /// Creates `item`, and returns the region that took it.
    pub(crate) async fn create(
        &self,
        partition: &str,
        item: &Value,
    ) -> Result<Option<String>, CosmosError> {
        let id = item_id(item);
        let response = self
            .client
            .create_item(partition.to_owned(), &id, item, None)
            .await?;
        Ok(self.took_write(&response.diagnostics()))
    }

    /// Replaces the item if it still has the ETag in `precondition`, and
    /// returns the region that took the write.
    pub(crate) async fn replace(
        &self,
        partition: &str,
        item: &Value,
        precondition: Precondition,
    ) -> Result<Option<String>, CosmosError> {
        let id = item_id(item);
        let options = ItemWriteOptions::default().with_precondition(precondition);
        let response = self
            .client
            .replace_item(partition.to_owned(), &id, item, Some(options))
            .await?;
        Ok(self.took_write(&response.diagnostics()))
    }

    /// Checks the container's partition key and TTL, and that the store may
    /// do everything it does: query, point-read, upsert, create and replace
    /// items. A custom role can grant each separately. The writes go to an
    /// item of their own, in a partition that no list reads, which TTL then
    /// deletes; a create of it while it exists and a replace with an ETag it
    /// does not have answer 409 and 412 only to a caller allowed to make
    /// them, and 403 otherwise, and change nothing. The upsert also teaches
    /// the store the region it writes to.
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
        let check =
            |doing: &str| format!("check that the store may {doing} items in {}", self.name);
        self.query(&self.pools)
            .await
            .with_context(|| check("query"))?;
        let probe = serde_json::json!({
            "id": ACCESS_CHECK,
            "pk": self.checks,
            "ttl": ACCESS_CHECK_TTL_SECS,
        });
        self.upsert(&self.checks, &probe)
            .await
            .with_context(|| check("upsert"))?;
        self.read_item(&self.checks, ACCESS_CHECK)
            .await
            .with_context(|| check("read"))?;
        match self.create(&self.checks, &probe).await {
            Err(error) if error.status().is_conflict() => {}
            Ok(_) => {}
            Err(error) => return Err(anyhow::Error::new(error).context(check("create"))),
        }
        let unmatched = Precondition::IfMatch(Etag::from(NO_ITEM_ETAG));
        match self.replace(&self.checks, &probe, unmatched).await {
            Err(error) if error.status().is_precondition_failed() => Ok(()),
            Ok(_) => Err(anyhow!(
                "{} replaced the startup check's item although its ETag did not match",
                self.name
            )),
            Err(error) => Err(anyhow::Error::new(error).context(check("replace"))),
        }
    }
}

/// The region whose reply ended a request: of its attempts that got a reply,
/// the last to complete. `regions_contacted()` would not do: it lists each
/// region once, in the order first contacted, so after a retry from A to B
/// and back to A, its last entry is B. `None` when no attempt recorded a
/// reply from a known region.
fn serving_region(diagnostics: &DiagnosticsContext) -> Option<String> {
    diagnostics
        .requests()
        .iter()
        .filter(|request| !request.timed_out() && request.error().is_none())
        .filter_map(|request| {
            Some((
                request.completed_at()?,
                request.region()?.as_str().to_owned(),
            ))
        })
        .max_by_key(|(completed_at, _)| *completed_at)
        .map(|(_, region)| region)
}

fn item_id(item: &Value) -> String {
    item["id"].as_str().unwrap_or_default().to_owned()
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

    /// One upsert: the whole item is last writer wins. The item records the
    /// region that took the store's last write. If another region takes this
    /// one, as after the account's write region moved, the item is written
    /// again with that region, so readers judge the replication grace by
    /// where the write went.
    async fn write(&self, record: &Record) -> Result<(), DiscoveryError> {
        let container = &self.0;
        let upsert = |written_in: Option<&str>| {
            let item = item::encode_pool(record, &container.pools, written_in);
            async move {
                container
                    .upsert(&container.pools, &item)
                    .await
                    .map_err(|error| container.unavailable("write to", error))
            }
        };
        let recorded = container.write_region();
        let took = upsert(recorded.as_deref()).await?;
        if took.is_some() && took != recorded {
            upsert(took.as_deref()).await?;
        }
        Ok(())
    }

    async fn read(&self) -> Result<(Vec<Stored>, Option<String>), DiscoveryError> {
        let container = &self.0;
        let (items, read_region) = container
            .query(&container.pools)
            .await
            .map_err(|error| container.unavailable("query", error))?;
        let stored = items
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
            .collect();
        Ok((stored, read_region))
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
