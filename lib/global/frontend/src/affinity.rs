// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Construction and lifecycle of the configured session-affinity backend.

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use aws_config::meta::region::RegionProviderChain;
use aws_sdk_dynamodb::config::{Region, retry::RetryConfig, timeout::TimeoutConfig};
use clap::{Args, ValueEnum};
use dynamo_global_router::affinity::{
    AffinityConfig, AffinityStats, AffinityStore, BreakerConfig, CacheStats, CachedAffinityStore,
    InMemoryAffinityStore, SessionAffinity, StoreBackedSessionAffinity,
};
use dynamo_global_router_store_cosmosdb::CosmosDbAffinityStore;
use dynamo_global_router_store_dynamodb::DynamoDbAffinityStore;
use tokio_util::sync::CancellationToken;
use url::Url;

/// How long opening the Cosmos DB container may take at startup: fetching
/// its metadata and its partition topology, both far slower than a request's
/// affinity deadline.
const COSMOS_OPEN_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
enum Store {
    #[default]
    Memory,
    Dynamodb,
    Cosmosdb,
}

/// How the Global Frontend authenticates to Azure Cosmos DB, through
/// Microsoft Entra ID.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
enum CosmosCredential {
    /// AKS workload identity, from AZURE_CLIENT_ID, AZURE_TENANT_ID and
    /// AZURE_FEDERATED_TOKEN_FILE.
    #[default]
    WorkloadIdentity,
    /// The host's managed identity: the user-assigned one whose client ID
    /// is AZURE_CLIENT_ID if set, otherwise the host's only identity.
    ManagedIdentity,
    /// The Azure CLI or Azure Developer CLI login, for development.
    DeveloperTools,
}

#[derive(Args)]
pub(crate) struct AffinityArgs {
    /// Persistence backend for --router-policy affinity.
    #[arg(
        long = "affinity-store",
        env = "DYN_GLOBAL_AFFINITY_STORE",
        value_enum,
        default_value = "memory"
    )]
    store: Store,
    /// Shared deployment/tenant scope; required for a shared store. Never derived from client headers.
    #[arg(
        long = "affinity-scope",
        env = "DYN_GLOBAL_AFFINITY_SCOPE",
        required_if_eq_any([("store", "dynamodb"), ("store", "cosmosdb")])
    )]
    scope: Option<String>,
    /// Stable namespace for compatible affinity policies, shared across router replicas.
    #[arg(
        long = "affinity-policy",
        env = "DYN_GLOBAL_AFFINITY_POLICY",
        default_value = "headroom-v1"
    )]
    policy: String,
    /// Total affinity lookup/write/retry budget before routing without persistence.
    #[arg(long = "affinity-timeout-ms", env = "DYN_GLOBAL_AFFINITY_TIMEOUT_MS", default_value_t = 20, value_parser = clap::value_parser!(u64).range(1..))]
    timeout_ms: u64,
    /// How long a looked-up binding is reused from memory before the store is
    /// read again. 0 reads the store on every request.
    #[arg(
        long = "affinity-cache-ttl-ms",
        env = "DYN_GLOBAL_AFFINITY_CACHE_TTL_MS",
        default_value_t = 1000
    )]
    cache_ttl_ms: u64,
    /// Sessions held in the read-through cache. Further sessions read the store.
    #[arg(long = "affinity-cache-entries", env = "DYN_GLOBAL_AFFINITY_CACHE_ENTRIES", default_value_t = 100_000, value_parser = clap::value_parser!(usize))]
    cache_entries: usize,
    /// Consecutive storage failures before affinity is taken out of the request path.
    #[arg(long = "affinity-breaker-failures", env = "DYN_GLOBAL_AFFINITY_BREAKER_FAILURES", default_value_t = 5, value_parser = clap::value_parser!(u32).range(1..))]
    breaker_failures: u32,
    /// How long to route without affinity before one request retests the store.
    #[arg(long = "affinity-breaker-cooldown-ms", env = "DYN_GLOBAL_AFFINITY_BREAKER_COOLDOWN_MS", default_value_t = 5_000, value_parser = clap::value_parser!(u64).range(1..))]
    breaker_cooldown_ms: u64,
    /// Existing table with string itemHashKey and sortKey keys; TTL attribute expiresAt.
    #[arg(
        long = "affinity-ddb-table",
        env = "DYN_GLOBAL_AFFINITY_DDB_TABLE",
        required_if_eq("store", "dynamodb")
    )]
    table: Option<String>,
    /// AWS region override. Otherwise use the standard AWS region provider chain.
    #[arg(long = "affinity-ddb-region", env = "DYN_GLOBAL_AFFINITY_DDB_REGION")]
    ddb_region: Option<String>,
    /// Optional endpoint override, for example http://localhost:8000 for DynamoDB Local.
    #[arg(
        long = "affinity-ddb-endpoint",
        env = "DYN_GLOBAL_AFFINITY_DDB_ENDPOINT"
    )]
    endpoint: Option<Url>,
    /// DynamoDB only: strong reads within the contacted region; does not
    /// provide global consistency on MREC tables. Cosmos DB reads always use
    /// the account's Session consistency.
    #[arg(long = "affinity-consistent-reads", env = "DYN_GLOBAL_AFFINITY_CONSISTENT_READS", default_value_t = true, action = clap::ArgAction::Set)]
    consistent_reads: bool,
    /// Cosmos DB for NoSQL account endpoint, for example
    /// https://<account>.documents.azure.com:443/.
    #[arg(
        long = "affinity-cosmos-endpoint",
        env = "DYN_GLOBAL_AFFINITY_COSMOS_ENDPOINT",
        required_if_eq("store", "cosmosdb")
    )]
    cosmos_endpoint: Option<Url>,
    /// Existing Cosmos DB database.
    #[arg(
        long = "affinity-cosmos-database",
        env = "DYN_GLOBAL_AFFINITY_COSMOS_DATABASE",
        required_if_eq("store", "cosmosdb")
    )]
    cosmos_database: Option<String>,
    /// Existing container with partition key path /id; enable its TTL to clean
    /// up expired bindings.
    #[arg(
        long = "affinity-cosmos-container",
        env = "DYN_GLOBAL_AFFINITY_COSMOS_CONTAINER",
        required_if_eq("store", "cosmosdb")
    )]
    cosmos_container: Option<String>,
    /// Azure region this replica runs in, such as eastus. Requests go to the
    /// account's nearest region first.
    #[arg(
        long = "affinity-cosmos-region",
        env = "DYN_GLOBAL_AFFINITY_COSMOS_REGION",
        required_if_eq("store", "cosmosdb")
    )]
    cosmos_region: Option<String>,
    /// Microsoft Entra ID credential for Cosmos DB.
    #[arg(
        long = "affinity-cosmos-credential",
        env = "DYN_GLOBAL_AFFINITY_COSMOS_CREDENTIAL",
        value_enum,
        default_value = "workload-identity"
    )]
    cosmos_credential: CosmosCredential,
}

impl AffinityArgs {
    pub(crate) fn uses_shared_store(&self) -> bool {
        matches!(self.store, Store::Dynamodb | Store::Cosmosdb)
    }

    /// The configured affinity mechanism, its selector configuration, and the
    /// counters the metrics endpoint exports.
    pub(crate) async fn build(
        &self,
        idle: Duration,
        shutdown: CancellationToken,
    ) -> Result<(Arc<dyn SessionAffinity>, AffinityConfig, AffinityMetrics)> {
        // Also enforced here for construction outside the CLI parser.
        if self.uses_shared_store() && self.scope.is_none() {
            bail!("--affinity-scope is required for a shared store");
        }
        let scope = self.scope.as_deref().unwrap_or("default");
        if scope.trim().is_empty() || self.policy.trim().is_empty() {
            bail!("--affinity-scope and --affinity-policy must be nonempty");
        }
        let config = AffinityConfig {
            scope: scope.into(),
            policy: self.policy.clone(),
            timeout: Duration::from_millis(self.timeout_ms),
            breaker: BreakerConfig {
                failures: self.breaker_failures,
                cooldown: Duration::from_millis(self.breaker_cooldown_ms),
            },
        };
        let metrics = AffinityMetrics::default();
        let remote: Arc<dyn AffinityStore> = match self.store {
            Store::Memory => {
                let store = Arc::new(InMemoryAffinityStore::default());
                tokio::spawn(sweep_pins(store.clone(), shutdown));
                return Ok((
                    Arc::new(StoreBackedSessionAffinity::with_stats(
                        store,
                        idle,
                        metrics.affinity.clone(),
                    )?),
                    config,
                    metrics,
                ));
            }
            Store::Cosmosdb => Arc::new(self.cosmos_store(&config).await?),
            Store::Dynamodb => {
                let table = self
                    .table
                    .clone()
                    .context("--affinity-ddb-table is required")?;
                let region =
                    RegionProviderChain::first_try(self.ddb_region.clone().map(Region::new))
                        .or_default_provider();
                let sdk = aws_config::defaults(aws_config::BehaviorVersion::latest())
                    .region(region)
                    .load()
                    .await;
                if sdk.region().is_none() {
                    bail!("configure an AWS region or pass --affinity-ddb-region");
                }
                let mut client = aws_sdk_dynamodb::config::Builder::from(&sdk)
                    .retry_config(RetryConfig::standard().with_max_attempts(2))
                    .timeout_config(
                        TimeoutConfig::builder()
                            .operation_timeout(config.timeout)
                            .operation_attempt_timeout(config.timeout)
                            .build(),
                    );
                if let Some(endpoint) = &self.endpoint {
                    if !matches!(endpoint.scheme(), "http" | "https")
                        || endpoint.host_str().is_none()
                    {
                        bail!("--affinity-ddb-endpoint must be an HTTP(S) URL");
                    }
                    client = client.endpoint_url(endpoint.as_str());
                }
                Arc::new(DynamoDbAffinityStore::new(
                    aws_sdk_dynamodb::Client::from_conf(client.build()),
                    table,
                    self.consistent_reads,
                )?)
            }
        };
        // The memory store is already memory, so only a remote store is
        // worth a cache. A hit skips the network round trip entirely; a stale
        // entry costs one conditional-write conflict, which the selector's
        // retry reads through.
        let store: Arc<dyn AffinityStore> = match self.cache_ttl_ms {
            0 => remote,
            ttl_ms => {
                let cache = Arc::new(CachedAffinityStore::with_stats(
                    remote,
                    Duration::from_millis(ttl_ms),
                    self.cache_entries,
                    metrics.cache.clone(),
                )?);
                tokio::spawn(sweep_cache(cache.clone(), shutdown));
                cache
            }
        };
        Ok((
            Arc::new(StoreBackedSessionAffinity::with_stats(
                store,
                idle,
                metrics.affinity.clone(),
            )?),
            config,
            metrics,
        ))
    }

    /// Connects to the container before the replica takes traffic. Fetching
    /// an Entra ID token and the container's metadata takes far longer than
    /// the affinity deadline, which would cancel them on every request, so
    /// this also checks the account, credential and container at startup.
    async fn cosmos_store(&self, config: &AffinityConfig) -> Result<CosmosDbAffinityStore> {
        use azure_data_cosmos::options::{
            ContainerClientOptions, EndToEndOperationLatencyPolicy, OperationOptions, Region,
        };
        use azure_data_cosmos::{AccountReference, CosmosClient, RoutingStrategy};
        use azure_identity::{
            DeveloperToolsCredential, ManagedIdentityCredential, WorkloadIdentityCredential,
        };

        let endpoint = self
            .cosmos_endpoint
            .clone()
            .context("--affinity-cosmos-endpoint is required")?;
        let database = self
            .cosmos_database
            .as_deref()
            .context("--affinity-cosmos-database is required")?;
        let container = self
            .cosmos_container
            .as_deref()
            .context("--affinity-cosmos-container is required")?;
        let region = self
            .cosmos_region
            .as_deref()
            .context("--affinity-cosmos-region is required")?;
        let credential: Arc<dyn azure_core::credentials::TokenCredential> =
            match self.cosmos_credential {
                CosmosCredential::WorkloadIdentity => WorkloadIdentityCredential::new(None)?,
                CosmosCredential::ManagedIdentity => {
                    // The SDK takes a user-assigned identity only through its
                    // options; AZURE_CLIENT_ID is the usual way to name one.
                    let user_assigned_id = std::env::var("AZURE_CLIENT_ID")
                        .ok()
                        .filter(|id| !id.is_empty())
                        .map(azure_identity::UserAssignedId::ClientId);
                    ManagedIdentityCredential::new(Some(
                        azure_identity::ManagedIdentityCredentialOptions {
                            user_assigned_id,
                            ..Default::default()
                        },
                    ))?
                }
                CosmosCredential::DeveloperTools => DeveloperToolsCredential::new(None)?,
            };
        let mut operation = OperationOptions::default();
        operation.end_to_end_latency_policy =
            Some(EndToEndOperationLatencyPolicy::new(config.timeout));
        let client = CosmosClient::builder()
            .with_default_operation_options(operation)
            .build(
                AccountReference::with_credential(endpoint.into(), credential),
                RoutingStrategy::ProximityTo(Region::new(region.to_owned())),
            )
            .await
            .context("connect to the Cosmos DB account")?;
        // Requests default to the affinity deadline; opening the container
        // would otherwise inherit it, and fail on a distant account.
        let mut opening = ContainerClientOptions::default();
        opening.operation.end_to_end_latency_policy =
            Some(EndToEndOperationLatencyPolicy::new(COSMOS_OPEN_TIMEOUT));
        let container = client
            .database_client(database.to_owned())
            .container_client(container.to_owned(), Some(opening))
            .await
            .with_context(|| format!("open Cosmos DB container {database}/{container}"))?;
        Ok(CosmosDbAffinityStore::new(container))
    }
}

/// Counters the affinity path fills and the metrics endpoint exports.
#[derive(Clone, Debug, Default)]
pub(crate) struct AffinityMetrics {
    pub(crate) affinity: Arc<AffinityStats>,
    pub(crate) cache: Arc<CacheStats>,
}

async fn sweep_cache(cache: Arc<CachedAffinityStore>, cancel: CancellationToken) {
    let mut ticks = tokio::time::interval(Duration::from_secs(60));
    loop {
        tokio::select! {
            _ = cancel.cancelled() => return,
            _ = ticks.tick() => cache.sweep(),
        }
    }
}

async fn sweep_pins(store: Arc<InMemoryAffinityStore>, cancel: CancellationToken) {
    let mut ticks = tokio::time::interval(Duration::from_secs(60));
    loop {
        tokio::select! {
            _ = cancel.cancelled() => return,
            _ = ticks.tick() => {
                if let Ok(now) = SystemTime::now().duration_since(UNIX_EPOCH) {
                    store.sweep(now.as_secs());
                }
            }
        }
    }
}
