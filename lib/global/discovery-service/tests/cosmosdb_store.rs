// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Cosmos DB store against a real Azure Cosmos DB for NoSQL account.
//! There is no emulator these tests can rely on, and CI has no account, so
//! every test skips unless `GDS_TEST_COSMOS_ENDPOINT` is set. Run them by hand
//! after changing the store, signed in with the Azure CLI as an identity with
//! a Cosmos DB data-plane role on the account:
//!
//! ```text
//! GDS_TEST_COSMOS_ENDPOINT=https://<account>.documents.azure.com:443/ \
//! GDS_TEST_COSMOS_DATABASE=<database> GDS_TEST_COSMOS_CONTAINER=<container> \
//! GDS_TEST_COSMOS_REGION=eastus \
//!   cargo test -p dynamo-global-discovery-service --test cosmosdb_store
//! ```
//!
//! Where the Azure CLI is not available, as in a pod that reaches the account
//! through a private endpoint, set `GDS_TEST_COSMOS_ACCESS_TOKEN` to a token
//! from `az account get-access-token --resource https://cosmos.azure.com`.
//!
//! The container must already exist, with partition key path `/pk`: Entra ID
//! data-plane roles cannot create containers. Each test writes under its own
//! partition prefix, so tests share the container and run concurrently, and
//! moves its own `ManualClock`. These tests do not cover several write
//! regions.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use azure_core::credentials::{AccessToken, TokenCredential, TokenRequestOptions};
use azure_core::time::OffsetDateTime;
use azure_data_cosmos::clients::ContainerClient;
use azure_data_cosmos::feed::FeedScope;
use azure_data_cosmos::options::{EndToEndOperationLatencyPolicy, OperationOptions, Region};
use azure_data_cosmos::{AccountReference, CosmosClient, Query, RoutingStrategy};
use azure_identity::DeveloperToolsCredential;
use common::{conformance, find, lease, mocker, next_change};
use dynamo_global_common::{Lease, RouterRegistration};
use dynamo_global_discovery_service::pool_discovery::{
    Completeness, Directory, DiscoveryError, PoolEvent, PoolRegistrar, PoolRegistration,
    RouterRegistrar,
};
use dynamo_global_discovery_service::{
    Clock, ConnectError, CosmosDbConfig, CosmosDbPoolStore, ManualClock,
};
use futures::TryStreamExt;
use serde_json::{Value, json};
use url::Url;

/// The account, or `None` when `GDS_TEST_COSMOS_ENDPOINT` is unset or empty.
struct Account {
    endpoint: Url,
    database: String,
    container: String,
    region: String,
}

fn account() -> Option<Account> {
    let endpoint = std::env::var("GDS_TEST_COSMOS_ENDPOINT").ok()?;
    if endpoint.trim().is_empty() {
        return None;
    }
    let env = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
    Some(Account {
        endpoint: endpoint.trim().parse().expect("GDS_TEST_COSMOS_ENDPOINT"),
        database: env("GDS_TEST_COSMOS_DATABASE"),
        container: env("GDS_TEST_COSMOS_CONTAINER"),
        region: env("GDS_TEST_COSMOS_REGION"),
    })
}

/// Evaluates to the account, or prints why and returns from the test.
macro_rules! skip_without_cosmos {
    () => {
        match account() {
            Some(account) => account,
            None => {
                eprintln!("skipping: set GDS_TEST_COSMOS_ENDPOINT to an Azure Cosmos DB account");
                return;
            }
        }
    };
}

/// A token obtained elsewhere, for hosts without the Azure CLI.
#[derive(Debug)]
struct GivenToken(String);

#[async_trait::async_trait]
impl TokenCredential for GivenToken {
    async fn get_token(
        &self,
        _scopes: &[&str],
        _options: Option<TokenRequestOptions<'_>>,
    ) -> azure_core::Result<AccessToken> {
        Ok(AccessToken::new(
            self.0.clone(),
            OffsetDateTime::now_utc() + Duration::from_secs(30 * 60),
        ))
    }
}

fn credential() -> Arc<dyn TokenCredential> {
    match std::env::var("GDS_TEST_COSMOS_ACCESS_TOKEN") {
        Ok(token) if !token.is_empty() => Arc::new(GivenToken(token)),
        _ => DeveloperToolsCredential::new(None).unwrap(),
    }
}

/// A partition prefix no other test run uses.
fn fresh_prefix() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("test-{nanos}-{}-", NEXT.fetch_add(1, Ordering::Relaxed))
}

/// Runs `attempt` until it succeeds, at most five times. Opening a client
/// first fetches the account's properties from its global endpoint, and with
/// several tests doing so at once that fetch sometimes fails in transport, as
/// the service's own startup does and retries.
async fn with_retries<T, E, F>(doing: &str, mut attempt: impl FnMut() -> F) -> T
where
    E: std::fmt::Display,
    F: std::future::Future<Output = Result<T, E>>,
{
    for _ in 1..5 {
        match attempt().await {
            Ok(value) => return value,
            Err(error) => eprintln!("{doing}: {error}; retrying"),
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    attempt()
        .await
        .unwrap_or_else(|error| panic!("{doing}: {error}"))
}

/// A container, a partition prefix of its own, a clock the test moves, and
/// stores over them.
struct Fixture {
    config: CosmosDbConfig,
    container: ContainerClient,
    clock: Arc<ManualClock>,
}

/// How often the fixture's stores poll: quick enough for watch tests.
const POLL: Duration = Duration::from_millis(200);

impl Fixture {
    async fn new(account: &Account) -> Self {
        let mut config = CosmosDbConfig::new(
            account.endpoint.clone(),
            &account.database,
            &account.container,
            &account.region,
        );
        config.partition_prefix = fresh_prefix();
        config.poll_interval = POLL;
        let container = with_retries("open the container", || async {
            let mut operation = OperationOptions::default();
            operation.end_to_end_latency_policy =
                Some(EndToEndOperationLatencyPolicy::new(Duration::from_secs(15)));
            CosmosClient::builder()
                .with_default_operation_options(operation)
                .build(
                    AccountReference::with_credential(
                        account.endpoint.clone().into(),
                        credential(),
                    ),
                    RoutingStrategy::ProximityTo(Region::new(account.region.clone())),
                )
                .await?
                .database_client(account.database.clone())
                .container_client(account.container.clone(), None)
                .await
        })
        .await;
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis();
        Self {
            config,
            container,
            clock: Arc::new(ManualClock::new(u64::try_from(now_ms).unwrap())),
        }
    }

    /// A store over the container, on the fixture's clock: one replica of
    /// the service.
    fn store(&self) -> Arc<CosmosDbPoolStore> {
        self.store_with_lease(lease())
    }

    fn store_with_lease(&self, lease: Lease) -> Arc<CosmosDbPoolStore> {
        CosmosDbPoolStore::with_container(
            lease,
            self.config.clone(),
            self.container.clone(),
            self.clock.clone(),
        )
    }

    fn clock_handle(&self) -> common::ClockHandle {
        let clock = Arc::clone(&self.clock);
        common::ClockHandle::Manual(Arc::new(move |by| clock.advance(by)))
    }

    fn partition(&self, kind: &str) -> String {
        format!("{}{kind}", self.config.partition_prefix)
    }

    /// The items in this fixture's `kind` partition, read until there are
    /// `count`, for at most five seconds: for writes from another client.
    async fn raw_items_eventually(&self, kind: &str, count: usize) -> Vec<Value> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let items = self.raw_items(kind).await;
            if items.len() == count || tokio::time::Instant::now() > deadline {
                return items;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// Every item in this fixture's `kind` partition, as stored. The stores
    /// share the fixture's client, so this read carries the session token of
    /// their writes and shows them.
    async fn raw_items(&self, kind: &str) -> Vec<Value> {
        self.container
            .query_items::<Value>(
                Query::from("SELECT * FROM c"),
                FeedScope::partition(self.partition(kind)),
                None,
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap()
    }
}

macro_rules! conforms {
    ($($case:ident),+ $(,)?) => {$(
        #[tokio::test]
        async fn $case() {
            let account = skip_without_cosmos!();
            let fixture = Fixture::new(&account).await;
            let store = fixture.store();
            conformance::$case(store.clone(), store, fixture.clock_handle()).await;
        }
    )+};
}

conforms!(
    register_answers_the_configured_lease,
    a_registered_pool_is_listed_normalised,
    the_last_registration_wins,
    distinct_keys_are_distinct_pools,
    registering_again_only_renews,
    a_missed_lease_hides_then_removes_the_pool,
    only_the_pool_that_missed_its_lease_expires,
    lists_are_exact_once_a_lease_has_passed,
);

#[tokio::test]
async fn an_item_has_the_documented_shape() {
    let account = skip_without_cosmos!();
    let fixture = Fixture::new(&account).await;
    let store = fixture.store();
    let _ = store.register(mocker("mocker", "m1")).await.unwrap();
    let first_ms = fixture.clock.now_ms();

    let items = fixture.raw_items("pool").await;
    assert_eq!(items.len(), 1, "{items:?}");
    let item = &items[0];
    assert_eq!(item["pk"], json!(fixture.partition("pool")));
    let id = item["id"].as_str().unwrap();
    assert!(id.starts_with("pool-") && id.len() == 69, "{id}");
    assert_eq!(item["renewed_at"], json!(first_ms));
    assert_eq!(item["lease_s"], json!(15));
    // The container's TTL deletes it a week after its last write.
    assert_eq!(item["ttl"], json!(7 * 24 * 3600));
    // The registration is JSON with its lists sorted.
    let stored: PoolRegistration =
        serde_json::from_str(item["registration"].as_str().unwrap()).unwrap();
    assert_eq!(stored.capabilities, ["decode", "prefill"]);
    let hash = item["hash"].as_str().unwrap().to_owned();
    assert_eq!(hash.len(), 64, "{hash}");

    // The first write taught the store where writes go, so a renewal records
    // the region, Cosmos DB's name for it, and keeps the hash.
    clock_advance(&fixture, Duration::from_secs(5));
    let _ = store.register(mocker("mocker", "m1")).await.unwrap();
    let renewed = &fixture.raw_items("pool").await[0];
    assert_eq!(renewed["renewed_at"], json!(first_ms + 5000));
    assert_eq!(renewed["hash"], json!(hash));
    let region = renewed["written_in"].as_str().expect("written_in");
    assert!(
        !region.is_empty() && region.chars().all(|c| c.is_ascii_alphanumeric()),
        "{region}"
    );
}

fn clock_advance(fixture: &Fixture, by: Duration) {
    fixture.clock.advance(by);
}

#[tokio::test]
async fn two_stores_over_one_container_list_each_others_pools() {
    let account = skip_without_cosmos!();
    let fixture = Fixture::new(&account).await;
    let (a, b) = (fixture.store(), fixture.store());

    let _ = a.register(mocker("from-a", "m1")).await.unwrap();
    let _ = b.register(mocker("from-b", "m1")).await.unwrap();
    for store in [&a, &b] {
        let snapshot = store.list().await.unwrap();
        // Until a lease has passed, a PoolRelay may still register elsewhere.
        assert_eq!(snapshot.completeness, Completeness::Estimated);
        let mut names: Vec<_> = snapshot
            .items
            .iter()
            .map(|listing| listing.key.dgd_name().to_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["from-a", "from-b"]);
    }

    // A third replica, started later, lists both at once.
    let c = fixture.store();
    assert!(find(c.as_ref(), "from-a").await.is_some());
    assert!(find(c.as_ref(), "from-b").await.is_some());
}

#[tokio::test]
async fn a_watch_follows_another_stores_registrations() {
    let account = skip_without_cosmos!();
    let fixture = Fixture::new(&account).await;
    let (watcher, writer) = (fixture.store(), fixture.store());
    let mut watch = watcher.list_and_watch(None).await.unwrap();

    let _ = writer.register(mocker("remote", "m1")).await.unwrap();
    match next_change(&mut watch).await {
        PoolEvent::Upserted(listing) => assert_eq!(listing.key.dgd_name(), "remote"),
        other => panic!("expected the pool, got {other:?}"),
    }
    let _ = writer.register(mocker("remote", "m2")).await.unwrap();
    match next_change(&mut watch).await {
        PoolEvent::Upserted(listing) => assert_eq!(listing.model.as_deref(), Some("m2")),
        other => panic!("expected the change, got {other:?}"),
    }
}

#[tokio::test]
async fn an_item_that_does_not_decode_is_skipped() {
    let account = skip_without_cosmos!();
    let fixture = Fixture::new(&account).await;
    let store = fixture.store();
    let _ = store.register(mocker("good", "m1")).await.unwrap();
    let partition = fixture.partition("pool");
    for damaged in [
        json!({ "id": "pool-damaged", "pk": partition, "registration": "{" }),
        json!({ "id": "pool-unknown-shape", "pk": partition, "something": "else" }),
    ] {
        let id = damaged["id"].as_str().unwrap().to_owned();
        fixture
            .container
            .upsert_item(partition.clone(), &id, damaged, None)
            .await
            .unwrap();
    }

    let fresh = fixture.store();
    let snapshot = fresh.list().await.unwrap();
    assert_eq!(snapshot.items.len(), 1, "{snapshot:?}");
    assert_eq!(snapshot.items[0].key.dgd_name(), "good");
}

/// `connect` checks the container's partition key, and that the store may
/// query, read, upsert, create and replace items, and fails with a
/// retryable error on a container that is missing.
#[tokio::test]
async fn connect_checks_the_container() {
    let account = skip_without_cosmos!();
    let fixture = Fixture::new(&account).await;
    let store = with_retries("connect", || {
        CosmosDbPoolStore::connect_with_credential(lease(), fixture.config.clone(), credential())
    })
    .await;
    let _ = store.register(mocker("checked", "m1")).await.unwrap();
    // The check wrote only its own item, in a partition no list reads. The
    // store has a client of its own, and the fixture's client has no session
    // token for its writes, so they show there only once replicated.
    assert_eq!(fixture.raw_items_eventually("pool", 1).await.len(), 1);
    assert_eq!(
        fixture.raw_items_eventually("access-check", 1).await.len(),
        1
    );
    assert!(fixture.raw_items("router").await.is_empty());

    let mut missing = fixture.config.clone();
    missing.container = format!("missing-{}", fresh_prefix());
    let Err(ConnectError::Table(error)) =
        CosmosDbPoolStore::connect_with_credential(lease(), missing, credential()).await
    else {
        panic!("expected a missing container to fail the check");
    };
    assert!(format!("{error:#}").contains("missing-"), "{error:#}");
}

#[tokio::test]
async fn routers_register_in_their_own_partition() {
    let account = skip_without_cosmos!();
    let mut fixture = Fixture::new(&account).await;
    // The lease alone decides, even when the account's write region is not
    // the one this test reads.
    fixture.config.replication_grace = Duration::ZERO;
    let (a, b) = (fixture.store(), fixture.store());
    let routers_a = a.router_store();
    let routers_b = b.router_store();
    let registration = |url: &str| RouterRegistration {
        replica: "global-router-0".to_owned(),
        url: Url::parse(url).unwrap(),
    };

    let _ = routers_a
        .register_router(registration("http://10.0.0.1:50051/"))
        .await
        .unwrap();
    // A renewal keeps the row.
    fixture.clock.advance(Duration::from_secs(5));
    let _ = routers_a
        .register_router(registration("http://10.0.0.1:50051/"))
        .await
        .unwrap();
    let listed = routers_b.list().await.unwrap();
    assert_eq!(listed.items.len(), 1);
    assert_eq!(listed.items[0].replica.0, "global-router-0");
    assert_eq!(listed.items[0].url.as_str(), "http://10.0.0.1:50051/");

    // The same incarnation cannot move to another endpoint.
    let Err(DiscoveryError::Rejected(reason)) = routers_b
        .register_router(registration("http://10.0.0.2:50051/"))
        .await
    else {
        panic!("expected a moved replica to be rejected");
    };
    assert!(reason.contains("another endpoint"), "{reason}");

    // Routers are not pools, and pools are not routers.
    assert!(a.list().await.unwrap().items.is_empty());
    assert_eq!(fixture.raw_items("router").await.len(), 1);
    assert!(fixture.raw_items("pool").await.is_empty());

    // The row lapses with its lease.
    fixture.clock.advance(Duration::from_secs(18));
    assert!(routers_b.list().await.unwrap().items.is_empty());
}
