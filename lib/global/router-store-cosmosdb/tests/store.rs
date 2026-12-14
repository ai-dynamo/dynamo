// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real SDK tests against an Azure Cosmos DB for NoSQL account. CI has no
//! account, so these are `#[ignore]`d there; run them by hand after changing
//! this crate, logged in with the Azure CLI as an identity with the Cosmos DB
//! Built-in Data Contributor role on the account:
//!
//! ```text
//! COSMOS_ENDPOINT=https://<account>.documents.azure.com:443/ \
//! COSMOS_DATABASE=<database> COSMOS_CONTAINER=<container> COSMOS_REGION=eastus \
//!   cargo test -p dynamo-global-router-store-cosmosdb --test store -- --ignored
//! ```
//!
//! Where the Azure CLI is not available, as in a pod that reaches the account
//! through a private endpoint, set `COSMOS_ACCESS_TOKEN` to a token from
//! `az account get-access-token --resource https://cosmos.azure.com`.
//!
//! The container must already exist, with partition key path `/id`: Entra ID
//! data-plane roles cannot create containers. Each test writes under its own
//! random session, so tests can share the container and run concurrently.
//! These tests do not verify multi-region conflict resolution.

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use azure_core::credentials::{AccessToken, TokenCredential, TokenRequestOptions};
use azure_core::time::OffsetDateTime;
use azure_data_cosmos::clients::ContainerClient;
use azure_data_cosmos::options::{EndToEndOperationLatencyPolicy, OperationOptions, Region};
use azure_data_cosmos::{AccountReference, CosmosClient, RoutingStrategy};
use azure_identity::DeveloperToolsCredential;
use dynamo_global_common::PoolKey;
use dynamo_global_router::Pool;
use dynamo_global_router::affinity::{
    AffinityBinding, AffinityError, AffinityKey, AffinityStore, Expected, WriteOutcome,
};
use dynamo_global_router_store_cosmosdb::CosmosDbAffinityStore;
use serde_json::json;

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("set {name}"))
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
    match std::env::var("COSMOS_ACCESS_TOKEN") {
        Ok(token) => Arc::new(GivenToken(token)),
        Err(_) => DeveloperToolsCredential::new(None).unwrap(),
    }
}

async fn container() -> ContainerClient {
    let mut operation = OperationOptions::default();
    operation.end_to_end_latency_policy =
        Some(EndToEndOperationLatencyPolicy::new(Duration::from_secs(10)));
    let client = CosmosClient::builder()
        .with_default_operation_options(operation)
        .build(
            AccountReference::with_credential(
                env("COSMOS_ENDPOINT").parse().unwrap(),
                credential(),
            ),
            RoutingStrategy::ProximityTo(Region::new(env("COSMOS_REGION"))),
        )
        .await
        .unwrap();
    client
        .database_client(env("COSMOS_DATABASE"))
        .container_client(env("COSMOS_CONTAINER"), None)
        .await
        .unwrap()
}

/// A key no other test or run writes.
fn key() -> AffinityKey {
    AffinityKey {
        scope: "test-deployment".into(),
        tenant: "anonymous".into(),
        policy: "headroom-v1".into(),
        model: "qwen".into(),
        session: uuid::Uuid::new_v4().to_string(),
    }
}

fn pool(region: &str) -> Pool {
    Pool::new(
        &PoolKey::new(region, "dynamo", "qwen").unwrap(),
        "qwen",
        region,
        vec![format!("http://{region}:8000").parse().unwrap()],
    )
}

fn binding(region: &str, revision: &str) -> AffinityBinding {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    AffinityBinding {
        pool: pool(region).id,
        revision: revision.into(),
        updated_at: now,
        expires_at: now + 1800,
    }
}

/// Exactly one of two concurrent writes applies.
fn one_applied(outcomes: [WriteOutcome; 2]) -> bool {
    outcomes.contains(&WriteOutcome::Applied) && outcomes.contains(&WriteOutcome::Conflict)
}

#[tokio::test]
#[ignore = "requires an Azure Cosmos DB account (COSMOS_ENDPOINT and friends)"]
async fn conditional_writes_and_expiration_match_the_store_contract() {
    let container = container().await;
    let a = Arc::new(CosmosDbAffinityStore::new(container.clone(), true));
    let b = Arc::new(CosmosDbAffinityStore::new(container, true));
    let key = key();
    assert_eq!(a.read(&key).await.unwrap(), None);

    // Only the first of two concurrent creates applies.
    let (east, west) = (binding("east", "a"), binding("west", "b"));
    let (left, right) = tokio::join!(
        a.compare_exchange(&key, &Expected::Absent, &east),
        b.compare_exchange(&key, &Expected::Absent, &west)
    );
    assert!(one_applied([left.unwrap(), right.unwrap()]));
    let winner = a.read(&key).await.unwrap().unwrap();
    assert!(winner == east || winner == west);
    assert_eq!(
        b.compare_exchange(&key, &Expected::Absent, &binding("north", "c"))
            .await
            .unwrap(),
        WriteOutcome::Conflict
    );

    // Only the first of two concurrent replaces of one revision applies.
    let (south, north) = (binding("south", "d"), binding("north", "e"));
    let expected = Expected::Revision(winner.revision.clone());
    let (left, right) = tokio::join!(
        a.compare_exchange(&key, &expected, &south),
        b.compare_exchange(&key, &expected, &north)
    );
    assert!(one_applied([left.unwrap(), right.unwrap()]));
    let current = b.read(&key).await.unwrap().unwrap();
    assert!(current == south || current == north);
    assert_eq!(
        a.compare_exchange(&key, &expected, &binding("east", "f"))
            .await
            .unwrap(),
        WriteOutcome::Conflict,
        "a replaced revision no longer matches"
    );

    // An expired binding is still returned, so it can be replaced by revision.
    let expired = AffinityBinding {
        updated_at: 1,
        expires_at: 2,
        revision: "expired".into(),
        ..current.clone()
    };
    assert_eq!(
        a.compare_exchange(&key, &Expected::Revision(current.revision), &expired)
            .await
            .unwrap(),
        WriteOutcome::Applied
    );
    assert_eq!(b.read(&key).await.unwrap(), Some(expired.clone()));
    let renewed = binding("west", "g");
    assert_eq!(
        b.compare_exchange(&key, &Expected::Revision(expired.revision), &renewed)
            .await
            .unwrap(),
        WriteOutcome::Applied
    );
    assert_eq!(a.read(&key).await.unwrap(), Some(renewed));
}

#[tokio::test]
#[ignore = "requires an Azure Cosmos DB account (COSMOS_ENDPOINT and friends)"]
async fn an_undecodable_item_is_reported_and_repaired() {
    let container = container().await;
    let store = CosmosDbAffinityStore::new(container.clone(), true);
    let key = key();
    let id = CosmosDbAffinityStore::item_id(&key);
    container
        .upsert_item(
            id.clone(),
            &id,
            json!({ "id": id, "schemaVersion": 99, "ttl": 600 }),
            None,
        )
        .await
        .unwrap();
    assert!(matches!(
        store.read(&key).await,
        Err(AffinityError::InvalidRecord(_))
    ));
    // Neither `Absent` nor a guessed revision can replace it.
    let repaired = binding("east", "a");
    for expected in [Expected::Absent, Expected::Revision("unknown".into())] {
        assert_eq!(
            store
                .compare_exchange(&key, &expected, &repaired)
                .await
                .unwrap(),
            WriteOutcome::Conflict
        );
    }
    assert_eq!(
        store
            .compare_exchange(&key, &Expected::Unreadable, &repaired)
            .await
            .unwrap(),
        WriteOutcome::Applied
    );
    assert_eq!(store.read(&key).await.unwrap(), Some(repaired));
}
