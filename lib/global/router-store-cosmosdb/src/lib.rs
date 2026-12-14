// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Azure Cosmos DB for NoSQL accessors for affinity. Each binding is one item
//! whose id is also its partition key, so every operation is a single-partition
//! point operation. The container is infrastructure: partition key path `/id`,
//! and TTL enabled (default `-1`) if expired items should be cleaned up.
//!
//! Conditional writes are atomic within the account's write region. With
//! several write regions, Cosmos DB resolves conflicting writes by last writer
//! wins, so pins are soft across regions, as with DynamoDB MREC tables.

mod item;

use async_trait::async_trait;
use azure_data_cosmos::clients::ContainerClient;
use azure_data_cosmos::options::{
    ItemReadOptions, ItemWriteOptions, OperationOptions, Precondition, ReadConsistencyStrategy,
};
use azure_data_cosmos::{CosmosError, CosmosStatus};
use dynamo_global_router::affinity::{
    AffinityBinding, AffinityError, AffinityKey, AffinityStore, Expected, WriteOutcome,
};
use serde_json::Value;

/// Reuses one container client, whose account, credential, regions, timeouts
/// and retries are configured by the host. Creating the container is
/// infrastructure.
pub struct CosmosDbAffinityStore {
    container: ContainerClient,
    consistent_reads: bool,
}

impl CosmosDbAffinityStore {
    /// With `consistent_reads`, a read returns the latest write committed in
    /// the contacted region, not only what this client has seen.
    pub fn new(container: ContainerClient, consistent_reads: bool) -> Self {
        Self {
            container,
            consistent_reads,
        }
    }

    /// The id, which is also the partition key, that `key`'s binding is
    /// stored under.
    pub fn item_id(key: &AffinityKey) -> String {
        item::id(key)
    }

    fn read_options(&self) -> ItemReadOptions {
        let mut operation = OperationOptions::default();
        if self.consistent_reads {
            operation.read_consistency_strategy = Some(ReadConsistencyStrategy::LatestCommitted);
        }
        ItemReadOptions::default().with_operation_options(operation)
    }

    /// The stored item and its ETag, or `None` when there is no item.
    async fn read_item(&self, id: &str) -> Result<Option<(Value, Precondition)>, AffinityError> {
        match self
            .container
            .read_item(id.to_owned(), id, Some(self.read_options()))
            .await
        {
            Ok(response) => {
                let etag = response
                    .headers()
                    .etag()
                    .cloned()
                    .ok_or_else(|| AffinityError::Backend("ReadItem: no ETag".into()))?;
                let item = response
                    .into_model::<Value>()
                    .map_err(|error| backend("ReadItem", &error))?;
                Ok(Some((item, Precondition::IfMatch(etag))))
            }
            Err(error) if error.status().is_not_found() => Ok(None),
            Err(error) => Err(backend("ReadItem", &error)),
        }
    }
}

fn backend(operation: &str, error: &CosmosError) -> AffinityError {
    AffinityError::Backend(format!("{operation}: {} ({error})", status(error.status())))
}

fn status(status: CosmosStatus) -> String {
    status.status_code().to_string()
}

#[async_trait]
impl AffinityStore for CosmosDbAffinityStore {
    async fn read(&self, key: &AffinityKey) -> Result<Option<AffinityBinding>, AffinityError> {
        self.read_item(&item::id(key))
            .await?
            .map(|(item, _)| item::decode(&item))
            .transpose()
    }

    async fn compare_exchange(
        &self,
        key: &AffinityKey,
        expected: &Expected,
        binding: &AffinityBinding,
    ) -> Result<WriteOutcome, AffinityError> {
        let id = item::id(key);
        let item = item::encode(key, binding);
        let written = match expected {
            Expected::Absent => self
                .container
                .create_item(id.clone(), &id, item, None)
                .await
                .map(drop)
                .map_err(|error| ("CreateItem", error)),
            // A replace can only be conditioned on the item's ETag, not on a
            // field, so read the revision in place first. A write between the
            // read and the replace changes the ETag and fails the replace.
            Expected::Revision(revision) => {
                let Some((current, etag)) = self.read_item(&id).await? else {
                    return Ok(WriteOutcome::Conflict);
                };
                if item::revision(&current) != Some(revision.as_str()) {
                    return Ok(WriteOutcome::Conflict);
                }
                let options = ItemWriteOptions::default().with_precondition(etag);
                self.container
                    .replace_item(id.clone(), &id, item, Some(options))
                    .await
                    .map(drop)
                    .map_err(|error| ("ReplaceItem", error))
            }
            // Repairing an item no reader can decode: its revision cannot be
            // read, so only an unconditional write can restore it.
            Expected::Unreadable => self
                .container
                .upsert_item(id.clone(), &id, item, None)
                .await
                .map(drop)
                .map_err(|error| ("UpsertItem", error)),
        };
        match written {
            Ok(()) => Ok(WriteOutcome::Applied),
            // 409: created concurrently. 412: replaced concurrently. 404: the
            // item went away after it was read.
            Err((_, error))
                if error.status().is_conflict()
                    || error.status().is_precondition_failed()
                    || error.status().is_not_found() =>
            {
                Ok(WriteOutcome::Conflict)
            }
            Err((operation, error)) => Err(backend(operation, &error)),
        }
    }
}
