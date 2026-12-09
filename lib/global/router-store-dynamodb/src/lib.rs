// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! DynamoDB accessors for affinity. Regional and MREC global tables use exactly
//! the same implementation. Conditional writes are regional, not a global lock:
//! on an MREC table, pins are soft, and last writer wins between regions. Two
//! regions that bind one session before either write replicates both succeed,
//! and replication keeps the later write. The tracker rewrites a pin only when
//! it changes or needs a refresh, so the session then settles on one pool.

mod item;

use std::collections::{HashMap, HashSet};

use async_trait::async_trait;
use aws_sdk_dynamodb::{
    Client,
    error::ProvideErrorMetadata,
    types::{AttributeValue, KeysAndAttributes},
};
use dynamo_global_router::affinity::{
    AffinityBinding, AffinityError, AffinityKey, AffinityStore, Expected, WriteOutcome,
};

/// DynamoDB `BatchGetItem` accepts at most 100 keys per request.
const BATCH_GET_MAX_KEYS: usize = 100;

/// Reuses one SDK client, whose region, endpoint, credentials, timeout and retry
/// policy are configured by the host. Table creation and TTL are infrastructure.
pub struct DynamoDbAffinityStore {
    client: Client,
    table: String,
    consistent_reads: bool,
}

impl DynamoDbAffinityStore {
    pub fn new(
        client: Client,
        table: String,
        consistent_reads: bool,
    ) -> Result<Self, AffinityError> {
        if table.trim().is_empty() {
            return Err(AffinityError::Configuration(
                "DynamoDB table name is empty".into(),
            ));
        }
        Ok(Self {
            client,
            table,
            consistent_reads,
        })
    }
}

#[async_trait]
impl AffinityStore for DynamoDbAffinityStore {
    async fn read(&self, key: &AffinityKey) -> Result<Option<AffinityBinding>, AffinityError> {
        let output = self
            .client
            .get_item()
            .table_name(&self.table)
            .set_key(Some(item::key(key)))
            .consistent_read(self.consistent_reads)
            .send()
            .await
            .map_err(|error| {
                let code = error.as_service_error().and_then(|error| error.code());
                AffinityError::Backend(format!(
                    "GetItem: {} ({error})",
                    code.unwrap_or("transport")
                ))
            })?;
        output.item.as_ref().map(item::decode).transpose()
    }

    async fn read_many(
        &self,
        keys: &[AffinityKey],
    ) -> Result<Vec<Result<Option<AffinityBinding>, AffinityError>>, AffinityError> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        if keys.len() == 1 {
            return match self.read(&keys[0]).await {
                Ok(binding) => Ok(vec![Ok(binding)]),
                Err(error @ AffinityError::InvalidRecord(_)) => Ok(vec![Err(error)]),
                Err(error) => Err(error),
            };
        }

        let pairs = keys.iter().map(item::key_pair).collect::<Vec<_>>();
        let mut seen = HashSet::with_capacity(pairs.len());
        let unique = pairs
            .iter()
            .filter(|pair| seen.insert((*pair).clone()))
            .map(|(pk, sk)| item::key_from_pair(pk.clone(), sk.clone()))
            .collect::<Vec<_>>();

        let mut found = HashMap::with_capacity(unique.len());
        for chunk in unique.chunks(BATCH_GET_MAX_KEYS) {
            let request = KeysAndAttributes::builder()
                .set_keys(Some(chunk.to_vec()))
                .consistent_read(self.consistent_reads)
                .build()
                .map_err(|error| AffinityError::Backend(format!("BatchGetItem: {error}")))?;
            let output = self
                .client
                .batch_get_item()
                .request_items(&self.table, request)
                .send()
                .await
                .map_err(|error| {
                    let code = error.as_service_error().and_then(|error| error.code());
                    AffinityError::Backend(format!(
                        "BatchGetItem: {} ({error})",
                        code.unwrap_or("transport")
                    ))
                })?;
            if output
                .unprocessed_keys
                .as_ref()
                .and_then(|unprocessed| unprocessed.get(&self.table))
                .is_some_and(|pending| !pending.keys().is_empty())
            {
                return Err(AffinityError::Backend(
                    "BatchGetItem: unprocessed keys".into(),
                ));
            }
            if let Some(items) = output
                .responses
                .and_then(|mut responses| responses.remove(&self.table))
            {
                for row in items {
                    if let Some(pair) = item::item_key_pair(&row) {
                        found.insert(pair, row);
                    }
                }
            }
        }

        Ok(pairs
            .iter()
            .map(|pair| found.get(pair).map(item::decode).transpose())
            .collect())
    }

    async fn compare_exchange(
        &self,
        key: &AffinityKey,
        expected: &Expected,
        binding: &AffinityBinding,
    ) -> Result<WriteOutcome, AffinityError> {
        let mut put = self
            .client
            .put_item()
            .table_name(&self.table)
            .set_item(Some(item::encode(key, binding)));
        put = match expected {
            Expected::Revision(revision) => put
                .condition_expression("#revision = :expected")
                .expression_attribute_names("#revision", "revision")
                .expression_attribute_values(":expected", AttributeValue::S(revision.clone())),
            Expected::Absent => put
                .condition_expression("attribute_not_exists(#pk)")
                .expression_attribute_names("#pk", "itemHashKey"),
            // Repairing a row no reader can decode, or writing a derived prefix
            // pin without reading it first: an unconditional PutItem replaces
            // any corrupt or expired row in place.
            Expected::Unreadable | Expected::Any => put,
        };
        match put.send().await {
            Ok(_) => Ok(WriteOutcome::Applied),
            Err(error)
                if error
                    .as_service_error()
                    .is_some_and(|error| error.is_conditional_check_failed_exception()) =>
            {
                Ok(WriteOutcome::Conflict)
            }
            Err(error) => {
                let code = error.as_service_error().and_then(|error| error.code());
                Err(AffinityError::Backend(format!(
                    "PutItem: {} ({error})",
                    code.unwrap_or("transport")
                )))
            }
        }
    }
}
