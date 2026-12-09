// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-memory and DynamoDB implementations of [`RoutingPolicyStore`].
//!
//! Only the single active runtime [`RoutingPolicyDocument`] is persisted;
//! version history and optimization trajectories remain outside GDS.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{Context, anyhow};
use async_trait::async_trait;
use aws_sdk_dynamodb::Client;
use aws_sdk_dynamodb::error::ProvideErrorMetadata;
use aws_sdk_dynamodb::types::AttributeValue;
use dynamo_global_common::{
    PolicyCasConflict, PolicyVersion, PutRoutingPolicyRequest, RoutingPolicyDocument,
    RoutingPolicyResponse,
};

use super::clock::{Clock, SystemClock};
use super::dynamodb::keys::{PK, SK};
use crate::pool_discovery::{RoutingPolicyStore, RoutingPolicyStoreError};

/// Partition key value for the active routing policy item in the shared GDS
/// DynamoDB table.
pub const POLICY_PARTITION: &str = "ROUTING_POLICY";
/// Sort key value for the active routing policy item.
pub const POLICY_SORT_KEY: &str = "ACTIVE";

const ATTR_VERSION: &str = "version";
const ATTR_DOCUMENT: &str = "document";
const ATTR_DIGEST: &str = "digest";
const ATTR_UPDATED_AT_MS: &str = "updated_at_ms";
const ATTR_UPDATED_BY: &str = "updated_by";

/// In-memory CAS routing-policy store for single-process deployments and tests.
pub struct MemoryRoutingPolicyStore {
    active: Mutex<Option<RoutingPolicyResponse>>,
    clock: Arc<dyn Clock>,
}

impl Default for MemoryRoutingPolicyStore {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryRoutingPolicyStore {
    pub fn new() -> Self {
        Self::with_clock(Arc::new(SystemClock))
    }

    pub fn with_clock(clock: Arc<dyn Clock>) -> Self {
        Self {
            active: Mutex::new(None),
            clock,
        }
    }
}

impl fmt::Debug for MemoryRoutingPolicyStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let version = self
            .active
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map_or(PolicyVersion::INITIAL, |r| r.version);
        f.debug_struct("MemoryRoutingPolicyStore")
            .field("version", &version)
            .finish()
    }
}

#[async_trait]
impl RoutingPolicyStore for MemoryRoutingPolicyStore {
    async fn get_routing_policy(&self) -> Result<RoutingPolicyResponse, RoutingPolicyStoreError> {
        let guard = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(guard.clone().unwrap_or_else(RoutingPolicyResponse::empty))
    }

    async fn put_routing_policy(
        &self,
        request: PutRoutingPolicyRequest,
    ) -> Result<RoutingPolicyResponse, RoutingPolicyStoreError> {
        request.validate()?;

        let digest = request.document.digest();
        let mut guard = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        let current_version = guard
            .as_ref()
            .map_or(PolicyVersion::INITIAL, |resp| resp.version);
        if request.expected_version != current_version {
            return Err(RoutingPolicyStoreError::Conflict(PolicyCasConflict {
                expected_version: request.expected_version,
                current_version,
            }));
        }
        let next_version = current_version.next().ok_or_else(|| {
            RoutingPolicyStoreError::Unavailable(anyhow!("policy version overflow"))
        })?;
        let response = RoutingPolicyResponse {
            version: next_version,
            document: Some(request.document),
            digest: Some(digest),
            updated_at_ms: Some(self.clock.now_ms()),
            updated_by: request.updated_by,
        };
        *guard = Some(response.clone());
        Ok(response)
    }
}

/// Conditional-write clause built for a DynamoDB `PutItem` CAS update.
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyPutCondition {
    pub expression: &'static str,
    pub attr_names: Vec<(&'static str, &'static str)>,
    pub attr_values: Vec<(&'static str, AttributeValue)>,
}

/// Builds the optimistic CAS `ConditionExpression` for `PUT /routing-policy`.
///
/// - When `expected_version == 0` (`PolicyVersion::INITIAL`), requires that no
///   active policy item exists yet (`attribute_not_exists(#pk)`).
/// - When `expected_version > 0`, requires that the stored `#version` matches
///   `:expected_version`.
pub fn build_cas_condition(expected_version: PolicyVersion) -> PolicyPutCondition {
    if expected_version == PolicyVersion::INITIAL {
        PolicyPutCondition {
            expression: "attribute_not_exists(#pk)",
            attr_names: vec![("#pk", PK)],
            attr_values: Vec::new(),
        }
    } else {
        PolicyPutCondition {
            expression: "#version = :expected_version",
            attr_names: vec![("#version", ATTR_VERSION)],
            attr_values: vec![(
                ":expected_version",
                AttributeValue::N(expected_version.as_u64().to_string()),
            )],
        }
    }
}

/// Encodes an active [`RoutingPolicyResponse`] into a DynamoDB item map for
/// the shared GDS table (`pk = "ROUTING_POLICY"`, `sk = "ACTIVE"`).
pub fn encode_policy_item(
    response: &RoutingPolicyResponse,
) -> Result<HashMap<String, AttributeValue>, RoutingPolicyStoreError> {
    let document = response.document.as_ref().ok_or_else(|| {
        RoutingPolicyStoreError::Unavailable(anyhow!(
            "cannot persist empty routing policy document"
        ))
    })?;
    let document_json = serde_json::to_string(document)
        .context("serialize routing policy document")
        .map_err(RoutingPolicyStoreError::Unavailable)?;

    let digest = response.digest.as_ref().ok_or_else(|| {
        RoutingPolicyStoreError::Unavailable(anyhow!(
            "cannot persist routing policy without digest"
        ))
    })?;
    let updated_at_ms = response.updated_at_ms.ok_or_else(|| {
        RoutingPolicyStoreError::Unavailable(anyhow!(
            "cannot persist routing policy without updated_at_ms"
        ))
    })?;

    let mut item = HashMap::with_capacity(7);
    item.insert(
        PK.to_owned(),
        AttributeValue::S(POLICY_PARTITION.to_owned()),
    );
    item.insert(SK.to_owned(), AttributeValue::S(POLICY_SORT_KEY.to_owned()));
    item.insert(
        ATTR_VERSION.to_owned(),
        AttributeValue::N(response.version.as_u64().to_string()),
    );
    item.insert(ATTR_DOCUMENT.to_owned(), AttributeValue::S(document_json));
    item.insert(ATTR_DIGEST.to_owned(), AttributeValue::S(digest.clone()));
    item.insert(
        ATTR_UPDATED_AT_MS.to_owned(),
        AttributeValue::N(updated_at_ms.to_string()),
    );
    if let Some(updated_by) = &response.updated_by {
        item.insert(
            ATTR_UPDATED_BY.to_owned(),
            AttributeValue::S(updated_by.clone()),
        );
    }
    Ok(item)
}

/// Decodes a DynamoDB item back into a [`RoutingPolicyResponse`].
pub fn decode_policy_item(
    item: &HashMap<String, AttributeValue>,
) -> Result<RoutingPolicyResponse, RoutingPolicyStoreError> {
    let version = read_u64(item, ATTR_VERSION)?;
    let document_json = read_str(item, ATTR_DOCUMENT)?;
    let document: RoutingPolicyDocument = serde_json::from_str(document_json)
        .context("decode stored routing policy document")
        .map_err(RoutingPolicyStoreError::Unavailable)?;
    let digest = read_str(item, ATTR_DIGEST)?.to_owned();
    let updated_at_ms = read_u64(item, ATTR_UPDATED_AT_MS)?;
    let updated_by = match item.get(ATTR_UPDATED_BY) {
        Some(value) => Some(
            value
                .as_s()
                .map_err(|_| {
                    RoutingPolicyStoreError::Unavailable(anyhow!(
                        "attribute `{ATTR_UPDATED_BY}` is not a string"
                    ))
                })?
                .clone(),
        ),
        None => None,
    };

    Ok(RoutingPolicyResponse {
        version: PolicyVersion(version),
        document: Some(document),
        digest: Some(digest),
        updated_at_ms: Some(updated_at_ms),
        updated_by,
    })
}

fn read_str<'a>(
    item: &'a HashMap<String, AttributeValue>,
    attr: &str,
) -> Result<&'a str, RoutingPolicyStoreError> {
    item.get(attr)
        .ok_or_else(|| {
            RoutingPolicyStoreError::Unavailable(anyhow!("missing DynamoDB attribute `{attr}`"))
        })?
        .as_s()
        .map(String::as_str)
        .map_err(|_| {
            RoutingPolicyStoreError::Unavailable(anyhow!(
                "DynamoDB attribute `{attr}` is not a string"
            ))
        })
}

fn read_u64(
    item: &HashMap<String, AttributeValue>,
    attr: &str,
) -> Result<u64, RoutingPolicyStoreError> {
    item.get(attr)
        .ok_or_else(|| {
            RoutingPolicyStoreError::Unavailable(anyhow!("missing DynamoDB attribute `{attr}`"))
        })?
        .as_n()
        .map_err(|_| {
            RoutingPolicyStoreError::Unavailable(anyhow!(
                "DynamoDB attribute `{attr}` is not a number"
            ))
        })?
        .parse::<u64>()
        .with_context(|| format!("parse DynamoDB number attribute `{attr}`"))
        .map_err(RoutingPolicyStoreError::Unavailable)
}

/// DynamoDB-backed [`RoutingPolicyStore`] storing the single active runtime
/// routing policy item in the shared GDS table with optimistic CAS conditional
/// writes on `version`.
#[derive(Clone)]
pub struct DynamoDbRoutingPolicyStore {
    client: Client,
    table: String,
    clock: Arc<dyn Clock>,
}

impl DynamoDbRoutingPolicyStore {
    pub fn new(client: Client, table: String) -> Self {
        Self::with_clock(client, table, Arc::new(SystemClock))
    }

    pub fn with_clock(client: Client, table: String, clock: Arc<dyn Clock>) -> Self {
        Self {
            client,
            table,
            clock,
        }
    }

    fn item_key() -> HashMap<String, AttributeValue> {
        let mut key = HashMap::with_capacity(2);
        key.insert(
            PK.to_owned(),
            AttributeValue::S(POLICY_PARTITION.to_owned()),
        );
        key.insert(SK.to_owned(), AttributeValue::S(POLICY_SORT_KEY.to_owned()));
        key
    }
}

impl fmt::Debug for DynamoDbRoutingPolicyStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamoDbRoutingPolicyStore")
            .field("table", &self.table)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl RoutingPolicyStore for DynamoDbRoutingPolicyStore {
    async fn get_routing_policy(&self) -> Result<RoutingPolicyResponse, RoutingPolicyStoreError> {
        let output = self
            .client
            .get_item()
            .table_name(&self.table)
            .set_key(Some(Self::item_key()))
            .consistent_read(true)
            .send()
            .await
            .map_err(|error| {
                let code = error.as_service_error().and_then(|e| e.code());
                RoutingPolicyStoreError::Unavailable(anyhow!(
                    "DynamoDB GetItem failed ({}): {error}",
                    code.unwrap_or("transport")
                ))
            })?;

        match output.item {
            Some(item) => decode_policy_item(&item),
            None => Ok(RoutingPolicyResponse::empty()),
        }
    }

    async fn put_routing_policy(
        &self,
        request: PutRoutingPolicyRequest,
    ) -> Result<RoutingPolicyResponse, RoutingPolicyStoreError> {
        request.validate()?;

        let next_version = request.expected_version.next().ok_or_else(|| {
            RoutingPolicyStoreError::Unavailable(anyhow!("policy version overflow"))
        })?;
        let response = RoutingPolicyResponse {
            version: next_version,
            digest: Some(request.document.digest()),
            document: Some(request.document),
            updated_at_ms: Some(self.clock.now_ms()),
            updated_by: request.updated_by,
        };
        let item = encode_policy_item(&response)?;
        let condition = build_cas_condition(request.expected_version);

        let mut put = self
            .client
            .put_item()
            .table_name(&self.table)
            .set_item(Some(item))
            .condition_expression(condition.expression);
        for (name, attr) in condition.attr_names {
            put = put.expression_attribute_names(name, attr);
        }
        for (placeholder, value) in condition.attr_values {
            put = put.expression_attribute_values(placeholder, value);
        }

        match put.send().await {
            Ok(_) => Ok(response),
            Err(error)
                if error
                    .as_service_error()
                    .is_some_and(|e| e.is_conditional_check_failed_exception()) =>
            {
                let current = self.get_routing_policy().await?;
                Err(RoutingPolicyStoreError::Conflict(PolicyCasConflict {
                    expected_version: request.expected_version,
                    current_version: current.version,
                }))
            }
            Err(error) => {
                let code = error.as_service_error().and_then(|e| e.code());
                Err(RoutingPolicyStoreError::Unavailable(anyhow!(
                    "DynamoDB PutItem failed ({}): {error}",
                    code.unwrap_or("transport")
                )))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use dynamo_global_common::{
        CostFunctionConfig, PoolKey, RolloutPhase, RoutingPolicy, VirtualPoolBinding, VirtualPoolId,
    };

    use super::*;
    use crate::backends::clock::ManualClock;

    fn sample_document(dgd_name: &str) -> RoutingPolicyDocument {
        let vp = VirtualPoolId::new("fast-interactive").unwrap();
        RoutingPolicyDocument {
            policy: RoutingPolicy {
                org_lists: Default::default(),
                app_lists: Default::default(),
                rules: Vec::new(),
                fallback_virtual_pool: vp.clone(),
                fallback_spillover_virtual_pools: Vec::new(),
                default_cost_function: CostFunctionConfig::default(),
            },
            virtual_pool_bindings: vec![VirtualPoolBinding {
                virtual_pool_id: vp,
                physical_pool: PoolKey::new("us-east", "dynamo", dgd_name).unwrap(),
                rollout_id: None,
                phase: RolloutPhase::Active,
                weight: 1.0,
                preserve_sticky_sessions: true,
            }],
            selector_policy: None,
        }
    }

    #[tokio::test]
    async fn memory_store_cas_lifecycle_and_conflict() {
        let clock = Arc::new(ManualClock::new(1_700_000_000_000));
        let store = MemoryRoutingPolicyStore::with_clock(clock.clone());

        let initial = store.get_routing_policy().await.unwrap();
        assert_eq!(initial.version, PolicyVersion::INITIAL);
        assert!(initial.document.is_none());

        // Rejects non-zero expected_version when empty.
        let err = store
            .put_routing_policy(PutRoutingPolicyRequest {
                expected_version: PolicyVersion(1),
                document: sample_document("dgd-v1"),
                updated_by: Some("gp-rollout".into()),
            })
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            RoutingPolicyStoreError::Conflict(PolicyCasConflict {
                expected_version: PolicyVersion(1),
                current_version: PolicyVersion(0),
            })
        ));

        // Succeeds from version 0 -> 1.
        let doc1 = sample_document("dgd-v1");
        let r1 = store
            .put_routing_policy(PutRoutingPolicyRequest {
                expected_version: PolicyVersion(0),
                document: doc1.clone(),
                updated_by: Some("gp-rollout".into()),
            })
            .await
            .unwrap();
        assert_eq!(r1.version, PolicyVersion(1));
        assert_eq!(r1.digest.as_deref(), Some(doc1.digest().as_str()));
        assert_eq!(r1.updated_at_ms, Some(1_700_000_000_000));
        assert_eq!(r1.updated_by.as_deref(), Some("gp-rollout"));

        // Succeeds from version 1 -> 2, overwriting active doc without keeping history.
        clock.advance(Duration::from_secs(10));
        let doc2 = sample_document("dgd-v2");
        let r2 = store
            .put_routing_policy(PutRoutingPolicyRequest {
                expected_version: PolicyVersion(1),
                document: doc2.clone(),
                updated_by: Some("gp-rollout".into()),
            })
            .await
            .unwrap();
        assert_eq!(r2.version, PolicyVersion(2));
        assert_eq!(r2.updated_at_ms, Some(1_700_000_010_000));
        assert_eq!(store.get_routing_policy().await.unwrap(), r2);

        // Stale CAS at version 1 fails with 409 conflict showing current = 2.
        let conflict = store
            .put_routing_policy(PutRoutingPolicyRequest {
                expected_version: PolicyVersion(1),
                document: doc1,
                updated_by: None,
            })
            .await
            .unwrap_err();
        assert!(matches!(
            conflict,
            RoutingPolicyStoreError::Conflict(PolicyCasConflict {
                expected_version: PolicyVersion(1),
                current_version: PolicyVersion(2),
            })
        ));
    }

    #[tokio::test]
    async fn memory_store_concurrent_cas_only_one_winner() {
        let store = Arc::new(MemoryRoutingPolicyStore::new());
        let mut handles = Vec::new();
        for i in 0..16 {
            let store = Arc::clone(&store);
            handles.push(tokio::spawn(async move {
                store
                    .put_routing_policy(PutRoutingPolicyRequest {
                        expected_version: PolicyVersion::INITIAL,
                        document: sample_document(&format!("dgd-{i}")),
                        updated_by: Some(format!("writer-{i}")),
                    })
                    .await
            }));
        }

        let mut successes = 0;
        let mut conflicts = 0;
        for handle in handles {
            match handle.await.unwrap() {
                Ok(resp) => {
                    assert_eq!(resp.version, PolicyVersion(1));
                    successes += 1;
                }
                Err(RoutingPolicyStoreError::Conflict(c)) => {
                    assert_eq!(c.expected_version, PolicyVersion(0));
                    assert_eq!(c.current_version, PolicyVersion(1));
                    conflicts += 1;
                }
                Err(other) => panic!("unexpected error: {other}"),
            }
        }
        assert_eq!(successes, 1);
        assert_eq!(conflicts, 15);
    }

    #[test]
    fn dynamodb_cas_condition_expressions_are_exact() {
        let initial = build_cas_condition(PolicyVersion::INITIAL);
        assert_eq!(initial.expression, "attribute_not_exists(#pk)");
        assert_eq!(initial.attr_names, vec![("#pk", PK)]);
        assert!(initial.attr_values.is_empty());

        let update = build_cas_condition(PolicyVersion(7));
        assert_eq!(update.expression, "#version = :expected_version");
        assert_eq!(update.attr_names, vec![("#version", ATTR_VERSION)]);
        assert_eq!(
            update.attr_values,
            vec![(":expected_version", AttributeValue::N("7".to_owned()))]
        );
    }

    #[test]
    fn dynamodb_item_encode_decode_round_trip() {
        let doc = sample_document("dgd-v3");
        let original = RoutingPolicyResponse {
            version: PolicyVersion(4),
            digest: Some(doc.digest()),
            document: Some(doc),
            updated_at_ms: Some(1_765_000_000_123),
            updated_by: Some("gp-rollout/canary".to_owned()),
        };
        let encoded = encode_policy_item(&original).unwrap();
        assert_eq!(
            encoded.get(PK),
            Some(&AttributeValue::S(POLICY_PARTITION.to_owned()))
        );
        assert_eq!(
            encoded.get(SK),
            Some(&AttributeValue::S(POLICY_SORT_KEY.to_owned()))
        );
        assert_eq!(
            encoded.get(ATTR_VERSION),
            Some(&AttributeValue::N("4".to_owned()))
        );

        let decoded = decode_policy_item(&encoded).unwrap();
        assert_eq!(decoded, original);
    }
}
