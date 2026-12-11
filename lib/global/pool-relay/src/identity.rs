// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, OnceLock};

use dynamo_kv_indexer::cuckoo::ProducerIdentity;
use dynamo_router_protocol::identity::PoolId;
use dynamo_runtime::protocols::EndpointId;
use serde::{Deserialize, Deserializer, Serialize};

use dynamo_router_protocol::worker_type::WorkerType;

fn validate_identity_text<E>(
    value: impl Into<String>,
    empty: E,
    surrounding_whitespace: E,
) -> Result<String, E> {
    let value = value.into();
    if value.is_empty() {
        return Err(empty);
    }
    if value.trim() != value {
        return Err(surrounding_whitespace);
    }
    Ok(value)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub(crate) struct CanonicalModelId(String);

impl CanonicalModelId {
    pub(crate) fn new(value: impl Into<String>) -> Result<Self, CanonicalModelIdError> {
        validate_identity_text(
            value,
            CanonicalModelIdError::Empty,
            CanonicalModelIdError::SurroundingWhitespace,
        )
        .map(Self)
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for CanonicalModelId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for CanonicalModelId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub(crate) enum CanonicalModelIdError {
    #[error("canonical model ID must not be empty")]
    Empty,
    #[error("canonical model ID must not contain leading or trailing whitespace")]
    SurroundingWhitespace,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub(crate) struct ModelAlias(String);

impl ModelAlias {
    pub(crate) fn new(value: impl Into<String>) -> Result<Self, ModelAliasError> {
        validate_identity_text(
            value,
            ModelAliasError::Empty,
            ModelAliasError::SurroundingWhitespace,
        )
        .map(Self)
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ModelAlias {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for ModelAlias {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::new(value).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub(crate) enum ModelAliasError {
    #[error("model alias must not be empty")]
    Empty,
    #[error("model alias must not contain leading or trailing whitespace")]
    SurroundingWhitespace,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub(crate) struct CanonicalModelRegistration {
    model: CanonicalModelId,
    target: ModelTarget,
    aliases: Vec<ModelAlias>,
}

impl CanonicalModelRegistration {
    pub(crate) fn with_target(
        model: CanonicalModelId,
        target: ModelTarget,
        mut aliases: Vec<ModelAlias>,
    ) -> Self {
        aliases.retain(|alias| alias.as_str() != model.as_str());
        aliases.sort_unstable();
        aliases.dedup();
        Self {
            model,
            target,
            aliases,
        }
    }

    pub(crate) const fn model(&self) -> &CanonicalModelId {
        &self.model
    }

    pub(crate) const fn target(&self) -> &ModelTarget {
        &self.target
    }

    pub(crate) fn aliases(&self) -> &[ModelAlias] {
        &self.aliases
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) enum ModelTarget {
    Base {
        base_model: CanonicalModelId,
    },
    Lora {
        base_model: CanonicalModelId,
        adapter: CanonicalModelId,
    },
}

impl ModelTarget {
    pub(crate) const fn base_model(&self) -> &CanonicalModelId {
        match self {
            Self::Base { base_model } | Self::Lora { base_model, .. } => base_model,
        }
    }
}

/// Complete token-to-sequence-hash pipeline used to query one Relay pool.
///
/// A format version covers token windowing, multimodal bytes, request-wide cache namespace and
/// LoRA salt, local block hashing, and rolling sequence hashing as one atomic contract. Consumers
/// must reject formats they do not implement rather than combining independently versioned steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum KvQueryHashFormat {
    /// Dynamo's canonical block-size windows and rolling sequence hashes.
    DynamoStandardV1,
    /// Dynamo's Eagle windows (`kv_block_size + 1` tokens, striding by `kv_block_size`) and
    /// rolling sequence hashes.
    DynamoEagleV1,
}

impl KvQueryHashFormat {
    /// Format for a worker whose block hashes also cover `lookahead_tokens` tokens after
    /// each block. Only plain (0) and Eagle (1) windows have a query format.
    pub(crate) const fn from_lookahead_tokens(
        lookahead_tokens: u32,
    ) -> Result<Self, KvQuerySemanticsError> {
        match lookahead_tokens {
            0 => Ok(Self::DynamoStandardV1),
            1 => Ok(Self::DynamoEagleV1),
            _ => Err(KvQuerySemanticsError::UnsupportedHashLookahead(
                lookahead_tokens,
            )),
        }
    }

    /// Version mixed into Dynamo's cache-semantics identity derivation.
    pub(crate) const fn identity_version(self) -> u16 {
        match self {
            Self::DynamoStandardV1 => 1,
            Self::DynamoEagleV1 => 2,
        }
    }
}

/// Query inputs required to reproduce the sequence hashes stored in a pool's CKF.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub(crate) struct KvQuerySemantics {
    kv_block_size: u32,
    hash_format: KvQueryHashFormat,
}

impl KvQuerySemantics {
    pub(crate) const fn new(
        kv_block_size: u32,
        hash_format: KvQueryHashFormat,
    ) -> Result<Self, KvQuerySemanticsError> {
        if kv_block_size == 0 {
            return Err(KvQuerySemanticsError::ZeroBlockSize);
        }
        Ok(Self {
            kv_block_size,
            hash_format,
        })
    }

    pub(crate) const fn kv_block_size(self) -> u32 {
        self.kv_block_size
    }

    pub(crate) const fn hash_format(self) -> KvQueryHashFormat {
        self.hash_format
    }
}

impl<'de> Deserialize<'de> for KvQuerySemantics {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Wire {
            kv_block_size: u32,
            hash_format: KvQueryHashFormat,
        }
        let wire = Wire::deserialize(deserializer)?;
        Self::new(wire.kv_block_size, wire.hash_format).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub(crate) enum KvQuerySemanticsError {
    #[error("KV query block size must be nonzero")]
    ZeroBlockSize,
    #[error("KV hash lookahead of {0} tokens has no query format; only 0 and 1 are supported")]
    UnsupportedHashLookahead(u32),
}

/// Worker role declared by a model deployment card for one serving endpoint.
///
/// `Legacy` represents a card without `worker_type`; it is distinct from a malformed or
/// unspecified wire value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum WorkerRole {
    Prefill,
    Decode,
    Encode,
    Aggregated,
    Legacy,
}

impl WorkerRole {
    pub(crate) const fn from_worker_type(worker_type: Option<WorkerType>) -> Self {
        match worker_type {
            Some(WorkerType::Prefill) => Self::Prefill,
            Some(WorkerType::Decode) => Self::Decode,
            Some(WorkerType::Encode) => Self::Encode,
            Some(WorkerType::Aggregated) => Self::Aggregated,
            None => Self::Legacy,
        }
    }

    #[cfg(feature = "ckf-diagnostics")]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Encode => "encode",
            Self::Aggregated => "aggregated",
            Self::Legacy => "legacy",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct PoolDescriptor {
    producer: ProducerIdentity,
    serving_endpoint: EndpointId,
    registrations: Arc<[CanonicalModelRegistration]>,
    query_semantics: KvQuerySemantics,
    pool_roles: Arc<[WorkerRole]>,
}

impl PoolDescriptor {
    pub(crate) fn new(
        producer: ProducerIdentity,
        serving_endpoint: EndpointId,
        registrations: Arc<[CanonicalModelRegistration]>,
        query_semantics: KvQuerySemantics,
        pool_roles: Arc<[WorkerRole]>,
    ) -> Self {
        Self {
            producer,
            serving_endpoint,
            registrations,
            query_semantics,
            pool_roles,
        }
    }

    pub(crate) const fn producer(&self) -> ProducerIdentity {
        self.producer
    }

    pub(crate) const fn pool_id(&self) -> PoolId {
        self.producer.pool_id()
    }

    pub(crate) const fn serving_endpoint(&self) -> &EndpointId {
        &self.serving_endpoint
    }

    pub(crate) fn registrations(&self) -> &[CanonicalModelRegistration] {
        &self.registrations
    }

    pub(crate) const fn query_semantics(&self) -> KvQuerySemantics {
        self.query_semantics
    }

    pub(crate) fn pool_roles(&self) -> &[WorkerRole] {
        &self.pool_roles
    }
}

/// Identity of one Pool Relay runtime.
///
/// `drt_instance_id` identifies the backing Dynamo runtime and can remain stable across an
/// in-process Relay restart. `relay_incarnation` is generated for every [`PoolRelay::start`]
/// and fences producer generations created by different Relay lifetimes.
///
/// [`PoolRelay::start`]: super::PoolRelay::start
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub(crate) struct PoolRelayIdentity {
    drt_instance_id: u64,
    relay_incarnation: u64,
}

impl PoolRelayIdentity {
    pub(crate) const fn new(drt_instance_id: u64, relay_incarnation: u64) -> Self {
        Self {
            drt_instance_id,
            relay_incarnation,
        }
    }

    pub(crate) const fn drt_instance_id(self) -> u64 {
        self.drt_instance_id
    }

    pub(crate) const fn relay_incarnation(self) -> u64 {
        self.relay_incarnation
    }
}

#[derive(Debug)]
struct PoolCatalogSnapshotPools {
    by_id: BTreeMap<PoolId, PoolDescriptor>,
    ordered: OnceLock<Vec<PoolDescriptor>>,
}

impl Clone for PoolCatalogSnapshotPools {
    fn clone(&self) -> Self {
        Self {
            by_id: self.by_id.clone(),
            ordered: OnceLock::new(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct PoolCatalogSnapshot {
    identity: PoolRelayIdentity,
    revision: u64,
    pools: PoolCatalogSnapshotPools,
}

impl PoolCatalogSnapshot {
    pub(crate) fn new(
        identity: PoolRelayIdentity,
        revision: u64,
        pools: Vec<PoolDescriptor>,
    ) -> Self {
        let by_id = pools
            .into_iter()
            .map(|descriptor| (descriptor.pool_id(), descriptor))
            .collect();
        Self {
            identity,
            revision,
            pools: PoolCatalogSnapshotPools {
                by_id,
                ordered: OnceLock::new(),
            },
        }
    }

    pub(crate) fn upsert(&mut self, revision: u64, descriptor: PoolDescriptor) {
        self.revision = revision;
        self.pools.by_id.insert(descriptor.pool_id(), descriptor);
        self.pools.ordered.take();
    }

    pub(crate) fn remove(&mut self, revision: u64, pool_id: PoolId) {
        self.revision = revision;
        self.pools.by_id.remove(&pool_id);
        self.pools.ordered.take();
    }

    pub(crate) fn clear(&mut self, revision: u64) {
        self.revision = revision;
        self.pools.by_id.clear();
        self.pools.ordered.take();
    }

    pub(crate) const fn revision(&self) -> u64 {
        self.revision
    }

    pub(crate) fn pools(&self) -> &[PoolDescriptor] {
        self.pools
            .ordered
            .get_or_init(|| self.pools.by_id.values().cloned().collect())
    }

    #[cfg(test)]
    pub(crate) fn is_materialized(&self) -> bool {
        self.pools.ordered.get().is_some()
    }
}

impl fmt::Debug for PoolCatalogSnapshot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PoolCatalogSnapshot")
            .field("identity", &self.identity)
            .field("revision", &self.revision)
            .field("pools", &self.pools())
            .finish()
    }
}

impl PartialEq for PoolCatalogSnapshot {
    fn eq(&self, other: &Self) -> bool {
        self.identity == other.identity
            && self.revision == other.revision
            && self.pools.by_id == other.pools.by_id
    }
}

impl Eq for PoolCatalogSnapshot {}

impl Serialize for PoolCatalogSnapshot {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        #[derive(Serialize)]
        struct Catalog<'a> {
            drt_instance_id: u64,
            relay_incarnation: u64,
            revision: u64,
            pools: &'a [PoolDescriptor],
        }

        Catalog {
            drt_instance_id: self.identity.drt_instance_id(),
            relay_incarnation: self.identity.relay_incarnation(),
            revision: self.revision,
            pools: self.pools(),
        }
        .serialize(serializer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_model_id_rejects_ambiguous_text() {
        assert_eq!(CanonicalModelId::new(""), Err(CanonicalModelIdError::Empty));
        assert_eq!(
            CanonicalModelId::new(" llama"),
            Err(CanonicalModelIdError::SurroundingWhitespace)
        );
    }

    #[test]
    fn canonical_registration_normalizes_aliases_without_creating_self_alias() {
        let model = CanonicalModelId::new("llama").unwrap();
        let registration = CanonicalModelRegistration::with_target(
            model.clone(),
            ModelTarget::Base {
                base_model: model.clone(),
            },
            vec![
                ModelAlias::new("chat").unwrap(),
                ModelAlias::new("llama").unwrap(),
                ModelAlias::new("chat").unwrap(),
            ],
        );

        assert_eq!(registration.model(), &model);
        assert_eq!(registration.aliases(), &[ModelAlias::new("chat").unwrap()]);
    }

    #[test]
    fn query_semantics_reject_zero_block_size_and_select_hash_pipeline() {
        assert_eq!(
            KvQuerySemantics::new(0, KvQueryHashFormat::DynamoStandardV1),
            Err(KvQuerySemanticsError::ZeroBlockSize)
        );

        let standard = KvQueryHashFormat::from_lookahead_tokens(0).unwrap();
        let eagle = KvQueryHashFormat::from_lookahead_tokens(1).unwrap();
        assert_eq!(
            KvQueryHashFormat::from_lookahead_tokens(3),
            Err(KvQuerySemanticsError::UnsupportedHashLookahead(3))
        );
        assert_eq!(standard, KvQueryHashFormat::DynamoStandardV1);
        assert_eq!(eagle, KvQueryHashFormat::DynamoEagleV1);
        assert_eq!(standard.identity_version(), 1);
        assert_eq!(eagle.identity_version(), 2);
    }
}
