// SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One indexer per routing partition, created on demand with the registry's policy and
//! metrics, plus the readiness signal consumers wait on before trusting lookups.
//!
//! Two creation paths exist because two callers have different contracts. A worker
//! registration *claims* an indexer under the lifecycle lock, so a concurrent removal of
//! an empty indexer cannot race the claim, and a block-size mismatch is the caller's
//! error. Peer recovery claims a batch atomically after validating all partition sizes.
//! An embedding host can *get or create* one, where a mismatch is only logged.

use std::sync::Arc;

use dashmap::DashMap;
use dashmap::mapref::one::Ref;
use parking_lot::Mutex;
use tokio::sync::watch;

use crate::backend::{Indexer, IndexerPolicy, create_indexer_with_policy};
use crate::metrics::KvIndexerMetrics;
use dynamo_router_protocol::identity::RoutingPartitionId;

/// A partition's indexer and block hashing geometry.
pub struct IndexerEntry {
    pub indexer: Indexer,
    pub block_size: u32,
    pub hash_lookahead_tokens: Option<u32>,
}

/// Why a claim could not hand out a partition's indexer.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum IndexClaimError {
    #[error(
        "hash lookahead mismatch for model={model_name} routing_group={routing_group}: existing={existing}, requested={requested}"
    )]
    HashLookaheadMismatch {
        model_name: String,
        routing_group: String,
        existing: u32,
        requested: u32,
    },
    #[error(
        "block_size mismatch for model={model_name} routing_group={routing_group}: existing={existing}, requested={requested}"
    )]
    BlockSizeMismatch {
        model_name: String,
        routing_group: String,
        existing: u32,
        requested: u32,
    },
}

/// Proof that the caller holds the indexer lifecycle lock; see [`IndexRegistry::lock_lifecycle`].
pub struct LifecycleGuard<'a> {
    _guard: tokio::sync::MutexGuard<'a, ()>,
}

pub struct IndexRegistry {
    indexers: DashMap<RoutingPartitionId, IndexerEntry>,
    /// Serializes indexer claims against empty-indexer removal.
    lifecycle: tokio::sync::Mutex<()>,
    /// Serializes publication by every creation path. Never held across an await.
    publication: Mutex<()>,
    num_threads: usize,
    metrics: Arc<KvIndexerMetrics>,
    policy: Mutex<IndexerPolicy>,
    ready_tx: watch::Sender<bool>,
    ready_rx: watch::Receiver<bool>,
    retain_empty_indexers: bool,
}

impl IndexRegistry {
    pub fn new(num_threads: usize, metrics: Arc<KvIndexerMetrics>) -> Self {
        let (ready_tx, ready_rx) = watch::channel(false);
        Self {
            indexers: DashMap::new(),
            lifecycle: tokio::sync::Mutex::new(()),
            publication: Mutex::new(()),
            num_threads,
            metrics,
            policy: Mutex::new(IndexerPolicy::event_driven()),
            ready_tx,
            ready_rx,
            retain_empty_indexers: false,
        }
    }

    /// Keep an indexer when its last worker leaves; schedulers that hold the indexer
    /// across worker updates want this.
    pub fn with_retained_indexers(mut self) -> Self {
        self.retain_empty_indexers = true;
        self
    }

    /// The policy new indexers are created with; existing indexers keep theirs.
    pub fn set_indexer_policy(&self, policy: IndexerPolicy) {
        *self.policy.lock() = policy;
    }

    pub fn signal_ready(&self) {
        let _ = self.ready_tx.send(true);
    }

    pub fn ready_rx(&self) -> watch::Receiver<bool> {
        self.ready_rx.clone()
    }

    /// Number of partitions with an indexer.
    pub fn len(&self) -> usize {
        self.indexers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.indexers.is_empty()
    }

    pub fn contains(&self, key: &RoutingPartitionId) -> bool {
        self.indexers.contains_key(key)
    }

    /// Take the lifecycle lock. Hold it across a [`claim`](Self::claim) and whatever
    /// bookkeeping must not interleave with an empty-indexer removal.
    pub async fn lock_lifecycle(&self) -> LifecycleGuard<'_> {
        LifecycleGuard {
            _guard: self.lifecycle.lock().await,
        }
    }

    /// Create the partition's indexer if needed and hand it out, under the lifecycle
    /// lock the caller holds. A different block size than the existing indexer's is an
    /// error; nothing is created or changed in that case.
    pub fn claim(
        &self,
        lifecycle: &LifecycleGuard<'_>,
        key: &RoutingPartitionId,
        block_size: u32,
    ) -> Result<Indexer, IndexClaimError> {
        self.claim_with_hash_lookahead(lifecycle, key, block_size, 0)
    }

    /// Claim a partition with the engine's block hashing geometry.
    pub fn claim_with_hash_lookahead(
        &self,
        _lifecycle: &LifecycleGuard<'_>,
        key: &RoutingPartitionId,
        block_size: u32,
        hash_lookahead_tokens: u32,
    ) -> Result<Indexer, IndexClaimError> {
        let _publication = self.publication.lock();
        self.claim_locked(key, block_size, hash_lookahead_tokens)
    }

    /// Validate and publish a recovery batch as one operation against all creators.
    /// A rejected batch leaves no new partitions behind for the next peer attempt.
    pub fn claim_all(
        &self,
        lifecycle: &LifecycleGuard<'_>,
        partitions: &[(RoutingPartitionId, u32)],
    ) -> Result<Vec<Indexer>, IndexClaimError> {
        let partitions: Vec<_> = partitions
            .iter()
            .map(|(key, size)| (key.clone(), *size, 0))
            .collect();
        self.claim_all_with_hash_lookahead(lifecycle, &partitions)
    }

    /// Recover partitions while preserving their block hashing geometry.
    pub fn claim_all_with_hash_lookahead(
        &self,
        _lifecycle: &LifecycleGuard<'_>,
        partitions: &[(RoutingPartitionId, u32, u32)],
    ) -> Result<Vec<Indexer>, IndexClaimError> {
        let _publication = self.publication.lock();
        let mut geometry = std::collections::HashMap::with_capacity(partitions.len());
        for (key, block_size, lookahead) in partitions {
            let existing = geometry
                .insert(key, (*block_size, Some(*lookahead)))
                .or_else(|| {
                    self.indexers
                        .get(key)
                        .map(|entry| (entry.block_size, entry.hash_lookahead_tokens))
                });
            if let Some((existing_size, existing_lookahead)) = existing {
                Self::validate_geometry(
                    key,
                    existing_size,
                    existing_lookahead,
                    *block_size,
                    *lookahead,
                )?;
            }
        }
        partitions
            .iter()
            .map(|(key, size, lookahead)| self.claim_locked(key, *size, *lookahead))
            .collect()
    }

    fn validate_geometry(
        key: &RoutingPartitionId,
        existing_size: u32,
        existing_lookahead: Option<u32>,
        block_size: u32,
        lookahead: u32,
    ) -> Result<(), IndexClaimError> {
        if existing_size != block_size {
            return Err(IndexClaimError::BlockSizeMismatch {
                model_name: key.model_name.clone(),
                routing_group: key.routing_group.clone(),
                existing: existing_size,
                requested: block_size,
            });
        }
        if let Some(existing_lookahead) = existing_lookahead
            && existing_lookahead != lookahead
        {
            return Err(IndexClaimError::HashLookaheadMismatch {
                model_name: key.model_name.clone(),
                routing_group: key.routing_group.clone(),
                existing: existing_lookahead,
                requested: lookahead,
            });
        }
        Ok(())
    }

    fn claim_locked(
        &self,
        key: &RoutingPartitionId,
        block_size: u32,
        hash_lookahead_tokens: u32,
    ) -> Result<Indexer, IndexClaimError> {
        let policy = self.policy.lock().clone();
        let mut entry = self.indexers.entry(key.clone()).or_insert_with(|| {
            tracing::info!(
                model_name = %key.model_name,
                routing_group = %key.routing_group,
                block_size,
                "Creating new indexer"
            );
            IndexerEntry {
                indexer: create_indexer_with_policy(
                    block_size,
                    self.num_threads,
                    self.metrics.clone(),
                    &policy,
                ),
                block_size,
                hash_lookahead_tokens: Some(hash_lookahead_tokens),
            }
        });
        Self::validate_geometry(
            key,
            entry.block_size,
            entry.hash_lookahead_tokens,
            block_size,
            hash_lookahead_tokens,
        )?;
        entry.hash_lookahead_tokens = Some(hash_lookahead_tokens);
        Ok(entry.indexer.clone())
    }

    /// Remove the partition's indexer when nothing names it any more, under the
    /// lifecycle lock; `in_use` is evaluated while the lock is held. A registry built
    /// with retained indexers never removes.
    pub async fn release_if_unused(&self, key: &RoutingPartitionId, in_use: impl FnOnce() -> bool) {
        if self.retain_empty_indexers {
            return;
        }
        let _lifecycle = self.lifecycle.lock().await;
        if in_use() {
            return;
        }
        let _publication = self.publication.lock();
        self.indexers.remove(key);
    }

    pub fn get_indexer(
        &self,
        key: &RoutingPartitionId,
    ) -> Option<Ref<'_, RoutingPartitionId, IndexerEntry>> {
        self.indexers.get(key)
    }

    /// The partition's indexer handle, if it has one. Clones the handle so no shard
    /// guard outlives the call.
    pub fn indexer(&self, key: &RoutingPartitionId) -> Option<Indexer> {
        self.indexers.get(key).map(|entry| entry.indexer.clone())
    }

    pub fn block_size(&self, key: &RoutingPartitionId) -> Option<u32> {
        self.indexers.get(key).map(|entry| entry.block_size)
    }

    /// An embedding host asks for the
    /// partition's indexer and gets one created with the registry's policy if none
    /// exists. A block-size mismatch is logged, not rejected.
    pub fn get_or_create_indexer(&self, key: RoutingPartitionId, block_size: u32) -> Indexer {
        // Existing lookups need no publication lock. Recheck after locking before
        // inserting, since a recovery claim or another creator may have won.
        if let Some(entry) = self.indexers.get(&key) {
            Self::warn_size_mismatch(&key, entry.block_size, block_size);
            return entry.indexer.clone();
        }
        let _publication = self.publication.lock();
        let policy = self.policy.lock().clone();
        let entry = self.indexers.entry(key.clone()).or_insert_with(|| {
            tracing::info!(
                model_name = %key.model_name,
                routing_group = %key.routing_group,
                block_size,
                "Creating indexer from recovery dump"
            );
            IndexerEntry {
                indexer: create_indexer_with_policy(
                    block_size,
                    self.num_threads,
                    self.metrics.clone(),
                    &policy,
                ),
                block_size,
                hash_lookahead_tokens: None,
            }
        });
        Self::warn_size_mismatch(&key, entry.block_size, block_size);
        entry.indexer.clone()
    }

    fn warn_size_mismatch(key: &RoutingPartitionId, existing: u32, requested: u32) {
        if existing != requested {
            tracing::warn!(
                model_name = %key.model_name,
                routing_group = %key.routing_group,
                existing_block_size = existing,
                requested_block_size = requested,
                "Block size mismatch for existing indexer"
            );
        }
    }

    /// Give the partition an indexer its host built, in place of one this registry
    /// would create with its own policy and metrics. A partition that already has an
    /// indexer keeps it. Returns the partition's indexer.
    pub fn adopt_indexer(
        &self,
        key: RoutingPartitionId,
        block_size: u32,
        indexer: Indexer,
    ) -> Indexer {
        let _publication = self.publication.lock();
        self.indexers
            .entry(key)
            .or_insert(IndexerEntry {
                indexer,
                block_size,
                hash_lookahead_tokens: None,
            })
            .indexer
            .clone()
    }

    pub fn all_indexers_with_block_size(&self) -> Vec<(RoutingPartitionId, Indexer, u32)> {
        self.indexers
            .iter()
            .map(|entry| {
                (
                    entry.key().clone(),
                    entry.value().indexer.clone(),
                    entry.value().block_size,
                )
            })
            .collect()
    }

    /// Snapshot each partition's handle and hashing geometry together.
    pub fn all_indexers_with_geometry(&self) -> Vec<(RoutingPartitionId, Indexer, u32, u32)> {
        self.indexers
            .iter()
            .map(|entry| {
                (
                    entry.key().clone(),
                    entry.indexer.clone(),
                    entry.block_size,
                    entry.hash_lookahead_tokens.unwrap_or(0),
                )
            })
            .collect()
    }

    /// Whether the partition's map shard can be written right now; tests use it to
    /// prove removal does not hold the shard across an await.
    #[cfg(any(test, feature = "testing"))]
    pub fn shard_is_writable(&self, key: &RoutingPartitionId) -> bool {
        !matches!(
            self.indexers.try_get_mut(key),
            dashmap::try_result::TryResult::Locked
        )
    }
}
