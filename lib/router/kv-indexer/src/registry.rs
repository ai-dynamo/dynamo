// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

/// A partition's indexer and the block size it was created for.
pub struct IndexerEntry {
    pub indexer: Indexer,
    pub block_size: u32,
}

/// Why a claim could not hand out a partition's indexer.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum IndexClaimError {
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
        _lifecycle: &LifecycleGuard<'_>,
        key: &RoutingPartitionId,
        block_size: u32,
    ) -> Result<Indexer, IndexClaimError> {
        let _publication = self.publication.lock();
        self.claim_locked(key, block_size)
    }

    /// Validate and publish a recovery batch as one operation against all creators.
    /// A rejected batch leaves no new partitions behind for the next peer attempt.
    pub fn claim_all(
        &self,
        _lifecycle: &LifecycleGuard<'_>,
        partitions: &[(RoutingPartitionId, u32)],
    ) -> Result<Vec<Indexer>, IndexClaimError> {
        let _publication = self.publication.lock();
        let mut sizes = std::collections::HashMap::with_capacity(partitions.len());
        for (key, requested) in partitions {
            let existing = sizes
                .insert(key, *requested)
                .or_else(|| self.block_size(key));
            if let Some(existing) = existing
                && existing != *requested
            {
                return Err(IndexClaimError::BlockSizeMismatch {
                    model_name: key.model_name.clone(),
                    routing_group: key.routing_group.clone(),
                    existing,
                    requested: *requested,
                });
            }
        }
        partitions
            .iter()
            .map(|(key, size)| self.claim_locked(key, *size))
            .collect()
    }

    fn claim_locked(
        &self,
        key: &RoutingPartitionId,
        block_size: u32,
    ) -> Result<Indexer, IndexClaimError> {
        let policy = self.policy.lock().clone();
        let entry = self.indexers.entry(key.clone()).or_insert_with(|| {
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
            }
        });
        if entry.block_size != block_size {
            return Err(IndexClaimError::BlockSizeMismatch {
                model_name: key.model_name.clone(),
                routing_group: key.routing_group.clone(),
                existing: entry.block_size,
                requested: block_size,
            });
        }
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
