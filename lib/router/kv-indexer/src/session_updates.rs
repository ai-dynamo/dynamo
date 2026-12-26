// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::HashSet,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::prelude::{
    ExternalSequenceBlockHash, KvCacheEventData, ResidencyDomain, RouterEvent, StorageTier,
    WorkerId, WorkerWithDpRank,
};
use crate::{
    ConcurrentRadixTreeCompressed, KvIndexer, KvRouterError, LowerTierIndexers,
    SessionPrefixIndexer, SessionResidencyOwner, ThreadPoolIndexer,
};
use dashmap::{DashMap, mapref::entry::Entry};
use tokio::sync::{mpsc, oneshot};

#[derive(Clone)]
pub struct SessionUpdateSender {
    tx: mpsc::UnboundedSender<SessionUpdateMessage>,
    residency_versions: Arc<ResidencyVersions>,
}

#[derive(Default)]
struct ResidencyVersions {
    next: AtomicU64,
    by_rank: DashMap<WorkerWithDpRank, AtomicU64>,
    lifecycle_by_rank: DashMap<WorkerWithDpRank, AtomicU64>,
    lifecycle_by_rank_tier: DashMap<(WorkerWithDpRank, StorageTier), AtomicU64>,
    lifecycle_by_worker_id: DashMap<WorkerId, AtomicU64>,
}

impl ResidencyVersions {
    fn current(&self, worker: WorkerWithDpRank) -> u64 {
        let rank_version = self
            .by_rank
            .get(&worker)
            .map_or(0, |version| version.load(Ordering::Acquire));
        let worker_version = self
            .lifecycle_by_worker_id
            .get(&worker.worker_id)
            .map_or(0, |version| version.load(Ordering::Acquire));
        rank_version.max(worker_version)
    }

    fn advance(&self, worker: WorkerWithDpRank) {
        let next_version = self.next.fetch_add(1, Ordering::AcqRel) + 1;
        match self.by_rank.entry(worker) {
            Entry::Occupied(entry) => {
                entry.get().store(next_version, Ordering::Release);
            }
            Entry::Vacant(entry) => {
                entry.insert(AtomicU64::new(next_version));
            }
        }
    }

    fn current_lifecycle(&self, worker: WorkerWithDpRank, tier: StorageTier) -> u64 {
        let rank_version = self
            .lifecycle_by_rank
            .get(&worker)
            .map_or(0, |version| version.load(Ordering::Acquire));
        let tier_version = self
            .lifecycle_by_rank_tier
            .get(&(worker, tier))
            .map_or(0, |version| version.load(Ordering::Acquire));
        let worker_version = self
            .lifecycle_by_worker_id
            .get(&worker.worker_id)
            .map_or(0, |version| version.load(Ordering::Acquire));
        rank_version.max(tier_version).max(worker_version)
    }

    fn advance_rank_lifecycle(&self, worker: WorkerWithDpRank) {
        let next_version = self.next.fetch_add(1, Ordering::AcqRel) + 1;
        match self.lifecycle_by_rank.entry(worker) {
            Entry::Occupied(entry) => {
                entry.get().store(next_version, Ordering::Release);
            }
            Entry::Vacant(entry) => {
                entry.insert(AtomicU64::new(next_version));
            }
        }
    }

    fn advance_rank_tier_lifecycle(&self, worker: WorkerWithDpRank, tier: StorageTier) {
        let next_version = self.next.fetch_add(1, Ordering::AcqRel) + 1;
        match self.lifecycle_by_rank_tier.entry((worker, tier)) {
            Entry::Occupied(entry) => {
                entry.get().store(next_version, Ordering::Release);
            }
            Entry::Vacant(entry) => {
                entry.insert(AtomicU64::new(next_version));
            }
        }
    }

    fn advance_worker_lifecycle(&self, worker_id: WorkerId) {
        let next_version = self.next.fetch_add(1, Ordering::AcqRel) + 1;
        match self.lifecycle_by_worker_id.entry(worker_id) {
            Entry::Occupied(entry) => {
                entry.get().store(next_version, Ordering::Release);
            }
            Entry::Vacant(entry) => {
                entry.insert(AtomicU64::new(next_version));
            }
        }
    }
}

enum SessionUpdateMessage {
    Mutation(SessionMutation),
    Flush(oneshot::Sender<()>),
}

pub(super) enum SessionMutation {
    Matched {
        worker: WorkerWithDpRank,
        session_id: String,
        matched_hash: ExternalSequenceBlockHash,
        residency_version: u64,
    },
    Stored {
        worker: WorkerWithDpRank,
        tier: StorageTier,
        session_id: String,
        parent_hash: Option<ExternalSequenceBlockHash>,
        block_hashes: Vec<ExternalSequenceBlockHash>,
        lifecycle_version: u64,
    },
    /// A tier stored blocks without naming a session, such as a device offload to host
    /// memory or a host load-back to the device.
    Inherited {
        worker: WorkerWithDpRank,
        tier: StorageTier,
        block_hashes: Vec<ExternalSequenceBlockHash>,
        lifecycle_version: u64,
    },
    Removed {
        worker: WorkerWithDpRank,
        tier: StorageTier,
        block_hashes: Vec<ExternalSequenceBlockHash>,
    },
    /// `tier` is the one tier a scoped clear resets; `None` resets every tier.
    Cleared {
        worker: WorkerWithDpRank,
        tier: Option<StorageTier>,
    },
    WorkerRemoved {
        worker_id: WorkerId,
    },
}

impl SessionMutation {
    /// Session frontiers follow device events and worker-owned lower tiers. Shared
    /// cache-owner residency is not attributed to a worker rank.
    pub(super) fn from_event(
        event: &RouterEvent,
        targets_primary: bool,
        lifecycle_version: u64,
    ) -> Option<Self> {
        if !targets_primary && event.resolved_residency_domain() != Ok(ResidencyDomain::Worker) {
            return None;
        }
        let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
        let tier = event.storage_tier;
        match &event.event.data {
            KvCacheEventData::Stored(stored) => {
                let block_hashes = stored.blocks.iter().map(|block| block.block_hash).collect();
                match event.session_id.clone() {
                    Some(session_id) => Some(Self::Stored {
                        worker,
                        tier,
                        session_id,
                        parent_hash: stored.parent_hash,
                        block_hashes,
                        lifecycle_version,
                    }),
                    None => Some(Self::Inherited {
                        worker,
                        tier,
                        block_hashes,
                        lifecycle_version,
                    }),
                }
            }
            KvCacheEventData::Removed(removed) => Some(Self::Removed {
                worker,
                tier,
                block_hashes: removed.block_hashes.clone(),
            }),
            KvCacheEventData::Cleared => Some(Self::Cleared {
                worker,
                tier: event.clear_tier,
            }),
        }
    }

    pub(super) fn worker(&self) -> Option<WorkerWithDpRank> {
        match self {
            Self::Matched { worker, .. }
            | Self::Stored { worker, .. }
            | Self::Inherited { worker, .. }
            | Self::Removed { worker, .. }
            | Self::Cleared { worker, .. } => Some(*worker),
            Self::WorkerRemoved { .. } => None,
        }
    }

    pub(super) fn tier(&self) -> Option<StorageTier> {
        match self {
            Self::Stored { tier, .. }
            | Self::Inherited { tier, .. }
            | Self::Removed { tier, .. } => Some(*tier),
            Self::Matched { .. } | Self::Cleared { .. } | Self::WorkerRemoved { .. } => None,
        }
    }

    async fn apply(
        self,
        index: &SessionPrefixIndexer,
        residency_versions: &ResidencyVersions,
        barrier: &ResidencyBarrier,
    ) {
        match self {
            Self::Matched {
                worker,
                session_id,
                matched_hash,
                residency_version,
            } => {
                let is_resident = if residency_versions.current(worker) == residency_version {
                    true
                } else {
                    match barrier
                        .primary
                        .contains_worker_block(worker, matched_hash)
                        .await
                    {
                        Ok(is_resident) => is_resident,
                        Err(error) => {
                            tracing::warn!(%error, %session_id, ?worker, "failed to revalidate session prefix match");
                            false
                        }
                    }
                };
                if !is_resident {
                    return;
                }
                if let Err(error) =
                    index.update_session_from_match(&session_id, worker, matched_hash)
                {
                    tracing::warn!(%error, %session_id, ?worker, "failed to record session prefix match");
                }
            }
            Self::Stored {
                worker,
                tier,
                session_id,
                parent_hash,
                block_hashes,
                lifecycle_version,
            } => {
                if residency_versions.current_lifecycle(worker, tier) != lifecycle_version {
                    return;
                }
                if let Err(error) = index.update_session_from_stored_blocks_in_tier(
                    &session_id,
                    SessionResidencyOwner::Worker(worker),
                    tier,
                    parent_hash,
                    &block_hashes,
                ) {
                    tracing::warn!(%error, %session_id, ?worker, ?tier, "failed to record stored session blocks");
                }
            }
            Self::Inherited {
                worker,
                tier,
                block_hashes,
                lifecycle_version,
            } => {
                if residency_versions.current_lifecycle(worker, tier) != lifecycle_version {
                    return;
                }
                index.inherit_stored_blocks(
                    SessionResidencyOwner::Worker(worker),
                    tier,
                    &block_hashes,
                );
            }
            Self::Removed {
                worker,
                tier,
                block_hashes,
            } => {
                // Versions guard route-time device matches only.
                if tier.is_gpu() {
                    residency_versions.advance(worker);
                }
                index.update_session_from_removed_blocks_in_tier(
                    SessionResidencyOwner::Worker(worker),
                    tier,
                    &block_hashes,
                );
            }
            Self::Cleared { worker, tier } => {
                let owner = SessionResidencyOwner::Worker(worker);
                // Versions guard route-time device matches only.
                if tier.is_none_or(StorageTier::is_gpu) {
                    residency_versions.advance(worker);
                }
                match tier {
                    Some(tier) => index.clear_owner_frontiers_in_tier(owner, tier),
                    None => index.clear_owner_frontiers(owner),
                };
            }
            Self::WorkerRemoved { worker_id } => {
                index.clear_worker_id_frontiers(worker_id);
            }
        }
    }
}

enum PrimaryBarrier {
    Legacy(KvIndexer),
    Concurrent(Arc<ThreadPoolIndexer<ConcurrentRadixTreeCompressed>>),
}

impl PrimaryBarrier {
    async fn wait_for(&self, mutations: &[SessionMutation]) -> Result<(), KvRouterError> {
        match self {
            Self::Legacy(primary) => {
                primary.flush_and_wait().await?;
            }
            Self::Concurrent(primary) => {
                let workers: HashSet<_> = mutations
                    .iter()
                    .filter_map(SessionMutation::worker)
                    .collect();
                for worker in workers {
                    primary.flush_worker_lane_and_wait(worker).await?;
                }
            }
        }
        Ok(())
    }

    async fn contains_worker_block(
        &self,
        worker: WorkerWithDpRank,
        block_hash: ExternalSequenceBlockHash,
    ) -> Result<bool, KvRouterError> {
        match self {
            Self::Legacy(primary) => primary.contains_worker_block(worker, block_hash).await,
            Self::Concurrent(primary) => primary.contains_worker_block(worker, block_hash).await,
        }
    }
}

/// Orders session mutations after the physical indexes they describe: the primary
/// for every worker in a batch, and the lower-tier lane for each `(worker, tier)` a
/// lower-tier mutation names.
struct ResidencyBarrier {
    primary: PrimaryBarrier,
    lower_tier: LowerTierIndexers,
}

impl ResidencyBarrier {
    async fn wait_for(&self, mutations: &[SessionMutation]) -> Result<(), KvRouterError> {
        self.primary.wait_for(mutations).await?;
        let lanes: HashSet<(WorkerWithDpRank, StorageTier)> = mutations
            .iter()
            .filter_map(|mutation| Some((mutation.worker()?, mutation.tier()?)))
            .filter(|(_, tier)| !tier.is_gpu())
            .collect();
        for (worker, tier) in lanes {
            if let Some(indexer) = self.lower_tier.get(tier) {
                indexer.flush_worker_lane_and_wait(worker).await?;
            }
        }
        Ok(())
    }
}

impl SessionUpdateSender {
    pub fn for_legacy(
        index: Arc<SessionPrefixIndexer>,
        primary: KvIndexer,
        lower_tier: LowerTierIndexers,
    ) -> Self {
        Self::spawn(index, PrimaryBarrier::Legacy(primary), lower_tier)
    }

    pub fn for_concurrent(
        index: Arc<SessionPrefixIndexer>,
        primary: Arc<ThreadPoolIndexer<ConcurrentRadixTreeCompressed>>,
        lower_tier: LowerTierIndexers,
    ) -> Self {
        Self::spawn(index, PrimaryBarrier::Concurrent(primary), lower_tier)
    }

    fn spawn(
        index: Arc<SessionPrefixIndexer>,
        primary: PrimaryBarrier,
        lower_tier: LowerTierIndexers,
    ) -> Self {
        let barrier = ResidencyBarrier {
            primary,
            lower_tier,
        };
        let (tx, mut rx) = mpsc::unbounded_channel();
        let residency_versions = Arc::new(ResidencyVersions::default());
        let task_residency_versions = Arc::clone(&residency_versions);
        tokio::spawn(async move {
            while let Some(first) = rx.recv().await {
                // Give event ingestion one turn to enqueue the rest of its current batch.
                tokio::task::yield_now().await;
                let mut mutations = Vec::new();
                let mut flushes = Vec::new();
                match first {
                    SessionUpdateMessage::Mutation(mutation) => mutations.push(mutation),
                    SessionUpdateMessage::Flush(flush) => flushes.push(flush),
                }
                while let Ok(message) = rx.try_recv() {
                    match message {
                        SessionUpdateMessage::Mutation(mutation) => mutations.push(mutation),
                        SessionUpdateMessage::Flush(flush) => flushes.push(flush),
                    }
                }

                if !mutations.is_empty() {
                    match barrier.wait_for(&mutations).await {
                        Ok(()) => {
                            for mutation in mutations {
                                mutation
                                    .apply(&index, &task_residency_versions, &barrier)
                                    .await;
                            }
                        }
                        Err(error) => {
                            tracing::error!(%error, "failed to order session updates after KV residency updates");
                        }
                    }
                }
                for flush in flushes {
                    let _ = flush.send(());
                }
            }
        });
        Self {
            tx,
            residency_versions,
        }
    }

    pub(super) fn residency_version(&self, worker: WorkerWithDpRank) -> u64 {
        self.residency_versions.current(worker)
    }

    pub(super) fn mutation_from_event(
        &self,
        event: &RouterEvent,
        targets_primary: bool,
    ) -> Option<SessionMutation> {
        let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
        SessionMutation::from_event(
            event,
            targets_primary,
            self.residency_versions
                .current_lifecycle(worker, event.storage_tier),
        )
    }

    pub(super) fn enqueue(&self, mutation: SessionMutation) -> Result<(), KvRouterError> {
        // Lifecycle generations advance in ingestion order, so a store ingested after a
        // clear carries the new generation even before the clear itself is applied.
        match &mutation {
            SessionMutation::Cleared { worker, tier: None } => {
                self.residency_versions.advance_rank_lifecycle(*worker);
            }
            SessionMutation::Cleared {
                worker,
                tier: Some(tier),
            } => {
                self.residency_versions
                    .advance_rank_tier_lifecycle(*worker, *tier);
            }
            SessionMutation::WorkerRemoved { worker_id } => {
                self.residency_versions.advance_worker_lifecycle(*worker_id);
            }
            _ => {}
        }
        self.tx
            .send(SessionUpdateMessage::Mutation(mutation))
            .map_err(|_| KvRouterError::IndexerOffline)
    }

    pub(super) async fn flush(&self) -> Result<(), KvRouterError> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(SessionUpdateMessage::Flush(tx))
            .map_err(|_| KvRouterError::IndexerOffline)?;
        rx.await.map_err(|_| KvRouterError::IndexerDroppedRequest)
    }
}
