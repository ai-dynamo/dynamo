// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_events::event::RouterEvent;
use dynamo_router_protocol::worker::{DpRank, WorkerId, WorkerWithDpRank};
use std::future::Future;

use crate::indexer::Indexer;
use crate::membership::PublisherId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryResetReason {
    Lifecycle,
    TreeDumpFailed,
    TargetFault,
}

/// Destination semantics required by worker-local KV recovery.
///
/// Ordinary events complete when the destination queue accepts them. Exact-rank
/// reset and replacement are completion barriers. Targets never provide recovery
/// state themselves; the source remains the worker's exact local indexer.
pub trait RecoveryTarget: Send + Sync + 'static {
    fn admit_event(
        &self,
        publisher_id: PublisherId,
        event: RouterEvent,
    ) -> impl Future<Output = anyhow::Result<()>> + Send;

    fn replace_rank(
        &self,
        publisher_id: PublisherId,
        worker_id: WorkerId,
        dp_rank: DpRank,
        events: Vec<RouterEvent>,
    ) -> impl Future<Output = anyhow::Result<()>> + Send;

    fn reset_rank(
        &self,
        publisher_id: PublisherId,
        worker_id: WorkerId,
        dp_rank: DpRank,
        reason: RecoveryResetReason,
    ) -> impl Future<Output = anyhow::Result<()>> + Send;

    /// Predeclare advertised layouts before these sources can publish attention events.
    fn declare_recurrent_ranks(&self, _workers: &[WorkerWithDpRank]) {}

    /// Allow a source to announce its layout with a checkpoint event.
    fn allow_recurrent_stores(&self, _worker: WorkerWithDpRank) -> anyhow::Result<()> {
        Ok(())
    }

    /// Unlist layouts after their sources are stopped and attention resets have completed.
    fn retire_recurrent_ranks(
        &self,
        _workers: &[WorkerWithDpRank],
    ) -> impl Future<Output = ()> + Send {
        async {}
    }

    /// Mark a source's initial recovery attempt complete when it did not install a tree dump.
    /// Targets that batch cold-start replacements use this to close the initial recovery wave.
    fn complete_initial_recovery(
        &self,
        _worker_id: WorkerId,
        _dp_rank: DpRank,
    ) -> impl Future<Output = ()> + Send {
        async {}
    }
}

#[derive(Clone)]
pub(crate) struct IndexerRecoveryTarget {
    indexer: Indexer,
}

impl IndexerRecoveryTarget {
    pub(crate) fn new(indexer: Indexer) -> Self {
        Self { indexer }
    }
}

impl RecoveryTarget for IndexerRecoveryTarget {
    fn declare_recurrent_ranks(&self, workers: &[WorkerWithDpRank]) {
        self.indexer.declare_recurrent_layouts(workers);
    }

    fn allow_recurrent_stores(&self, worker: WorkerWithDpRank) -> anyhow::Result<()> {
        self.indexer
            .allow_recurrent_stores(worker)
            .map_err(Into::into)
    }

    async fn retire_recurrent_ranks(&self, workers: &[WorkerWithDpRank]) {
        if let Err(error) = self.indexer.retire_local_recurrent_layouts(workers).await {
            tracing::error!(%error, "Failed to retire departed recurrent layouts");
        }
    }

    async fn admit_event(
        &self,
        _publisher_id: PublisherId,
        event: RouterEvent,
    ) -> anyhow::Result<()> {
        self.indexer
            .try_apply_event(event)
            .await
            .map_err(Into::into)
    }

    async fn replace_rank(
        &self,
        publisher_id: PublisherId,
        worker_id: WorkerId,
        dp_rank: DpRank,
        events: Vec<RouterEvent>,
    ) -> anyhow::Result<()> {
        self.reset_rank(
            publisher_id,
            worker_id,
            dp_rank,
            RecoveryResetReason::Lifecycle,
        )
        .await?;
        // The replay returns once the dump's recurrent checkpoints are
        // applied. A checkpoint lane that fails is reported here, before
        // the caller takes the dump's cursor.
        self.indexer.replay_dump(events).await.map_err(Into::into)
    }

    async fn reset_rank(
        &self,
        _publisher_id: PublisherId,
        worker_id: WorkerId,
        dp_rank: DpRank,
        _reason: RecoveryResetReason,
    ) -> anyhow::Result<()> {
        self.indexer
            .reset_worker_dp_rank_and_wait(worker_id, dp_rank)
            .await
            .map_err(Into::into)
    }
}
