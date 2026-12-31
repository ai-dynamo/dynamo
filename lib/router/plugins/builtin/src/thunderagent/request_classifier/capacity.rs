// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use dynamo_kv_router::plugins::request_classifier::RequestClassifierContext;
use dynamo_kv_router::plugins::*;
use tokio::time::Instant;

/// Cached per-worker program-retention capacity derived from model deployment cards.
static NEXT_SNAPSHOT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
pub struct WorkerCapacitySnapshot {
    id: u64,
    capacities: HashMap<WorkerWithDpRank, usize>,
    live_workers: Option<HashSet<WorkerWithDpRank>>,
}

impl WorkerCapacitySnapshot {
    /// Build a snapshot from the MDC-backed capacities currently available.
    ///
    /// An empty capacity map is treated as MDC cold start. Use
    /// [`Self::with_live_workers`] to attach the independent discovery view.
    pub fn new(capacities: impl IntoIterator<Item = (WorkerWithDpRank, usize)>) -> Self {
        Self {
            id: NEXT_SNAPSHOT_ID.fetch_add(1, Ordering::Relaxed),
            capacities: capacities.into_iter().collect(),
            live_workers: None,
        }
    }

    /// Attach an authoritative discovery snapshot for worker-removal detection.
    pub fn with_live_workers(
        mut self,
        workers: impl IntoIterator<Item = WorkerWithDpRank>,
    ) -> Self {
        self.live_workers = Some(workers.into_iter().collect());
        self
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.capacities.is_empty()
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn has_usable_capacity(&self) -> bool {
        self.capacities.keys().any(|&worker| self.is_live(worker))
    }

    pub(crate) fn is_live(&self, worker: WorkerWithDpRank) -> bool {
        self.live_workers
            .as_ref()
            .is_none_or(|workers| workers.contains(&worker))
    }

    pub(crate) fn capacity(&self, worker: WorkerWithDpRank) -> Option<usize> {
        self.capacities.get(&worker).copied()
    }

    pub(crate) fn has_liveness(&self) -> bool {
        self.live_workers.is_some()
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (WorkerWithDpRank, usize)> + '_ {
        self.capacities
            .iter()
            .map(|(&worker, &capacity)| (worker, capacity))
    }

    pub(crate) fn live_worker_count(&self) -> usize {
        self.live_workers
            .as_ref()
            .map_or(self.capacities.len(), HashSet::len)
    }
}

impl Default for WorkerCapacitySnapshot {
    fn default() -> Self {
        Self::new(std::iter::empty())
    }
}

/// Supplies a non-blocking cached MDC capacity and discovery snapshot.
pub trait WorkerCapacityProvider: Send + Sync + 'static {
    fn snapshot(&self) -> Arc<WorkerCapacitySnapshot>;

    /// The time the host runs on. A replay drives it; a live router runs on the real clock.
    fn now(&self) -> Instant {
        Instant::now()
    }
}

/// The capacities and the clock of the router that hosts the classifier.
pub(crate) struct HostCapacity(pub(crate) RequestClassifierContext);

impl WorkerCapacityProvider for HostCapacity {
    fn snapshot(&self) -> Arc<WorkerCapacitySnapshot> {
        // The host changes the block size when it rebuilds the worker pool.
        let block_size = u64::from(self.0.block_size());
        let workers = self.0.workers();
        let live_workers = workers.iter().map(|worker| worker.worker());
        let capacities = workers.iter().filter_map(|worker| {
            let total_kv_blocks = worker.total_kv_blocks()?;
            let capacity = total_kv_blocks.saturating_mul(block_size);
            Some((
                worker.worker(),
                usize::try_from(capacity).unwrap_or(usize::MAX),
            ))
        });
        Arc::new(WorkerCapacitySnapshot::new(capacities).with_live_workers(live_workers))
    }

    fn now(&self) -> Instant {
        self.0.now()
    }
}

impl<F> WorkerCapacityProvider for F
where
    F: Fn() -> Arc<WorkerCapacitySnapshot> + Send + Sync + 'static,
{
    fn snapshot(&self) -> Arc<WorkerCapacitySnapshot> {
        self()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguishes_missing_capacity_from_worker_removal() {
        let worker_with_card = WorkerWithDpRank::new(1, 0);
        let live_without_card = WorkerWithDpRank::new(2, 0);
        let removed = WorkerWithDpRank::new(3, 0);
        let snapshot = WorkerCapacitySnapshot::new([(worker_with_card, 1_000)])
            .with_live_workers([worker_with_card, live_without_card]);

        assert!(snapshot.capacities.contains_key(&worker_with_card));
        assert!(!snapshot.capacities.contains_key(&live_without_card));
        assert!(snapshot.is_live(live_without_card));
        assert!(!snapshot.is_live(removed));
    }
}
