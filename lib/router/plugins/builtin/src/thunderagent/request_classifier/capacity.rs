// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use dynamo_kv_router::plugins::request_classifier::DecodePoolCapacity;
use dynamo_kv_router::plugins::*;

/// Cached per-worker program-retention capacity derived from model deployment cards.
static NEXT_SNAPSHOT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
pub struct WorkerCapacitySnapshot {
    id: u64,
    capacities: HashMap<WorkerWithDpRank, usize>,
    live_workers: Option<HashSet<WorkerWithDpRank>>,
    /// The decode pool behind a disaggregated prefill hop, when it is known.
    decode_pool: Option<DecodePoolCapacity>,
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
            decode_pool: None,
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

    /// Attach the decode pool a prefill hop's requests go on to, so admission and fairness
    /// account for the decode work each request also takes.
    pub fn with_decode_pool(mut self, decode_pool: Option<DecodePoolCapacity>) -> Self {
        self.decode_pool = decode_pool;
        self
    }

    pub(crate) fn decode_pool(&self) -> Option<DecodePoolCapacity> {
        self.decode_pool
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

    /// Subscribe to changes that require a fresh snapshot and a gate recheck.
    fn on_change(&self, _recheck: super::DispatchRecheck) {}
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
