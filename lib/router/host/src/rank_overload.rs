// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Router-local backpressure leases for individual data-parallel ranks.

use std::{collections::HashMap, sync::Arc, time::Duration};

use arc_swap::ArcSwapOption;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_scheduler::host::{OverloadedRankProvider, OverloadedRankSet, WorkerConfigLike};
use dynamo_state_sync::runtime_configs::RuntimeConfigWatch;
use parking_lot::Mutex;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

/// Match the whole-worker request-path cooldown in `dynamo-runtime`.
const RANK_OVERLOAD_COOLDOWN: Duration = Duration::from_secs(1);

struct LeaseSnapshot {
    ranks: Arc<OverloadedRankSet>,
    next_expiry: Instant,
}

#[derive(Default)]
struct LeaseState {
    deadlines: HashMap<WorkerWithDpRank, Instant>,
    valid_ranks: OverloadedRankSet,
}

/// A copy-on-write rank set for the per-request selection path.
///
/// Rejections update the mutex-protected deadlines. Ordinary selection reads
/// the immutable snapshot without locking until its earliest lease expires.
pub(crate) struct RankOverloadTracker {
    state: Mutex<LeaseState>,
    snapshot: ArcSwapOption<LeaseSnapshot>,
}

impl RankOverloadTracker {
    pub(crate) fn start(
        mut workers: RuntimeConfigWatch,
        cancellation_token: CancellationToken,
    ) -> Arc<Self> {
        let valid_ranks = configured_ranks(&workers.borrow());
        let tracker = Arc::new(Self {
            state: Mutex::new(LeaseState {
                deadlines: HashMap::new(),
                valid_ranks,
            }),
            snapshot: ArcSwapOption::empty(),
        });
        let weak = Arc::downgrade(&tracker);
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = cancellation_token.cancelled() => break,
                    result = workers.changed() => {
                        if result.is_err() {
                            break;
                        }
                        let Some(tracker) = weak.upgrade() else {
                            break;
                        };
                        let configs = workers.borrow_and_update();
                        let valid_ranks = configured_ranks(&configs);
                        drop(configs);
                        tracker.replace_valid_ranks(valid_ranks);
                    }
                }
            }
        });
        tracker
    }

    pub(crate) fn provider(self: &Arc<Self>) -> OverloadedRankProvider {
        let tracker = Arc::clone(self);
        Arc::new(move || tracker.current())
    }

    pub(crate) fn mark(&self, worker: WorkerWithDpRank) {
        let deadline = Instant::now() + RANK_OVERLOAD_COOLDOWN;
        let mut state = self.state.lock();
        if !state.valid_ranks.contains(&worker) {
            return;
        }
        let membership_changed = state.deadlines.insert(worker, deadline).is_none();
        self.publish(&state, membership_changed);
    }

    fn current(&self) -> Option<Arc<OverloadedRankSet>> {
        let snapshot = self.snapshot.load_full()?;
        let now = Instant::now();
        if snapshot.next_expiry > now {
            return Some(Arc::clone(&snapshot.ranks));
        }

        let mut state = self.state.lock();
        let before = state.deadlines.len();
        state.deadlines.retain(|_, deadline| *deadline > now);
        self.publish(&state, state.deadlines.len() != before);
        self.snapshot
            .load_full()
            .map(|snapshot| Arc::clone(&snapshot.ranks))
    }

    fn replace_valid_ranks(&self, valid_ranks: OverloadedRankSet) {
        let mut state = self.state.lock();
        state.valid_ranks = valid_ranks;
        let before = state.deadlines.len();
        let LeaseState {
            deadlines,
            valid_ranks,
        } = &mut *state;
        deadlines.retain(|worker, _| valid_ranks.contains(worker));
        if state.deadlines.len() != before {
            self.publish(&state, true);
        }
    }

    fn publish(&self, state: &LeaseState, membership_changed: bool) {
        let Some(next_expiry) = state.deadlines.values().min().copied() else {
            self.snapshot.store(None);
            return;
        };
        let ranks = if !membership_changed {
            self.snapshot
                .load_full()
                .map(|snapshot| Arc::clone(&snapshot.ranks))
                .unwrap_or_else(|| Arc::new(state.deadlines.keys().copied().collect()))
        } else {
            Arc::new(state.deadlines.keys().copied().collect())
        };
        self.snapshot
            .store(Some(Arc::new(LeaseSnapshot { ranks, next_expiry })));
    }
}

fn configured_ranks<C: WorkerConfigLike>(configs: &HashMap<u64, C>) -> OverloadedRankSet {
    configs
        .iter()
        .flat_map(|(&worker_id, config)| {
            let start = config.data_parallel_start_rank();
            let end = start.saturating_add(config.data_parallel_size());
            (start..end).map(move |dp_rank| WorkerWithDpRank::new(worker_id, dp_rank))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
    use tokio::sync::watch;

    fn tracker(valid_ranks: impl IntoIterator<Item = WorkerWithDpRank>) -> RankOverloadTracker {
        RankOverloadTracker {
            state: Mutex::new(LeaseState {
                deadlines: HashMap::new(),
                valid_ranks: valid_ranks.into_iter().collect(),
            }),
            snapshot: ArcSwapOption::empty(),
        }
    }

    #[tokio::test]
    async fn a_rank_lease_excludes_only_its_pair_and_expires() {
        tokio::time::pause();
        let rejected = WorkerWithDpRank::new(7, 4);
        let sibling = WorkerWithDpRank::new(7, 5);
        let tracker = tracker([rejected, sibling]);

        tracker.mark(rejected);
        let ranks = tracker.current().expect("rank is leased");
        assert!(ranks.contains(&rejected));
        assert!(!ranks.contains(&sibling));

        tokio::time::advance(RANK_OVERLOAD_COOLDOWN).await;
        assert!(tracker.current().is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn topology_updates_remove_stale_ranks_and_reject_late_marks() {
        let cancellation = CancellationToken::new();
        let (configs_tx, configs_rx) = watch::channel(HashMap::from([
            (7, ModelRuntimeConfig::default()),
            (8, ModelRuntimeConfig::default()),
        ]));
        let tracker = RankOverloadTracker::start(configs_rx, cancellation.clone());
        let kept = WorkerWithDpRank::new(7, 0);
        let removed = WorkerWithDpRank::new(8, 0);
        tracker.mark(kept);
        tracker.mark(removed);

        configs_tx
            .send(HashMap::from([(7, ModelRuntimeConfig::default())]))
            .expect("tracker still holds the config receiver");

        for _ in 0..10 {
            if tracker.current().as_deref() == Some(&OverloadedRankSet::from_iter([kept])) {
                break;
            }
            tokio::task::yield_now().await;
        }

        assert_eq!(
            tracker.current().as_deref(),
            Some(&OverloadedRankSet::from_iter([kept]))
        );
        tracker.mark(removed);
        assert_eq!(
            tracker.current().as_deref(),
            Some(&OverloadedRankSet::from_iter([kept])),
            "a refusal arriving after topology removal must stay retired"
        );
        cancellation.cancel();
    }
}
