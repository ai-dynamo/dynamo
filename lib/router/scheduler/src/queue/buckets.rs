// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::overlap::OverlapSignals;
use crate::prefill_buckets::{PrefillBuckets, worker_group};
use std::sync::atomic::AtomicUsize;

/// Actor-owned borrowing state. The slot tracker remains the authority for booking lifetime.
pub(super) struct BucketQueue {
    policy: Arc<PrefillBuckets>,
    waiting: HashMap<String, Arc<AtomicUsize>>,
    borrowed: RefCell<FxHashMap<WorkerWithDpRank, SchedulerBookingDescriptor>>,
}

pub(super) struct BucketHome {
    pub(super) group: String,
    is_default: bool,
}

pub(super) struct BucketWait {
    pub(super) home: BucketHome,
    pub(super) dispatch: RefCell<Option<BucketDispatch>>,
    count: Arc<AtomicUsize>,
    wake: Arc<CapacityUpdates>,
}

impl Drop for BucketWait {
    fn drop(&mut self) {
        // Expiry and cancellation can make a group lendable without freeing a worker.
        if self.count.fetch_sub(1, AtomicOrdering::Relaxed) == 1 && !self.home.is_default {
            self.wake.record(None);
        }
    }
}

#[derive(Default)]
pub(super) struct BucketDispatch {
    pub(super) ranks: FxHashSet<WorkerWithDpRank>,
    pub(super) borrowed: bool,
    pub(super) has_compatible_rank: bool,
}

impl BucketHome {
    pub(super) fn classify<C: WorkerConfigLike>(
        policy: &PrefillBuckets,
        request: &SchedulingRequest,
        cache_known: bool,
        workers: &HashMap<WorkerId, C>,
        eligibility: RoutingEligibility<'_>,
        block_size: u32,
    ) -> BucketHome {
        let matching = policy.matching_group(request.isl_tokens, || {
            if !cache_known || request.isl_tokens == 0 {
                return None;
            }
            let mut best = None;
            eligibility.for_each_eligible_worker_rank(workers, |rank, config| {
                if worker_group(config.taints()) == Some(policy.default_group()) {
                    let blocks = request
                        .overlap
                        .tier_overlap_blocks
                        .device
                        .get(&rank)
                        .copied()
                        .unwrap_or_default();
                    let tokens = blocks
                        .saturating_mul(block_size as usize)
                        .min(request.isl_tokens);
                    best = Some(best.unwrap_or(0).max(tokens));
                }
            });
            best.map(|tokens| tokens as f64 / request.isl_tokens as f64)
        });
        BucketHome {
            group: matching
                .unwrap_or_else(|| policy.default_group())
                .to_owned(),
            is_default: matching.is_none(),
        }
    }
}

impl BucketQueue {
    pub(super) fn new(policy: Arc<PrefillBuckets>) -> Self {
        Self {
            policy,
            waiting: HashMap::new(),
            borrowed: RefCell::new(FxHashMap::default()),
        }
    }

    pub(super) fn wait(&mut self, home: BucketHome, wake: Arc<CapacityUpdates>) -> BucketWait {
        let count = self.waiting.entry(home.group.clone()).or_default().clone();
        count.fetch_add(1, AtomicOrdering::Relaxed);
        BucketWait {
            home,
            dispatch: RefCell::new(None),
            count,
            wake,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan<C: WorkerConfigLike, P: SequencePublisher + 'static>(
        &self,
        home: &BucketHome,
        request: &SchedulingRequest,
        overlap: &OverlapSignals,
        workers: &HashMap<WorkerId, C>,
        base: RoutingEligibility<'_>,
        eligibility: RoutingEligibility<'_>,
        slots: &ActorSlots<P>,
        class: &PolicyClassConfig,
        now: Instant,
    ) -> Option<BucketDispatch> {
        let loads = slots.worker_load_reader(now);
        let may_borrow = home.is_default && request.mode.is_tracked() && self.policy.can_borrow();
        let mut default_busy = f64::INFINITY;
        let mut has_primary = false;
        let mut known = true;
        if may_borrow {
            // Count compatible ranks even when the host currently sheds them for load.
            base.for_each_eligible_worker_rank(workers, |rank, config| {
                if worker_group(config.taints()) != Some(home.group.as_str()) {
                    return;
                }
                has_primary = true;
                match (loads.get(rank), config.max_num_batched_tokens()) {
                    (Some(load), Some(budget)) if budget != 0 => {
                        default_busy =
                            default_busy.min(load.active_prefill_tokens as f64 / budget as f64);
                    }
                    _ => known = false,
                }
            });
        }
        let borrow = has_primary && known && self.policy.can_borrow_at(default_busy);
        let mut plan = BucketDispatch {
            borrowed: borrow,
            ..BucketDispatch::default()
        };
        let mut has_room = false;
        eligibility.for_each_eligible_worker_rank(workers, |rank, config| {
            let Some(group) = worker_group(config.taints()) else {
                return;
            };
            if !borrow {
                if group == home.group {
                    plan.ranks.insert(rank);
                    let load = loads.get(rank).unwrap_or_default();
                    has_room |= if class.queueing_enabled() {
                        class
                            .busy_thresholds
                            .has_room(&load, WorkerCapacity::of(config))
                    } else {
                        config
                            .max_num_batched_tokens()
                            .is_none_or(|budget| load.active_prefill_tokens as u64 <= budget)
                    };
                }
                return;
            }
            if !self
                .policy
                .default_busy_threshold(group)
                .is_some_and(|limit| default_busy > limit)
                || self
                    .waiting
                    .get(group)
                    .is_some_and(|count| count.load(AtomicOrdering::Relaxed) != 0)
                || self
                    .borrowed
                    .borrow()
                    .get(&rank)
                    .is_some_and(|booking| slots.has_prefill_booking(booking))
            {
                return;
            }
            let (Some(mut load), Some(budget)) = (loads.get(rank), config.max_num_batched_tokens())
            else {
                return;
            };
            let cached = overlap
                .effective_cached_tokens
                .get(&rank)
                .copied()
                .unwrap_or_default();
            let effective = effective_prefill_tokens(request.isl_tokens, cached);
            load.active_prefill_tokens = load.active_prefill_tokens.saturating_add(effective);
            let has_limit = class.busy_thresholds.prefill_busy_threshold().is_some()
                || class
                    .busy_thresholds
                    .prefill_busy_threshold_frac()
                    .is_some();
            if budget != 0
                && class
                    .busy_thresholds
                    .has_room(&load, WorkerCapacity::of(config))
                && (has_limit || load.active_prefill_tokens as u64 <= budget)
            {
                plan.ranks.insert(rank);
            }
        });
        if !borrow && plan.ranks.is_empty() {
            plan.has_compatible_rank = base.any_eligible_worker_rank(workers, |_, config| {
                worker_group(config.taints()) == Some(home.group.as_str())
            });
        }
        let ready = if borrow {
            !plan.ranks.is_empty()
        } else {
            // An empty compatible group should preserve the scheduler's error path.
            has_room || plan.ranks.is_empty()
        };
        ready.then_some(plan)
    }

    pub(super) fn book(&self, booking: SchedulerBookingDescriptor) {
        self.borrowed.borrow_mut().insert(booking.worker, booking);
    }

    pub(super) fn reap<P: SequencePublisher + 'static>(&self, slots: &ActorSlots<P>) {
        self.borrowed
            .borrow_mut()
            .retain(|_, booking| slots.has_prefill_booking(booking));
    }
}
