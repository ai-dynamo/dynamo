// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decode placement: a turn goes to a decode worker within the limits the scheduler works out
//! for each worker ([`crate::worker_limits`]). Until it has them, a turn goes to the worker
//! with the least decode load (active decode blocks in tokens plus active prefill tokens),
//! ties by worker id.
//!
//! What runs on each worker, and the class of the turn to place, come from the scheduler's own
//! [`DecodeLedger`]. A pick enters it at once, so the next pick sees it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::RwLock;

use dynamo_kv_router::plugins::worker_selection::*;

use crate::clock::Clock;
use crate::decode_ledger::DecodeLedger;
use crate::plugin::SESSION_SCHEDULER_TYPE;
use crate::worker_limits::SharedLimits;

struct LoadScorer;

impl WorkerScorer for LoadScorer {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::LOAD
    }

    fn score(
        &self,
        request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
    ) -> Result<(), WorkerSelectionPolicyError> {
        let block_size = f64::from(request.block_size());
        for (candidate, cost) in candidates.iter().zip(costs) {
            let load = candidate
                .load()
                .ok_or_else(|| WorkerSelectionPolicyError::failed("worker load unavailable"))?;
            *cost = load.active_prefill_tokens() as f64 + load.decode_cost_blocks() * block_size;
        }
        Ok(())
    }
}

/// What the decode picker did, for the session scheduler's fire counters. Shared through the
/// [`PoolSlot`] with the scheduler beside it.
#[derive(Debug, Default)]
pub struct DecodeCounts {
    pub picks: AtomicU64,
    /// Picks that chose another worker than the least loaded one.
    pub moved: AtomicU64,
    /// Picks outside the class's own workers: filler on a shared worker, or a target class on
    /// one set aside for filler.
    pub overflow: AtomicU64,
    /// Picks that put a worker over its limit (no worker was under it).
    pub over_cap: AtomicU64,
    /// Workers set aside for filler now, and the workers the target classes need.
    pub filler: AtomicU64,
    pub need: AtomicU64,
}

/// What one session scheduler shares with the decode picker registered beside it.
#[derive(Clone)]
struct Shared {
    /// Gone when the scheduler is.
    decode: Weak<DecodeLedger>,
    limits: SharedLimits,
    clock: Clock,
}

/// Where the classifier's factory leaves what the decode picker reads, and the picker's
/// [`DecodeCounts`]: a worker-selection factory gets no classifier context. One per
/// [`crate::register`] call, not a process global. It has an entry per live scheduler: a frontend
/// builds one for each set of decode workers, so there are two while a rollout replaces the
/// workers, and one per model when it serves several. The picker asks the scheduler that sent the
/// request.
#[derive(Clone, Default)]
pub struct PoolSlot {
    /// The newest last.
    from: Arc<RwLock<Vec<Shared>>>,
    counts: Arc<DecodeCounts>,
}

impl PoolSlot {
    /// The decode picker's counts.
    pub fn counts(&self) -> Arc<DecodeCounts> {
        Arc::clone(&self.counts)
    }

    /// Add a new scheduler, and drop those that are gone.
    pub(crate) fn fill(&self, decode: &Arc<DecodeLedger>, limits: SharedLimits, clock: Clock) {
        let mut slot = self.from.write();
        slot.retain(|from| from.decode.strong_count() > 0);
        slot.push(Shared {
            decode: Arc::downgrade(decode),
            limits,
            clock,
        });
    }
}

/// `worker_selection.decode.parameters`: none.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct NoParameters {}

struct DecodePicker {
    slot: PoolSlot,
}

fn least(rows: impl Iterator<Item = (usize, f64, WorkerWithDpRank)>) -> Option<usize> {
    rows.min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.2.cmp(&b.2)))
        .map(|(row, _, _)| row)
}

impl DecodePicker {
    fn count(&self, field: impl Fn(&DecodeCounts) -> &AtomicU64) {
        field(&self.slot.counts).fetch_add(1, Ordering::Relaxed);
    }

    /// The row [`WorkerLimits::pick`] gives, or `None` before the scheduler has limits for
    /// every candidate.
    ///
    /// [`WorkerLimits::pick`]: crate::worker_limits::WorkerLimits::pick
    fn pick_limited(
        &self,
        decode: &DecodeLedger,
        limits: &SharedLimits,
        class: Option<&str>,
        input: WorkerInputView<'_>,
        least_loaded: Option<usize>,
    ) -> Option<usize> {
        let limits = limits.read();
        let class = limits.class_or_default(class);
        let rows: Vec<_> = input
            .candidates()
            .iter()
            .map(|c| {
                let on = decode.turns_on(c.worker());
                let target_on = on.iter().any(|(tags, _)| !limits.is_filler(&tags.class));
                let running = on.iter().map(|(_, n)| n).sum();
                (c.worker(), running, target_on, c.cost())
            })
            .collect();
        let (row, within) = limits.pick(class, &rows)?;
        if Some(row) != least_loaded {
            self.count(|c| &c.moved);
        }
        let open = limits.get(rows[row].0).is_some_and(|l| l.open);
        if open != limits.is_filler(class) {
            self.count(|c| &c.overflow);
        }
        if !within {
            self.count(|c| &c.over_cap);
        }
        Some(row)
    }
}

impl WorkerPicker for DecodePicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::NONE
    }

    fn pick(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        self.count(|c| &c.picks);
        let rows = input.candidates().iter().enumerate();
        let least_loaded = least(rows.map(|(row, c)| (row, c.cost(), c.worker())));
        let slot = self.slot.from.read();
        let mut live = slot
            .iter()
            .rev()
            .filter_map(|from| Some((from, from.decode.upgrade()?)));
        let id = request.info().request_id();
        let sent_by = id.and_then(|id| {
            live.clone()
                .find_map(|(from, decode)| Some((from, decode.class_of(id)?, decode)))
        });
        let limited = match &sent_by {
            Some((from, class, decode)) => {
                self.pick_limited(decode, &from.limits, Some(class), input, least_loaded)
            }
            // No scheduler sent it: the newest one that has limits for these workers.
            None => live.find_map(|(from, decode)| {
                self.pick_limited(&decode, &from.limits, None, input, least_loaded)
            }),
        };
        let row = limited
            .or(least_loaded)
            .ok_or_else(|| WorkerSelectionPolicyError::failed("no eligible worker"))?;
        if let (Some((from, _, decode)), Some(id)) = (&sent_by, id)
            && let Some(picked) = input.candidates().get(row)
        {
            decode.pick(id, picked.worker(), from.clock.now());
        }
        Ok(row)
    }
}

/// Register the decode picker reading `slot`.
pub(crate) fn register_picker(
    registry: &mut RouterPluginRegistry,
    slot: PoolSlot,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    let provider = move |parameters: &WorkerSelectionPolicyParameters| {
        let NoParameters {} = parameters.deserialize()?;
        let slot = slot.clone();
        let factory: WorkerSelectionPolicyFactory = Arc::new(move |context| {
            WorkerSelectionPolicy::new(
                context.worker_type().as_str(),
                vec![Box::new(LoadScorer)],
                Box::new(DecodePicker { slot: slot.clone() }),
            )
        });
        Ok(factory)
    };
    registry.register_worker_selection(SESSION_SCHEDULER_TYPE, Arc::new(provider))
}

#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::testing::{CaseWorker, SelectionCase, registered_policy};

    use super::*;

    fn case(request: &str) -> SelectionCase {
        SelectionCase::new(16, 16)
            .request_id(request)
            .worker(1, CaseWorker::new().active_decode_blocks(1))
            .worker(2, CaseWorker::new().active_decode_blocks(5))
            .worker(3, CaseWorker::new().active_decode_blocks(9))
    }

    /// Wiring: the picker registered beside the scheduler places by the limits that scheduler
    /// works out at its sweeps, not only by load.
    #[tokio::test(start_paused = true)]
    async fn the_registered_picker_places_by_the_schedulers_worker_limits() {
        use dynamo_kv_router::plugins::experimental::dispatch_gate::DispatchHead;
        use dynamo_kv_router::plugins::request_classifier::*;
        use dynamo_kv_router::plugins::testing::{classify, classify_request, with_pools};
        use tokio::time::Instant;

        let mut registry = RouterPluginRegistry::default();
        crate::register(&mut registry).unwrap();
        let rank = |id| WorkerWithDpRank::new(id, 0);
        // Worker 1 has one slot, worker 2 four.
        let context = with_pools(RequestClassifierContext::new(16, Vec::new), move |role| {
            if role != WorkerType::Decode {
                return Vec::new();
            }
            [(1, 1), (2, 4)]
                .map(|(id, slots)| {
                    let capacity =
                        WorkerCapacity::new(None, Some(100_000)).with_max_num_seqs(Some(slots));
                    PoolWorker::new(WorkerInfo::new(rank(id), capacity))
                })
                .into()
        });
        let mut classifier = crate::config::tests::m1_classifier(
            &registry,
            &crate::config::tests::m1_parameters_yaml(),
            context,
        )
        .unwrap();
        let gate = classifier.dispatch_gate().unwrap();
        let picker =
            registered_policy(&registry, SESSION_SCHEDULER_TYPE, "{}", WorkerType::Decode).unwrap();
        let two = |request: &str| {
            SelectionCase::new(16, 16)
                .request_id(request)
                .worker(1, CaseWorker::new().active_decode_blocks(1))
                .worker(2, CaseWorker::new().active_decode_blocks(5))
        };
        assert_eq!(
            case("early").select(&picker).unwrap(),
            rank(1),
            "no sweep yet, so no limits: least loaded"
        );
        // Each classify sweeps and shares the limits; the router then sends the turn.
        for request in ["b0", "b1"] {
            let mut turn = classify_request(100, Some(request), None, None);
            turn.set_policy_class("best_effort");
            classify(classifier.as_mut(), turn).unwrap();
            let head =
                DispatchHead::new(Some(request), None, 1, None, "best_effort", Instant::now());
            gate.dispatched(&head, None);
        }
        // Worker 1 stays the least loaded, but the first pick counts at once and fills it.
        assert_eq!(two("b0").select(&picker).unwrap(), rank(1));
        assert_eq!(
            two("b1").select(&picker).unwrap(),
            rank(2),
            "worker 1 is full"
        );
        // Its turn ends, and the slot is free again.
        classifier
            .on_event(ClassifyEvent::Completed {
                request_id: "b0".to_owned(),
                worker: rank(9),
                context_tokens: Some(100),
                finish_reason: None,
                at: Instant::now(),
            })
            .await;
        assert_eq!(two("b1").select(&picker).unwrap(), rank(1));
    }

    /// A rollout: a second scheduler of the same registration has its own decode workers. Each
    /// request is placed by the scheduler that sent it, while both live and once the first is gone.
    #[tokio::test(start_paused = true)]
    async fn the_picker_follows_a_request_to_the_scheduler_that_sent_it() {
        use dynamo_kv_router::plugins::experimental::dispatch_gate::DispatchHead;
        use dynamo_kv_router::plugins::request_classifier::*;
        use dynamo_kv_router::plugins::testing::{classify, classify_request, with_pools};
        use tokio::time::Instant;

        let mut registry = RouterPluginRegistry::default();
        crate::register(&mut registry).unwrap();
        let picker =
            registered_policy(&registry, SESSION_SCHEDULER_TYPE, "{}", WorkerType::Decode).unwrap();
        let rank = |id| WorkerWithDpRank::new(id, 0);
        // Two workers from `first` on: the first has one slot, the second four.
        let scheduler = |first: u64| {
            let context = with_pools(RequestClassifierContext::new(16, Vec::new), move |role| {
                if role != WorkerType::Decode {
                    return Vec::new();
                }
                [(first, 1), (first + 1, 4)]
                    .map(|(id, slots)| {
                        let capacity =
                            WorkerCapacity::new(None, Some(100_000)).with_max_num_seqs(Some(slots));
                        PoolWorker::new(WorkerInfo::new(rank(id), capacity))
                    })
                    .into()
            });
            let parameters = crate::config::tests::m1_parameters_yaml();
            crate::config::tests::m1_classifier(&registry, &parameters, context).unwrap()
        };
        // The worker for a best effort turn that `scheduler` sent; its first worker looks least
        // loaded.
        let place = |scheduler: &mut Box<dyn RequestClassifier>, first: u64, request: &str| {
            let mut turn = classify_request(100, Some(request), None, None);
            turn.set_policy_class("best_effort");
            classify(scheduler.as_mut(), turn).unwrap();
            let head =
                DispatchHead::new(Some(request), None, 1, None, "best_effort", Instant::now());
            scheduler.dispatch_gate().unwrap().dispatched(&head, None);
            SelectionCase::new(16, 16)
                .request_id(request)
                .worker(first, CaseWorker::new().active_decode_blocks(1))
                .worker(first + 1, CaseWorker::new().active_decode_blocks(5))
                .select(&picker)
                .unwrap()
        };
        let mut old = scheduler(1);
        let mut new = scheduler(11);
        assert_eq!(place(&mut old, 1, "o0"), rank(1));
        assert_eq!(place(&mut new, 11, "n0"), rank(11));
        assert_eq!(place(&mut new, 11, "n1"), rank(12), "worker 11 is full");
        assert_eq!(place(&mut old, 1, "o1"), rank(2), "worker 1 is full");
        drop(old);
        let mut newest = scheduler(21);
        assert_eq!(place(&mut newest, 21, "m0"), rank(21));
        assert_eq!(place(&mut newest, 21, "m1"), rank(22), "worker 21 is full");
        assert_eq!(place(&mut new, 11, "n2"), rank(12));
    }

    /// The picker places by the scheduler's limits, not only by load; before the scheduler has
    /// seen the workers it places on the least loaded one.
    #[test]
    fn the_schedulers_worker_limits_place_when_set() {
        use crate::inputs::DecodeRankLoad;
        use crate::worker_limits::{Batches, Demand, WorkerLimits};
        use tokio::time::Instant;
        let shared = SharedLimits::default();
        let decode = Arc::new(DecodeLedger::default());
        let slot = PoolSlot::default();
        slot.fill(&decode, Arc::clone(&shared), Clock::tokio());
        let counts = slot.counts();
        let mut registry = RouterPluginRegistry::default();
        register_picker(&mut registry, slot).unwrap();
        let p =
            registered_policy(&registry, SESSION_SCHEDULER_TYPE, "{}", WorkerType::Decode).unwrap();
        // Worker 1 decodes three standard turns, worker 2 five best effort ones.
        for (n, c, on) in [(3, "standard", 1), (5, "best_effort", 2)] {
            for i in 0..n {
                let id = format!("{c}{i}");
                decode.admit(&id, "any", c);
                decode.pick(&id, WorkerWithDpRank::new(on, 0), Instant::now());
            }
        }
        decode.admit("b", "any", "best_effort");
        decode.admit("s", "any", "standard");
        let loads = |one, two| {
            SelectionCase::new(16, 16)
                .worker(1, CaseWorker::new().active_decode_blocks(one))
                .worker(2, CaseWorker::new().active_decode_blocks(two))
        };
        let be = loads(3, 5).request_id("b");
        let std = loads(3, 5).request_id("s");
        let picked = |case: &SelectionCase| case.select(&p).unwrap().worker_id;
        assert_eq!(picked(&be), 1, "no worker known yet: least loaded");

        let mut limits = WorkerLimits::new("best_effort".to_owned(), "standard".to_owned());
        let ranks = [1, 2].map(|id| DecodeRankLoad {
            worker: WorkerWithDpRank::new(id, 0),
            kv_tokens: None,
            slots: None,
            classes: Vec::new(),
        });
        let demand = Demand {
            batches: Batches {
                target: 4,
                shared: 3,
                open: 6,
            },
            context: 1,
            filler_context: 1,
            kv_share: 1.0,
            target_wanted: 3,
            filler_wanted: 100,
        };
        limits.step(0.0, &ranks, demand);
        *shared.write() = limits;
        assert_eq!(picked(&be), 2, "the open worker, though more loaded");
        assert_eq!(picked(&std), 1);
        let n = |a: &AtomicU64| a.load(Ordering::Relaxed);
        assert_eq!((n(&counts.moved), n(&counts.overflow)), (1, 0));
        assert_eq!((n(&counts.picks), n(&counts.over_cap)), (3, 0));
        // Both picks count at once.
        assert_eq!(decode.count_on(WorkerWithDpRank::new(1, 0)), 4);
        assert_eq!(decode.count_on(WorkerWithDpRank::new(2, 0)), 6);
        assert!(decode.end("b") && decode.end("s"));
        // A request the ledger does not hold is of the default class.
        assert_eq!(picked(&loads(1, 9).request_id("best_effort0")), 2);
        assert_eq!(picked(&loads(9, 1).request_id("u")), 1);
    }

    #[test]
    fn registers_for_decode_and_checks_parameters() {
        let mut registry = RouterPluginRegistry::default();
        register_picker(&mut registry, PoolSlot::default()).unwrap();
        let with = |parameters| {
            registered_policy(
                &registry,
                SESSION_SCHEDULER_TYPE,
                parameters,
                WorkerType::Decode,
            )
        };
        assert!(with("{}").is_ok());
        assert!(with("hold_before_decode: true").is_err());
    }
}
