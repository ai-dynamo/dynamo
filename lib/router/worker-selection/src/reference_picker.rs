// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The reference selector's picker: the lowest cost with uniformly random tie-breaks at any
//! temperature that is not finite and positive, and a softmax sample over the costs at a
//! positive one, drawing from a seeded RNG when parity tests and benchmarks ask for replayable
//! picks.

use std::sync::Arc;

use parking_lot::{Mutex, MutexGuard};

use dynamo_router_protocol::worker::WorkerWithDpRank;

use crate::softmax_picker::{is_greedy, softmax_sample_index};

pub struct DefaultWorkerPicker {
    // Preserve the reference selector's Sync contract. Lowest-cost picks never lock it.
    softmax_scratch: Mutex<SoftmaxScratch>,
    deterministic_rng: Option<Arc<Mutex<fastrand::Rng>>>,
}

#[derive(Default)]
struct SoftmaxScratch {
    entries: Vec<(WorkerWithDpRank, f64)>,
    probabilities: Vec<f64>,
}

impl Default for DefaultWorkerPicker {
    fn default() -> Self {
        Self::new()
    }
}

impl DefaultWorkerPicker {
    /// A picker drawing from the thread-local RNG.
    pub fn new() -> Self {
        Self::with_rng(None)
    }

    /// A picker drawing from `rng` when given, so ties and samples replay.
    pub fn with_rng(deterministic_rng: Option<Arc<Mutex<fastrand::Rng>>>) -> Self {
        Self {
            softmax_scratch: Mutex::default(),
            deterministic_rng,
        }
    }

    /// The seeded RNG, for a selector that clones it and keeps drawing from the same one.
    pub fn rng(&self) -> Option<&Arc<Mutex<fastrand::Rng>>> {
        self.deterministic_rng.as_ref()
    }

    /// Whether picks draw from a seeded RNG. Callers then offer candidates in a fixed order.
    pub fn is_deterministic(&self) -> bool {
        self.deterministic_rng.is_some()
    }

    /// Start a pick: offer every candidate's cost, then finish. A `temperature` that is not
    /// finite and positive takes the lowest cost, breaking ties uniformly at random as they
    /// arrive, as `SoftmaxPicker` does; a positive one samples a softmax over every offered cost.
    pub fn begin(&self, temperature: f64) -> DefaultPick<'_> {
        DefaultPick {
            rng: self.deterministic_rng.as_ref().map(|rng| rng.lock()),
            mode: if is_greedy(temperature) {
                PickMode::Lowest {
                    best_worker: None,
                    best_cost: f64::INFINITY,
                    tie_count: 0,
                }
            } else {
                let mut scratch = self.softmax_scratch.lock();
                scratch.entries.clear();
                PickMode::Softmax {
                    temperature,
                    scratch,
                }
            },
        }
    }
}

/// One pick in progress; see [`DefaultWorkerPicker::begin`].
pub struct DefaultPick<'p> {
    rng: Option<MutexGuard<'p, fastrand::Rng>>,
    mode: PickMode<'p>,
}

enum PickMode<'p> {
    Lowest {
        best_worker: Option<WorkerWithDpRank>,
        best_cost: f64,
        tie_count: usize,
    },
    Softmax {
        temperature: f64,
        scratch: MutexGuard<'p, SoftmaxScratch>,
    },
}

impl DefaultPick<'_> {
    pub fn offer(&mut self, worker: WorkerWithDpRank, cost: f64) {
        match &mut self.mode {
            PickMode::Lowest {
                best_worker,
                best_cost,
                tie_count,
            } => {
                if cost < *best_cost {
                    *best_worker = Some(worker);
                    *best_cost = cost;
                    *tie_count = 1;
                } else if cost == *best_cost {
                    *tie_count += 1;
                    let draw = match &mut self.rng {
                        Some(rng) => rng.usize(0..*tie_count),
                        None => fastrand::usize(0..*tie_count),
                    };
                    if draw == 0 {
                        *best_worker = Some(worker);
                    }
                }
            }
            PickMode::Softmax { scratch, .. } => scratch.entries.push((worker, cost)),
        }
    }

    /// The picked worker and its cost; `None` when nothing was offered.
    pub fn finish(self) -> Option<(WorkerWithDpRank, f64)> {
        let DefaultPick { rng, mode } = self;
        match mode {
            PickMode::Lowest {
                best_worker,
                best_cost,
                ..
            } => best_worker.map(|worker| (worker, best_cost)),
            PickMode::Softmax {
                temperature,
                mut scratch,
            } => {
                let SoftmaxScratch {
                    entries,
                    probabilities,
                } = &mut *scratch;
                if entries.is_empty() {
                    return None;
                }
                let sample = match rng {
                    Some(mut rng) => rng.f64(),
                    None => fastrand::f64(),
                };
                let row = softmax_sample_index(
                    entries,
                    |(_, cost)| *cost,
                    temperature,
                    sample,
                    probabilities,
                );
                Some(entries[row])
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sample_orders_extreme_finite_costs() {
        let entries = [(0u64, -f64::MAX), (1u64, f64::MAX)];
        let row = softmax_sample_index(&entries, |(_, cost)| *cost, 1.0, 0.6, &mut Vec::new());
        assert_eq!(entries[row].0, 0);
    }

    #[test]
    fn a_temperature_that_is_not_finite_and_positive_takes_the_lowest_cost() {
        let picker = DefaultWorkerPicker::new();
        for temperature in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut pick = picker.begin(temperature);
            pick.offer(WorkerWithDpRank::from_worker_id(0), 2.0);
            pick.offer(WorkerWithDpRank::from_worker_id(1), 1.0);
            pick.offer(WorkerWithDpRank::from_worker_id(2), 3.0);
            let (worker, cost) = pick.finish().unwrap();
            assert_eq!(
                (worker.worker_id, cost),
                (1, 1.0),
                "temperature={temperature}"
            );
        }
    }

    #[test]
    fn lowest_cost_wins_and_ties_replay_with_a_seed() {
        let seeded = |seed| {
            DefaultWorkerPicker::with_rng(Some(Arc::new(Mutex::new(fastrand::Rng::with_seed(
                seed,
            )))))
        };
        let offers = |pick: &mut DefaultPick<'_>| {
            pick.offer(WorkerWithDpRank::from_worker_id(0), 2.0);
            pick.offer(WorkerWithDpRank::from_worker_id(1), 1.0);
            pick.offer(WorkerWithDpRank::from_worker_id(2), 1.0);
            pick.offer(WorkerWithDpRank::from_worker_id(3), f64::NAN);
        };
        let first = seeded(7);
        let mut pick = first.begin(0.0);
        offers(&mut pick);
        let (worker, cost) = pick.finish().unwrap();
        assert_eq!(cost, 1.0);
        assert!(worker.worker_id == 1 || worker.worker_id == 2);
        let again = seeded(7);
        let mut pick = again.begin(0.0);
        offers(&mut pick);
        assert_eq!(pick.finish().unwrap().0, worker);
        assert!(first.begin(0.0).finish().is_none());
        assert!(first.begin(0.5).finish().is_none());
    }
}
