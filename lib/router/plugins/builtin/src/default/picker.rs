// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Minimum-cost selection, tie-breaking, and temperature sampling of scored candidates.

use dynamo_kv_router::plugins::worker_selection::*;
use parking_lot::Mutex;
use std::cell::Cell;
use std::sync::Arc;

pub(crate) fn sample_minimum<T: PartialOrd>(
    costs: impl Iterator<Item = (usize, T)>,
    mut best_cost: T,
    mut sample: impl FnMut(usize) -> usize,
) -> Option<usize> {
    let mut best = None;
    let mut ties = 0;
    for (row, cost) in costs {
        if cost < best_cost {
            best = Some(row);
            best_cost = cost;
            ties = 1;
        } else if cost == best_cost {
            ties += 1;
            if sample(ties) == 0 {
                best = Some(row);
            }
        }
    }
    best
}

fn softmax_sample_index<T>(
    entries: &[T],
    cost: impl Fn(&T) -> f64,
    temperature: f64,
    sample: f64,
    probabilities: &mut Vec<f64>,
) -> usize {
    assert!(!entries.is_empty(), "Empty entries for softmax sampling");
    debug_assert_ne!(temperature, 0.0);

    let (min_cost, max_cost) = entries
        .iter()
        .map(&cost)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), cost| {
            (lo.min(cost), hi.max(cost))
        });

    probabilities.clear();
    if min_cost == max_cost {
        probabilities.resize(entries.len(), 1.0 / entries.len() as f64);
    } else {
        let range = max_cost - min_cost;
        let magnitude = if range.is_finite() {
            1.0
        } else {
            min_cost.abs().max(max_cost.abs())
        };
        let min_normalized = min_cost / magnitude;
        let scale = -1.0 / ((max_cost / magnitude - min_normalized) * temperature);
        let max_scaled = min_normalized * scale;
        probabilities.extend(
            entries
                .iter()
                .map(|entry| (cost(entry) / magnitude * scale - max_scaled).exp()),
        );
    }

    let sum: f64 = probabilities.iter().sum();
    for probability in probabilities.iter_mut() {
        *probability /= sum;
    }
    let mut cumulative = 0.0;
    for (row, probability) in probabilities.iter().enumerate() {
        cumulative += probability;
        if sample <= cumulative {
            return row;
        }
    }
    entries.len() - 1
}

/// The (row, cost) pairs and softmax weights a sampled pick fills. Each pick clears them first,
/// so only their allocated capacity carries over between picks.
#[derive(Default)]
struct SamplingBuffers {
    entries: Vec<(usize, f64)>,
    probabilities: Vec<f64>,
}

thread_local! {
    // Each thread keeps one set of sampling buffers, shared by every picker on it, so picks reuse
    // their memory without a lock.
    static SAMPLING_BUFFERS: Cell<SamplingBuffers> = const {
        Cell::new(SamplingBuffers {
            entries: Vec::new(),
            probabilities: Vec::new(),
        })
    };
}

pub(super) struct DefaultPicker {
    temperature: f64,
    rng: Option<Arc<Mutex<fastrand::Rng>>>,
}

impl DefaultPicker {
    pub(super) fn new(temperature: f64, rng: Option<Arc<Mutex<fastrand::Rng>>>) -> Self {
        Self { temperature, rng }
    }
}

impl WorkerPicker for DefaultPicker {
    fn pick(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        let candidates = input.candidates();
        if candidates.is_empty() {
            return Err(WorkerSelectionPolicyError::failed("no eligible worker"));
        }
        if request.info().pinned_worker().is_some() {
            return Ok(0);
        }
        if self.temperature == 0.0 && self.rng.is_none() {
            return Ok(sample_minimum(
                candidates
                    .iter()
                    .map(ScoredWorkerCandidate::cost)
                    .enumerate(),
                f64::INFINITY,
                |ties| fastrand::usize(0..ties),
            )
            .unwrap_or(0));
        }
        let mut buffers = SAMPLING_BUFFERS.take();
        let row = self.sample(candidates, &mut buffers);
        SAMPLING_BUFFERS.set(buffers);
        Ok(row)
    }
}

impl DefaultPicker {
    fn sample(&self, candidates: &[ScoredWorkerCandidate], buffers: &mut SamplingBuffers) -> usize {
        let Some(rng) = &self.rng else {
            return softmax_sample_index(
                candidates,
                |candidate| candidate.cost(),
                self.temperature,
                fastrand::f64(),
                &mut buffers.probabilities,
            );
        };
        buffers.entries.clear();
        buffers.entries.extend(
            candidates
                .iter()
                .enumerate()
                .map(|(row, candidate)| (row, candidate.cost())),
        );
        // Canonical order is required only for deterministic replay, never for production ties.
        buffers.entries.sort_unstable_by_key(|(row, _)| {
            let worker = candidates[*row].worker();
            (worker.worker_id, worker.dp_rank)
        });
        let mut rng = rng.lock();
        let selected = if self.temperature == 0.0 {
            sample_minimum(
                buffers.entries.iter().map(|&(_, cost)| cost).enumerate(),
                f64::INFINITY,
                |ties| rng.usize(0..ties),
            )
            .unwrap_or(0)
        } else {
            softmax_sample_index(
                &buffers.entries,
                |(_, cost)| *cost,
                self.temperature,
                rng.f64(),
                &mut buffers.probabilities,
            )
        };
        buffers.entries[selected].0
    }
}
