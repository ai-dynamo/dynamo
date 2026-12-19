// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cell::Cell;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::WorkerPicker;
use crate::error::WorkerSelectionPolicyError;
use crate::inputs::{ScoredWorkerCandidate, WorkerInputView};
use crate::request::WorkerSelectionRequest;

#[inline]
pub(crate) fn is_greedy(temperature: f64) -> bool {
    !(temperature.is_finite() && temperature > 0.0)
}

fn argmin_index<T>(entries: &[T], cost: impl Fn(&T) -> f64) -> usize {
    let mut best_row = 0;
    let mut best_cost: Option<f64> = None;
    for (row, entry) in entries.iter().enumerate() {
        let c = cost(entry);
        if c.is_nan() {
            continue;
        }
        if best_cost.is_none_or(|best| c < best) {
            best_cost = Some(c);
            best_row = row;
        }
    }
    best_row
}

/// Sample one index from `entries` using range-normalized softmax over `cost(entry)`.
///
/// Costs are normalized by `(max - min)` before dividing by `temperature`, so probabilities depend
/// only on relative gaps between candidates rather than absolute cost scale. A cost span too small
/// or too large to invert together with the temperature is divided out on its own first, and one
/// that overflows `f64` is rescaled by the largest magnitude.
///
/// Two inputs fall back to the first lowest-cost row, with no random tie-break:
/// - A non-finite cost. The host rejects one before a policy's picker runs, so only a direct
///   caller such as the reference picker can pass it.
/// - Weights that do not sum to a finite positive number. With finite costs that takes a
///   temperature small enough to overflow the scale, which no validated configuration sets on
///   purpose.
pub(crate) fn softmax_sample_index<T>(
    entries: &[T],
    cost: impl Fn(&T) -> f64,
    temperature: f64,
    sample: f64,
    weights: &mut Vec<f64>,
) -> usize {
    assert!(!entries.is_empty(), "Empty entries for softmax sampling");
    debug_assert!(!is_greedy(temperature));
    #[cfg(feature = "rattle")]
    let row = rattle::sample_index(entries, cost, temperature, sample, weights);
    #[cfg(not(feature = "rattle"))]
    let row = rust_softmax_sample_index(entries, cost, temperature, sample, weights);
    row
}

/// `softmax_sample_index` in Rust. With the `rattle` feature, the tests check the Rattle draw
/// against it.
#[cfg_attr(feature = "rattle", allow(dead_code))]
fn rust_softmax_sample_index<T>(
    entries: &[T],
    cost: impl Fn(&T) -> f64,
    temperature: f64,
    sample: f64,
    weights: &mut Vec<f64>,
) -> usize {
    // Keep this scan free of an early return: one costs 4-6 ns per candidate on a sampled pick.
    let (min_cost, max_cost, all_finite) = entries.iter().map(&cost).fold(
        (f64::INFINITY, f64::NEG_INFINITY, true),
        |(lo, hi, all_finite), cost| (lo.min(cost), hi.max(cost), all_finite & cost.is_finite()),
    );
    if !all_finite {
        return argmin_index(entries, &cost);
    }

    if min_cost == max_cost {
        // Every row has the same weight, so the draw alone picks the row.
        let rows = entries.len();
        return ((sample * rows as f64) as usize).min(rows - 1);
    }

    weights.clear();
    let span = max_cost - min_cost;
    let scale = -1.0 / (span * temperature);
    if scale.is_normal() {
        // Subtract the lowest cost before scaling: the gap between two close costs is exact, but
        // the gap between their scaled values loses its low bits to rounding.
        weights.extend(
            entries
                .iter()
                .map(|entry| ((cost(entry) - min_cost) * scale).exp()),
        );
    } else if span.is_finite() {
        // The span times the temperature is too small or too large to invert in one step, so
        // divide each gap by the span and then by the temperature. The gaps stay exact.
        let inverse_temperature = -1.0 / temperature;
        weights.extend(
            entries
                .iter()
                .map(|entry| ((cost(entry) - min_cost) / span * inverse_temperature).exp()),
        );
    } else {
        // The span overflowed, so a gap can too: rescale the costs by their largest magnitude
        // before subtracting. The division rounds each cost by at most 1e-16 of a span this wide.
        let magnitude = min_cost.abs().max(max_cost.abs());
        let min_normalized = min_cost / magnitude;
        let scale = -1.0 / ((max_cost / magnitude - min_normalized) * temperature);
        weights.extend(
            entries
                .iter()
                .map(|entry| ((cost(entry) / magnitude - min_normalized) * scale).exp()),
        );
    }

    let sum: f64 = weights.iter().sum();
    if !(sum.is_finite() && sum > 0.0) {
        return argmin_index(entries, &cost);
    }
    // Scale the draw to the weights instead of dividing every weight by their sum. The comparison
    // is strict so a row whose weight underflowed to zero is never picked: the running sum does
    // not move on it.
    let target = sample * sum;
    let mut cumulative = 0.0;
    for (row, weight) in weights.iter().enumerate() {
        cumulative += weight;
        if target < cumulative {
            return row;
        }
    }
    // Only a draw of 1.0 or more gets here; it takes the last row that has weight.
    weights
        .iter()
        .rposition(|weight| *weight > 0.0)
        .unwrap_or(entries.len() - 1)
}

#[cfg(feature = "rattle")]
mod rattle {
    use std::cell::Cell;

    unsafe extern "C" {
        fn rattle_softmax_index(
            costs: *const f64,
            costs_len: usize,
            temperature: f64,
            draw: f64,
            weights: *mut f64,
            weights_len: usize,
            weighed: &mut bool,
        ) -> usize;
    }

    thread_local! {
        static COSTS: Cell<Vec<f64>> = const { Cell::new(Vec::new()) };
    }

    /// `softmax_sample_index`, drawn by the Rattle picker. Like the Rust draw, it leaves `weights`
    /// alone unless it weighs the rows, and then holds one weight per row.
    pub(super) fn sample_index<T>(
        entries: &[T],
        cost: impl Fn(&T) -> f64,
        temperature: f64,
        draw: f64,
        weights: &mut Vec<f64>,
    ) -> usize {
        let rows = entries.len();
        let mut costs = COSTS.take();
        costs.clear();
        costs.extend(entries.iter().map(cost));
        let kept = weights.len();
        weights.resize(kept.max(rows), 0.0);
        let mut weighed = false;
        // SAFETY: `costs` and `weights` are live and disjoint for the call; the function reads
        // `costs`, writes only `weights` and `weighed`, and keeps no pointer.
        let row = unsafe {
            rattle_softmax_index(
                costs.as_ptr(),
                costs.len(),
                temperature,
                draw,
                weights.as_mut_ptr(),
                weights.len(),
                &mut weighed,
            )
        };
        weights.truncate(if weighed { rows } else { kept });
        COSTS.set(costs);
        row
    }
}

/// The `(row, cost)` pairs and softmax weights a sampled pick fills. Each pick clears them first,
/// so only their allocated capacity carries over between picks.
#[derive(Default)]
struct SamplingBuffers {
    entries: Vec<(usize, f64)>,
    weights: Vec<f64>,
}

thread_local! {
    // Each thread keeps one set of sampling buffers, shared by every picker on it, so picks reuse
    // their memory without a lock.
    static SAMPLING_BUFFERS: Cell<SamplingBuffers> = const {
        Cell::new(SamplingBuffers {
            entries: Vec::new(),
            weights: Vec::new(),
        })
    };
}

/// Minimum-cost worker picker with uniform random tie-breaking at temperature `0.0` and
/// range-normalized softmax sampling at positive temperatures.
///
/// This is the picker used by Dynamo's built-in `default` policy:
/// - **Unseeded ([`SoftmaxPicker::new`]):** lock-free hot path using `fastrand` and thread-local
///   scratch buffers (no allocations per pick after warmup).
/// - **Seeded ([`SoftmaxPicker::with_seed`]):** sorts candidates canonically by
///   `(worker_id, dp_rank)` before drawing from its RNG so picks replay identically regardless of
///   candidate iteration order.
///
/// Temperatures that are not finite and positive (including `0.0`, negative values, `NaN`, and
/// infinity) select the lowest-cost candidate, breaking exact ties uniformly at random.
///
/// By default, `pick` uses the configured temperature and ignores per-request overrides, matching
/// Dynamo's built-in `default` policy. Call [`Self::with_request_temperature_override`] to honor
/// [`WorkerSelectionRequest::router_temperature_override`] instead.
///
/// The type and its methods follow the plugin API's compatibility rule. The picks themselves
/// follow Dynamo's built-in routing algorithm: which row a random draw selects, and how many
/// draws a pick takes, can change when that algorithm does. A seeded sequence replays within one
/// Dynamo version, not across versions.
#[derive(Debug)]
pub struct SoftmaxPicker {
    temperature: f64,
    use_request_temperature_override: bool,
    rng: Option<Arc<Mutex<fastrand::Rng>>>,
}

impl SoftmaxPicker {
    /// Create a lock-free picker with the given baseline temperature.
    pub fn new(temperature: f64) -> Self {
        Self::from_rng(temperature, None)
    }

    /// Create a deterministic picker seeded with `seed`, for reproducible tests and replay.
    ///
    /// Seeded picks sort candidates canonically by `(worker_id, dp_rank)` before drawing, so
    /// selection is independent of candidate table order.
    pub fn with_seed(temperature: f64, seed: u64) -> Self {
        let rng = fastrand::Rng::with_seed(seed);
        Self::from_rng(temperature, Some(Arc::new(Mutex::new(rng))))
    }

    pub(crate) fn from_rng(temperature: f64, rng: Option<Arc<Mutex<fastrand::Rng>>>) -> Self {
        Self {
            temperature,
            use_request_temperature_override: false,
            rng,
        }
    }

    /// Whether [`WorkerPicker::pick`] honors [`WorkerSelectionRequest::router_temperature_override`]
    /// when present on a request. Defaults to `false`.
    pub fn with_request_temperature_override(mut self, enabled: bool) -> Self {
        self.use_request_temperature_override = enabled;
        self
    }

    /// Pick one row index from `candidates` using `temperature` and the lock-free thread-local RNG.
    ///
    /// Returns `None` when `candidates` is empty. Useful inside custom pickers that add affinity
    /// checks or compute a per-request temperature before delegating final selection. The draw
    /// always comes from the thread-local RNG, so it does not replay. A custom picker that must
    /// replay in its tests delegates to the [`WorkerPicker::pick`] of a [`Self::with_seed`] picker,
    /// which samples at that picker's own temperature, or at the request's override when it
    /// honors one: a picker that computes its temperature has no seeded route.
    pub fn pick_index(candidates: &[ScoredWorkerCandidate], temperature: f64) -> Option<usize> {
        (!candidates.is_empty()).then(|| pick_unseeded(candidates, temperature))
    }

    /// One row of `candidates`, which is not empty, at `temperature`: drawn from the seeded RNG
    /// when this picker has one, otherwise from the thread-local RNG.
    fn pick_row(&self, candidates: &[ScoredWorkerCandidate], temperature: f64) -> usize {
        let Some(rng) = &self.rng else {
            return pick_unseeded(candidates, temperature);
        };
        let mut buffers = SAMPLING_BUFFERS.take();
        let row = sample_seeded(candidates, temperature, rng, &mut buffers);
        SAMPLING_BUFFERS.set(buffers);
        row
    }
}

impl WorkerPicker for SoftmaxPicker {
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
        let temperature = if self.use_request_temperature_override {
            request
                .router_temperature_override()
                .unwrap_or(self.temperature)
        } else {
            self.temperature
        };
        Ok(self.pick_row(candidates, temperature))
    }
}

/// One row of `candidates`, which is not empty, drawn from the thread-local RNG.
fn pick_unseeded(candidates: &[ScoredWorkerCandidate], temperature: f64) -> usize {
    if is_greedy(temperature) {
        return pick_greedy_unseeded(candidates);
    }
    let mut buffers = SAMPLING_BUFFERS.take();
    let row = softmax_sample_index(
        candidates,
        |candidate| candidate.cost(),
        temperature,
        fastrand::f64(),
        &mut buffers.weights,
    );
    SAMPLING_BUFFERS.set(buffers);
    row
}

fn pick_greedy_unseeded(candidates: &[ScoredWorkerCandidate]) -> usize {
    let mut best_row = 0;
    let mut best_cost = f64::INFINITY;
    let mut ties = 0;
    for (row, candidate) in candidates.iter().enumerate() {
        let cost = candidate.cost();
        if cost < best_cost {
            best_row = row;
            best_cost = cost;
            ties = 1;
        } else if cost == best_cost {
            ties += 1;
            if fastrand::usize(0..ties) == 0 {
                best_row = row;
            }
        }
    }
    best_row
}

fn sample_seeded(
    candidates: &[ScoredWorkerCandidate],
    temperature: f64,
    rng: &Mutex<fastrand::Rng>,
    buffers: &mut SamplingBuffers,
) -> usize {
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
    let selected = if is_greedy(temperature) {
        // Each tie takes a draw, so the lock is held across the scan.
        let mut rng = rng.lock();
        let mut best = 0;
        let mut best_cost = f64::INFINITY;
        let mut ties = 0;
        for (index, (_, cost)) in buffers.entries.iter().enumerate() {
            if *cost < best_cost {
                best = index;
                best_cost = *cost;
                ties = 1;
            } else if *cost == best_cost {
                ties += 1;
                if rng.usize(0..ties) == 0 {
                    best = index;
                }
            }
        }
        best
    } else {
        // One draw, taken first: pickers that share this handle do not wait on the softmax.
        let sample = rng.lock().f64();
        softmax_sample_index(
            &buffers.entries,
            |(_, cost)| *cost,
            temperature,
            sample,
            &mut buffers.weights,
        )
    };
    buffers.entries[selected].0
}

#[cfg(test)]
mod tests {
    use dynamo_router_protocol::worker::{WorkerCapacity, WorkerWithDpRank};

    use super::*;
    use crate::host::{CallerHints, WorkerSelectionRequestHostExt, request_info};
    use crate::inputs::WorkerInfo;

    fn candidate(worker_id: u64, cost: f64) -> ScoredWorkerCandidate {
        ScoredWorkerCandidate {
            worker: WorkerWithDpRank::from_worker_id(worker_id),
            cost,
            preferred_taint_multiplier: None,
        }
    }

    #[cfg(feature = "rattle")]
    #[test]
    fn rattle_draw_matches_the_rust_draw() {
        let mut rng = fastrand::Rng::with_seed(7);
        let fixed: [&[f64]; 8] = [
            &[1.0],
            &[2.0, 2.0, 2.0],
            &[0.0, 1.0],
            &[1.0, 1.0 + f64::EPSILON, 3.0],
            &[f64::MIN_POSITIVE, 2.0 * f64::MIN_POSITIVE],
            &[-f64::MAX, f64::MAX, 0.0],
            &[1.0, f64::NAN, 0.5],
            &[f64::INFINITY, 4.0, 4.0],
        ];
        let mut cases: Vec<Vec<f64>> = fixed.iter().map(|costs| costs.to_vec()).collect();
        for _ in 0..200 {
            let rows = rng.usize(1..40);
            cases.push((0..rows).map(|_| rng.f64() * 100.0 - 20.0).collect());
        }
        let mut rust_weights = Vec::new();
        let mut rattle_weights = Vec::new();
        for costs in &cases {
            for temperature in [1e-300, 1e-6, 0.1, 0.7, 1.0, 50.0, 1e300] {
                for sample in [0.0, 0.25, 0.5, 0.999_999, 1.0, rng.f64()] {
                    let rust = rust_softmax_sample_index(
                        costs,
                        |&c| c,
                        temperature,
                        sample,
                        &mut rust_weights,
                    );
                    let rattle = rattle::sample_index(
                        costs,
                        |&c| c,
                        temperature,
                        sample,
                        &mut rattle_weights,
                    );
                    assert_eq!(rattle, rust, "{costs:?} t={temperature} u={sample}");
                }
            }
        }
    }

    #[test]
    fn empty_candidates_return_none_and_pick_fails() {
        assert_eq!(SoftmaxPicker::pick_index(&[], 0.0), None);
        assert_eq!(SoftmaxPicker::pick_index(&[], 1.0), None);

        let candidates: [ScoredWorkerCandidate; 0] = [];
        let info =
            |row: usize| WorkerInfo::new(candidates[row].worker(), WorkerCapacity::default());
        let view = WorkerInputView::materialized(&candidates, None, None, None, &info, None);
        let request =
            WorkerSelectionRequest::new(request_info(None, 16, None, None, &CallerHints::NONE), 16);
        for picker in [SoftmaxPicker::new(0.0), SoftmaxPicker::with_seed(0.5, 7)] {
            assert!(picker.pick(&request, view).is_err());
        }
    }

    #[test]
    fn temperature_zero_picks_lowest_cost() {
        let candidates = [
            candidate(1, 19.0),
            candidate(2, 56.0),
            candidate(3, 65.0),
            candidate(4, 46.5),
        ];
        assert_eq!(SoftmaxPicker::pick_index(&candidates, 0.0), Some(0));

        let candidates = [
            candidate(1, 384.0),
            candidate(2, 324.0),
            candidate(3, 320.0),
            candidate(4, 326.0),
        ];
        assert_eq!(SoftmaxPicker::pick_index(&candidates, 0.0), Some(2));
    }

    #[test]
    fn pick_index_samples_at_a_positive_temperature() {
        let candidates = [candidate(1, 0.0), candidate(2, 1.0), candidate(3, 2.0)];
        let mut weights = Vec::new();
        let mut sampled_off_the_lowest_cost = false;
        for seed in 0..16 {
            fastrand::seed(seed);
            let expected = softmax_sample_index(
                &candidates,
                |candidate| candidate.cost(),
                5.0,
                fastrand::f64(),
                &mut weights,
            );
            fastrand::seed(seed);
            assert_eq!(
                SoftmaxPicker::pick_index(&candidates, 5.0),
                Some(expected),
                "seed={seed}"
            );
            sampled_off_the_lowest_cost |= expected != 0;
        }
        // Otherwise a `pick_index` that ignored its temperature would pass.
        assert!(sampled_off_the_lowest_cost);
    }

    #[test]
    fn temperature_zero_breaks_ties_across_all_tied_rows() {
        let candidates = [
            candidate(1, 5.0),
            candidate(2, 3.0),
            candidate(3, 3.0),
            candidate(4, 7.0),
            candidate(5, 3.0),
        ];
        let picker = SoftmaxPicker::with_seed(0.0, 42);
        let mut counts = [0usize; 5];
        for _ in 0..300 {
            let row = picker.pick_row(&candidates, 0.0);
            counts[row] += 1;
        }
        assert_eq!(counts[0], 0);
        assert_eq!(counts[3], 0);
        assert!(counts[1] > 50, "counts={counts:?}");
        assert!(counts[2] > 50, "counts={counts:?}");
        assert!(counts[4] > 50, "counts={counts:?}");

        // The unseeded path is the one production runs. Each tied row has a 1/3 chance per draw,
        // so 300 draws miss one with probability about 1e-52.
        let mut unseeded = [0usize; 5];
        for _ in 0..300 {
            unseeded[SoftmaxPicker::pick_index(&candidates, 0.0).unwrap()] += 1;
        }
        assert_eq!((unseeded[0], unseeded[3]), (0, 0));
        assert!(
            unseeded[1] > 0 && unseeded[2] > 0 && unseeded[4] > 0,
            "unseeded={unseeded:?}"
        );
    }

    #[test]
    fn softmax_spreads_across_cheap_workers_and_is_scale_invariant() {
        let small = [69.0, 70.0, 71.0, 124.0];
        let large = [690.0, 700.0, 710.0, 1240.0];
        let mut weights = Vec::new();
        let picks: Vec<usize> = (0..10)
            .map(|i| {
                softmax_sample_index(&small, |&c| c, 0.1, (i as f64 + 0.5) / 10.0, &mut weights)
            })
            .collect();
        assert_eq!(picks, vec![0, 0, 0, 0, 1, 1, 1, 2, 2, 2]);

        for i in 0..100 {
            let u = (i as f64 + 0.5) / 100.0;
            for temperature in [0.05, 0.5, 2.0] {
                assert_eq!(
                    softmax_sample_index(&small, |&c| c, temperature, u, &mut weights),
                    softmax_sample_index(&large, |&c| c, temperature, u, &mut weights),
                    "u={u} temperature={temperature}"
                );
            }
        }
    }

    #[test]
    fn costs_one_ulp_apart_keep_their_softmax_gap() {
        // The gap is the whole span, so the costlier row weighs exp(-1 / 0.7) and the cheaper row
        // takes 80.7% of the draws. Scaling each cost before subtracting rounds the gap to a
        // weight of exp(-1), which gives the cheaper row 73.1%.
        let costs = [1.0, 1.0 + f64::EPSILON];
        // The same gap where the span is subnormal, too small to invert in one step.
        let rescaled = [1e-300, 1e-300_f64.next_up()];
        let mut weights = Vec::new();
        for (sample, row) in [(0.77, 0), (0.80, 0), (0.81, 1)] {
            for costs in [costs, rescaled] {
                assert_eq!(
                    softmax_sample_index(&costs, |&c| c, 0.7, sample, &mut weights),
                    row,
                    "sample={sample} costs={costs:?}"
                );
            }
        }
    }

    #[test]
    fn costs_a_few_ulps_apart_keep_their_proportions_at_a_subnormal_span() {
        // Gaps of 0, 1 and 3 ulps. At temperature 0.7 the cheapest row takes 53.74% of the
        // draws. Dividing each cost by the largest before subtracting rounds the gaps to 0, 1
        // and 4, which gives it 51.56%.
        let lowest = 1e-300_f64;
        let tiny = [
            lowest,
            lowest.next_up(),
            lowest.next_up().next_up().next_up(),
        ];
        let unit = [1.0, 1.0 + f64::EPSILON, 1.0 + 3.0 * f64::EPSILON];
        let mut weights = Vec::new();
        assert_eq!(
            softmax_sample_index(&tiny, |&c| c, 0.7, 0.52, &mut weights),
            0
        );
        for i in 0..20 {
            let sample = (i as f64 + 0.5) / 20.0;
            assert_eq!(
                softmax_sample_index(&tiny, |&c| c, 0.7, sample, &mut weights),
                softmax_sample_index(&unit, |&c| c, 0.7, sample, &mut weights),
                "sample={sample}"
            );
        }
    }

    #[test]
    fn an_overflowing_span_is_sampled_not_sent_to_the_lowest_cost() {
        // The two weights are 1 and exp(-1), so the cheaper row takes 73.1% of the draws.
        let costs = [-f64::MAX, f64::MAX];
        let mut weights = Vec::new();
        for (sample, row) in [(0.70, 0), (0.76, 1)] {
            assert_eq!(
                softmax_sample_index(&costs, |&c| c, 1.0, sample, &mut weights),
                row,
                "sample={sample}"
            );
        }
    }

    #[test]
    fn subnormal_cost_gaps_sample_like_the_same_relative_gaps() {
        // The reciprocal of this span overflows `f64`.
        let tiny = [0.0, 1e-310, 2e-310];
        let unit = [0.0, 1.0, 2.0];
        let mut weights = Vec::new();
        let picks = |costs: &[f64; 3], weights: &mut Vec<f64>| -> Vec<usize> {
            (0..10)
                .map(|i| softmax_sample_index(costs, |&c| c, 1.0, (i as f64 + 0.5) / 10.0, weights))
                .collect()
        };
        assert_eq!(
            picks(&unit, &mut weights),
            vec![0, 0, 0, 0, 0, 1, 1, 1, 2, 2]
        );
        assert_eq!(picks(&tiny, &mut weights), picks(&unit, &mut weights));
    }

    #[test]
    fn equal_costs_are_picked_uniformly() {
        let costs = [5.0, 5.0, 5.0, 5.0];
        let mut weights = Vec::new();
        let picks: Vec<usize> = (0..8)
            .map(|i| {
                softmax_sample_index(&costs, |&c| c, 1.0, (i as f64 + 0.5) / 8.0, &mut weights)
            })
            .collect();
        assert_eq!(picks, vec![0, 0, 1, 1, 2, 2, 3, 3]);
        // The draw alone picks the row, so an all-tied pick makes no pass over the weights.
        assert!(weights.is_empty());
        // The ends of `[0, 1)`, and a draw of 1.0, which is outside it.
        for (sample, row) in [(0.0, 0), (1.0 - f64::EPSILON / 2.0, 3), (1.0, 3)] {
            assert_eq!(
                softmax_sample_index(&costs, |&c| c, 1.0, sample, &mut weights),
                row
            );
        }
    }

    #[test]
    fn a_row_whose_weight_underflowed_to_zero_is_never_picked() {
        let mut weights = Vec::new();
        // At this temperature the cost-1 row's weight is exp(-1000), which is 0.0.
        let leading = [1.0, 0.0];
        assert_eq!(
            softmax_sample_index(&leading, |&c| c, 0.001, 0.0, &mut weights),
            1
        );
        let trailing = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(
            softmax_sample_index(
                &trailing,
                |&c| c,
                0.001,
                1.0 - f64::EPSILON / 2.0,
                &mut weights
            ),
            6
        );
        // A draw of 1.0 is outside `[0, 1)`; it still lands on a row that has weight.
        assert_eq!(
            softmax_sample_index(&trailing, |&c| c, 0.001, 1.0, &mut weights),
            6
        );
    }

    #[test]
    fn non_finite_costs_and_degenerate_temperatures_never_panic_or_pick_nan() {
        let mut weights = Vec::new();
        let with_nan = [70.0, f64::NAN, -f64::NAN, 69.0, 124.0];
        for i in 0..10 {
            assert_eq!(
                softmax_sample_index(
                    &with_nan,
                    |&c| c,
                    0.5,
                    (i as f64 + 0.5) / 10.0,
                    &mut weights
                ),
                3
            );
        }

        let all_inf = [f64::INFINITY; 4];
        assert_eq!(
            softmax_sample_index(&all_inf, |&c| c, 0.5, 0.5, &mut weights),
            0
        );

        // Subnormal positive temperature overflows scale to -inf; must fall back to argmin.
        let costs = [10.0, 2.0, 5.0];
        assert_eq!(
            softmax_sample_index(&costs, |&c| c, f64::MIN_POSITIVE / 1e10, 0.9, &mut weights),
            1
        );

        let candidates = [candidate(1, 70.0), candidate(2, 69.0), candidate(3, 124.0)];
        for bad_temp in [f64::NAN, -1.0, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(SoftmaxPicker::pick_index(&candidates, bad_temp), Some(1));
        }
    }

    #[test]
    fn seeded_picker_is_canonical_regardless_of_candidate_order() {
        // Worker 2 has two ranks, so the canonical order has to compare `dp_rank` too.
        let ranked = |worker_id, dp_rank| ScoredWorkerCandidate {
            worker: WorkerWithDpRank::new(worker_id, dp_rank),
            cost: 1.0,
            preferred_taint_multiplier: None,
        };
        let forward = [ranked(1, 0), ranked(2, 0), ranked(2, 1), ranked(3, 0)];
        let reversed = [ranked(3, 0), ranked(2, 1), ranked(2, 0), ranked(1, 0)];

        for temperature in [0.0, 0.5] {
            let picker_a = SoftmaxPicker::with_seed(temperature, 123);
            let picker_b = SoftmaxPicker::with_seed(temperature, 123);
            for _ in 0..20 {
                let row_a = picker_a.pick_row(&forward, temperature);
                let row_b = picker_b.pick_row(&reversed, temperature);
                assert_eq!(forward[row_a].worker(), reversed[row_b].worker());
            }
        }
    }

    #[test]
    fn worker_picker_handles_pins_and_optional_request_temperature_override() {
        let candidates = [candidate(1, 0.0), candidate(2, 1.0), candidate(3, 2.0)];
        let info =
            |row: usize| WorkerInfo::new(candidates[row].worker(), WorkerCapacity::default());
        let view = WorkerInputView::materialized(&candidates, None, None, None, &info, None);

        // A pinned request returns row 0 without drawing. The lowest cost is on row 1, so a
        // picker that ignored the pin would return 1 every time.
        let pinned_candidates = [candidate(1, 2.0), candidate(2, 0.0)];
        let pinned_worker_info = |row: usize| {
            WorkerInfo::new(pinned_candidates[row].worker(), WorkerCapacity::default())
        };
        let pinned_view = WorkerInputView::materialized(
            &pinned_candidates,
            None,
            None,
            None,
            &pinned_worker_info,
            None,
        );
        let pinned_info = request_info(
            None,
            16,
            None,
            Some(WorkerWithDpRank::from_worker_id(1)),
            &CallerHints::NONE,
        );
        let pinned_request = WorkerSelectionRequest::new(pinned_info, 16);
        assert_eq!(
            SoftmaxPicker::new(0.0)
                .pick(&pinned_request, pinned_view)
                .unwrap(),
            0
        );

        let base_info = request_info(None, 16, None, None, &CallerHints::NONE);
        let override_request =
            WorkerSelectionRequest::new(base_info, 16).with_router_temperature_override(Some(0.0));

        let ignoring = SoftmaxPicker::with_seed(5.0, 42);
        let ignored_picks: Vec<usize> = (0..20)
            .map(|_| ignoring.pick(&override_request, view).unwrap())
            .collect();
        assert!(
            ignored_picks.iter().any(|&row| row != 0),
            "default picker ignores request temperature override: {ignored_picks:?}"
        );

        let honoring = SoftmaxPicker::with_seed(5.0, 42).with_request_temperature_override(true);
        for _ in 0..20 {
            assert_eq!(
                honoring.pick(&override_request, view).unwrap(),
                0,
                "opt-in override 0.0 must pick lowest cost deterministically"
            );
        }
    }
}
