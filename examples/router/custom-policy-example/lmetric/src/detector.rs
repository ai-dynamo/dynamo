// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! KV hotspot detector for the `lmetric` policy (opt-in).
//!
//! The product score fails when a small set of requests repeatedly hits the same prefix on a
//! few workers: those workers' batch size grows, but never enough to offset their low
//! prefill cost, so the workers overload. This is the two-phase detector from the paper's
//! section 5.2, built only from signals the plugin API exposes.
//!
//! - **Class.** The paper groups requests by shared prefix. A plugin cannot read prompt tokens
//!   or prefix hashes, so a request's class is the set `M` of workers that hold at least
//!   `max(min_prefix_blocks, min_hit_ratio * request_blocks)` of its prefix on device. The
//!   overload condition depends on how much traffic prefers `M`, so classes with the same owner
//!   set are rightly merged. When `M` grows after a diversion, the class key changes and its
//!   counts start from zero, which clears the alarm.
//! - **Phase 1.** With `k` of the last `T` selections in the class and `N` eligible workers, the
//!   prefix is popular beyond its coverage when `k * N > T * |M|` (the paper's `x / x' > |M| / |M'|`).
//! - **Phase 2.** After an alarm, divert only when `2 * |M|` consecutive class selections would
//!   still score at least as well on an owner as on any non-owner. The diversion picks the best
//!   non-owner.
//!
//! The paper leaves the window, warm-up and reset rules open. The choices here are explicit
//! engineering interpretations, not parity with unpublished author code.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};

use dynamo_kv_router::plugins::worker_selection::*;

use crate::picker::order_rows;

#[derive(Clone, Copy, Debug)]
pub(crate) struct DetectorParameters {
    pub(crate) min_prefix_blocks: usize,
    pub(crate) min_hit_ratio: f64,
    pub(crate) window_requests: usize,
    pub(crate) min_samples: usize,
}

#[derive(Default)]
struct ClassState {
    /// Selections of this class inside the window.
    count: usize,
    /// Consecutive class selections after the alarm where an owner was at least as cheap.
    /// Kept per owner set; selections of other owner sets do not reset it.
    streak: usize,
    alarmed: bool,
}

pub(crate) struct Detector {
    parameters: DetectorParameters,
    /// The class of each selection in the window, `None` for a request with no owner set.
    arrivals: VecDeque<Option<u64>>,
    classes: HashMap<u64, ClassState>,
    /// Scratch space reused across selections.
    owners: Vec<WorkerWithDpRank>,
}

/// A 64-bit hash of the sorted owner list.
fn owner_set_key(owners: &[WorkerWithDpRank]) -> u64 {
    let mut hasher = DefaultHasher::new();
    owners.hash(&mut hasher);
    hasher.finish()
}

impl Detector {
    pub(crate) fn new(parameters: DetectorParameters) -> Self {
        Self {
            parameters,
            arrivals: VecDeque::new(),
            classes: HashMap::new(),
            owners: Vec::new(),
        }
    }

    /// Every selection advances the window, including requests without an owner set, so the
    /// popularity of a class is measured against all arrivals.
    fn observe(&mut self, class: Option<u64>) {
        if self.arrivals.len() == self.parameters.window_requests
            && let Some(Some(expired)) = self.arrivals.pop_front()
            && let Some(state) = self.classes.get_mut(&expired)
        {
            state.count = state.count.saturating_sub(1);
            // Keep the history when the same class refills its last window slot, so a window of
            // one request still accumulates persistence.
            if state.count == 0 && class != Some(expired) {
                self.classes.remove(&expired);
            }
        }
        self.arrivals.push_back(class);
        if let Some(class) = class {
            self.classes.entry(class).or_default().count += 1;
        }
    }

    /// Return the row to route to: `baseline`, or the best non-owner when the class is diverted.
    pub(crate) fn decide(
        &mut self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
        baseline: usize,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        let candidates = input.candidates();
        let loads = input
            .load()
            .ok_or_else(|| WorkerSelectionPolicyError::failed("load input unavailable"))?;
        let cache = input
            .cache()
            .ok_or_else(|| WorkerSelectionPolicyError::failed("cache input unavailable"))?;
        let parameters = self.parameters;

        let owner_blocks = (parameters.min_hit_ratio * request.request_blocks() as f64)
            .max(parameters.min_prefix_blocks as f64);
        self.owners.clear();
        for (candidate, row) in candidates.iter().zip(cache.iter()) {
            if row.device_overlap_blocks() >= owner_blocks {
                self.owners.push(candidate.worker());
            }
        }
        // Candidate order is unspecified, so sort before hashing.
        self.owners.sort_unstable();
        let class = (!self.owners.is_empty()).then(|| owner_set_key(&self.owners));
        self.observe(class);
        let Some(class) = class else {
            return Ok(baseline);
        };

        let owner_count = self.owners.len();
        let workers = candidates.len();
        let window = self.arrivals.len();
        let Some(state) = self.classes.get_mut(&class) else {
            return Ok(baseline);
        };
        let alarm = window >= parameters.min_samples
            && owner_count < workers
            && (state.count as u128) * (workers as u128) > (window as u128) * (owner_count as u128);
        if !alarm {
            state.streak = 0;
            state.alarmed = false;
            return Ok(baseline);
        }

        // Best owner and best non-owner under the same order the picker uses.
        let mut hot: Option<usize> = None;
        let mut cold: Option<usize> = None;
        for (row, cache_row) in cache.iter().enumerate() {
            let slot = if cache_row.device_overlap_blocks() >= owner_blocks {
                &mut hot
            } else {
                &mut cold
            };
            if (*slot).is_none_or(|best| order_rows(candidates, loads, row, best).is_lt()) {
                *slot = Some(row);
            }
        }
        let (Some(hot), Some(cold)) = (hot, cold) else {
            return Ok(baseline);
        };

        let was_alarmed = state.alarmed;
        state.alarmed = true;
        if candidates[hot].cost() > candidates[cold].cost() {
            // The product already prefers a non-owner, so there is no hotspot to break.
            state.streak = 0;
            return Ok(baseline);
        }
        // The selection that raises the alarm starts phase 2; count the ones after it.
        if was_alarmed {
            state.streak += 1;
        }
        let divert = state.streak >= owner_count.saturating_mul(2);
        tracing::debug!(
            class_selections = state.count,
            window_selections = window,
            prefix_owners = owner_count,
            eligible_workers = workers,
            streak = state.streak,
            diverted = divert,
            "lmetric hotspot alarm"
        );
        if divert {
            tracing::info!(
                prefix_owners = owner_count,
                baseline_worker = candidates[baseline].worker().worker_id,
                diverted_worker = candidates[cold].worker().worker_id,
                "lmetric hotspot diversion"
            );
            state.streak = 0;
            return Ok(cold);
        }
        Ok(baseline)
    }
}
