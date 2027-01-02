// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! LMetric worker-selection policy: route to the worker with the smallest product of its new
//! prefill work and its request count.
//!
//! From "Simple is Better: Multiplication May Be All You Need for LLM Request Scheduling"
//! (OSDI '26). For each eligible worker:
//!
//! ```text
//! new_prefill = max(prompt_tokens - device_overlap_blocks * block_size, 0)
//! score       = (active_prefill_tokens + new_prefill) * (active_requests + 1)
//! ```
//!
//! The policy picks the lowest score. Multiplying the two indicators ranks workers the same
//! way for any weighting of them, so there is no weight to tune. The optional hotspot detector
//! (`hotspot_detector: true`) adds the paper's guard for the rare case where the product keeps
//! sending one popular prefix to a few workers; see `detector.rs`.
//!
//! Dynamo supplies router-booked outstanding work: `active_prefill_tokens` stays outstanding
//! until the first token, not until the engine finishes each prefill chunk. This is an
//! approximation of the paper's engine-side counters. The paper evaluates homogeneous,
//! single-model, aggregated serving; other roles run, but are not validated by it.

mod detector;
mod picker;
mod scorer;

use std::sync::Arc;

use detector::DetectorParameters;
use dynamo_kv_router::plugins::worker_selection::*;
use picker::LMetricPicker;
use scorer::LMetricScorer;

/// YAML `parameters:` for one policy instance. Every field is optional; an empty mapping gives
/// the plain product score.
#[derive(Clone, Copy, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Parameters {
    /// Turn on the hotspot detector. Off by default: the paper's released scheduler is the
    /// product alone, and the detector is an interpretation built from the plugin API's signals.
    hotspot_detector: bool,
    /// Fewest device-resident prefix blocks that make a worker an owner of a request's prefix.
    hotspot_min_prefix_blocks: usize,
    /// Fraction of the request's blocks a worker must hold to be an owner, in `0..=1`.
    hotspot_min_hit_ratio: f64,
    /// Selections the popularity window remembers, in `1..=1048576`.
    hotspot_window_requests: usize,
    /// Selections the window needs before it can raise an alarm, in `1..=hotspot_window_requests`.
    hotspot_min_samples: usize,
}

impl Default for Parameters {
    fn default() -> Self {
        Self {
            hotspot_detector: false,
            hotspot_min_prefix_blocks: 16,
            hotspot_min_hit_ratio: 0.8,
            hotspot_window_requests: 1024,
            hotspot_min_samples: 32,
        }
    }
}

impl Parameters {
    fn validate(&self) -> Result<(), WorkerSelectionPolicyProviderError> {
        let invalid = if self.hotspot_min_prefix_blocks == 0 {
            Some("hotspot_min_prefix_blocks must be greater than zero")
        } else if !self.hotspot_min_hit_ratio.is_finite()
            || !(0.0..=1.0).contains(&self.hotspot_min_hit_ratio)
        {
            Some("hotspot_min_hit_ratio must be finite and between 0.0 and 1.0")
        } else if !(1..=1_048_576).contains(&self.hotspot_window_requests) {
            Some("hotspot_window_requests must be between 1 and 1048576")
        } else if self.hotspot_min_samples == 0
            || self.hotspot_min_samples > self.hotspot_window_requests
        {
            Some("hotspot_min_samples must be between 1 and hotspot_window_requests")
        } else {
            None
        };
        invalid.map_or(Ok(()), |message| {
            Err(WorkerSelectionPolicyProviderError::new(message))
        })
    }

    fn detector(&self) -> Option<DetectorParameters> {
        self.hotspot_detector.then_some(DetectorParameters {
            min_prefix_blocks: self.hotspot_min_prefix_blocks,
            min_hit_ratio: self.hotspot_min_hit_ratio,
            window_requests: self.hotspot_window_requests,
            min_samples: self.hotspot_min_samples,
        })
    }
}

/// One scorer and one picker; no filter, so the scheduler keeps its prepared-row fast path.
/// The picker owns the detector state, so each routing partition gets its own.
fn build_policy(parameters: Parameters, worker_label: &'static str) -> WorkerSelectionPolicy {
    WorkerSelectionPolicy::new(
        worker_label,
        vec![Box::new(LMetricScorer)],
        Box::new(LMetricPicker::new(parameters.detector())),
    )
}

fn provider(
    parameters: &WorkerSelectionPolicyParameters,
) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyProviderError> {
    let parameters: Parameters = parameters.deserialize()?;
    parameters.validate()?;

    Ok(Arc::new(move |context| {
        tracing::info!(
            worker_type = context.worker_type().as_str(),
            hotspot_detector = parameters.hotspot_detector,
            "lmetric policy initialized"
        );
        build_policy(parameters, context.worker_type().as_str())
    }))
}

/// Register the `lmetric` policy type.
pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    registry.register_worker_selection("lmetric", Arc::new(provider))
}

#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::testing::{CaseWorker, SelectionCase, registered_policy};

    use super::*;
    use crate::scorer::product_cost;

    const BLOCK_SIZE: u32 = 16;
    const A: u64 = 1;
    const B: u64 = 2;
    const C: u64 = 3;
    const D: u64 = 4;

    fn worker(id: u64) -> WorkerWithDpRank {
        WorkerWithDpRank::from_worker_id(id)
    }

    fn product_only() -> WorkerSelectionPolicy {
        build_policy(Parameters::default(), "test")
    }

    /// A detector with a small window: it can alarm after 4 selections of one class.
    fn with_detector() -> WorkerSelectionPolicy {
        build_policy(
            Parameters {
                hotspot_detector: true,
                hotspot_min_prefix_blocks: 4,
                hotspot_window_requests: 8,
                hotspot_min_samples: 4,
                ..Parameters::default()
            },
            "test",
        )
    }

    #[test]
    fn product_counts_partial_blocks_and_never_goes_negative() {
        // 150 tokens, 9 cached blocks of 16 leave 6 new tokens: (10 + 6) * (2 + 1).
        assert_eq!(product_cost(150, BLOCK_SIZE, 9.0, 10, 2), 48.0);
        // Ten cached blocks cover more than the prompt: no new work, not negative work.
        assert_eq!(product_cost(150, BLOCK_SIZE, 10.0, 0, 4), 0.0);
        // The prefill factor is not floored at one, so an idle fully cached worker scores zero
        // however many requests it runs.
        assert_eq!(product_cost(160, BLOCK_SIZE, 10.0, 0, 7), 0.0);
        // Outstanding prefill work survives a full cache hit.
        assert_eq!(product_cost(160, BLOCK_SIZE, 10.0, 500, 0), 500.0);
    }

    #[test]
    fn product_balances_cache_prefill_and_requests() {
        // 160 tokens = 10 blocks. A: 32 new * 4 = 128. B: 160 * 1 = 160. C: 32 * 7 = 224.
        let selected = SelectionCase::new(160, BLOCK_SIZE)
            .worker(
                A,
                CaseWorker::new()
                    .device_overlap_blocks(8)
                    .active_requests(3),
            )
            .worker(B, CaseWorker::new())
            .worker(
                C,
                CaseWorker::new()
                    .device_overlap_blocks(8)
                    .active_requests(6),
            )
            .select(&product_only())
            .unwrap();
        assert_eq!(selected, worker(A));
    }

    #[test]
    fn outstanding_prefill_queue_changes_the_decision() {
        // A holds the whole prompt but has 500 prefill tokens queued: 500 * 1. B is cold: 160 * 1.
        let selected = SelectionCase::new(160, BLOCK_SIZE)
            .worker(
                A,
                CaseWorker::new()
                    .device_overlap_blocks(10)
                    .active_prefill_tokens(500),
            )
            .worker(B, CaseWorker::new())
            .select(&product_only())
            .unwrap();
        assert_eq!(selected, worker(B));
    }

    #[test]
    fn zero_products_tie_on_requests_then_on_worker_identity() {
        let cached = |requests| {
            CaseWorker::new()
                .device_overlap_blocks(10)
                .active_requests(requests)
        };
        // Both products are zero; the worker with fewer requests wins, in either insertion order.
        for (first, second) in [((A, 3), (B, 1)), ((B, 1), (A, 3))] {
            let selected = SelectionCase::new(160, BLOCK_SIZE)
                .worker(first.0, cached(first.1))
                .worker(second.0, cached(second.1))
                .select(&product_only())
                .unwrap();
            assert_eq!(selected, worker(B));
        }
        // Equal products and equal requests fall back to the lower worker identity.
        let selected = SelectionCase::new(160, BLOCK_SIZE)
            .worker(B, cached(2))
            .worker(A, cached(2))
            .select(&product_only())
            .unwrap();
        assert_eq!(selected, worker(A));
    }

    /// A request of 20 blocks. Every worker in `owners` holds all of it; the rest hold nothing.
    /// The owners score zero and the others 320, so the product alone always picks an owner.
    fn hot_prefix_case(owners: &[u64]) -> SelectionCase {
        let mut case = SelectionCase::new(320, BLOCK_SIZE).request_id("request");
        for id in [A, B, C, D] {
            let signals = if owners.contains(&id) {
                CaseWorker::new().device_overlap_blocks(20)
            } else {
                CaseWorker::new()
            };
            case.set_worker(id, signals);
        }
        case
    }

    fn select_n(policy: &WorkerSelectionPolicy, case: &SelectionCase, n: usize) -> Vec<u64> {
        (0..n)
            .map(|_| case.select(policy).unwrap().worker_id)
            .collect()
    }

    #[test]
    fn detector_diverts_a_popular_prefix_after_the_alarm_and_persistence() {
        // One owner of four workers gets every selection. The alarm rises at the 4th selection
        // (4 * 4 > 4 * 1). Two more owner-cheaper selections (2 * |M|) divert the 6th, then the
        // streak starts over.
        let selected = select_n(&with_detector(), &hot_prefix_case(&[A]), 8);
        assert_eq!(selected, vec![A, A, A, A, A, B, A, B]);
    }

    #[test]
    fn product_alone_keeps_sending_the_prefix_to_its_owner() {
        let selected = select_n(&product_only(), &hot_prefix_case(&[A]), 8);
        assert_eq!(selected, vec![A; 8]);
    }

    #[test]
    fn selections_without_a_request_id_do_not_advance_the_detector() {
        let case = SelectionCase::new(320, BLOCK_SIZE)
            .worker(A, CaseWorker::new().device_overlap_blocks(20))
            .worker(B, CaseWorker::new())
            .worker(C, CaseWorker::new())
            .worker(D, CaseWorker::new());
        let selected = select_n(&with_detector(), &case, 8);
        assert_eq!(selected, vec![A; 8]);
    }

    #[test]
    fn balanced_classes_never_reach_the_persistence_threshold() {
        // Two classes, owned by {A, B} and {C, D}, alternate. Each is half the arrivals and
        // half the workers, so popularity matches coverage. An odd window can raise the alarm
        // for one selection (3 * 4 > 5 * 2), but the next window clears it before the
        // persistence streak of 2 * |M| = 4 builds, so nothing is diverted.
        let policy = with_detector();
        let first = hot_prefix_case(&[A, B]);
        let second = hot_prefix_case(&[C, D]);
        let selected: Vec<u64> = (0..12)
            .map(|i| {
                let case = if i % 2 == 0 { &first } else { &second };
                case.select(&policy).unwrap().worker_id
            })
            .collect();
        let expected: Vec<u64> = (0..12).map(|i| if i % 2 == 0 { A } else { C }).collect();
        assert_eq!(selected, expected);
    }

    #[test]
    fn a_costlier_owner_builds_no_persistence() {
        // A owns the prefix but has 1000 prefill tokens queued (cost 1000) against 320 on a
        // cold worker, so the product already prefers B and nothing is diverted.
        let policy = with_detector();
        let mut case = hot_prefix_case(&[A]);
        case.set_worker(
            A,
            CaseWorker::new()
                .device_overlap_blocks(20)
                .active_prefill_tokens(1000),
        );
        assert_eq!(select_n(&policy, &case, 7), vec![B; 7]);

        // When A's queue drains, persistence must start from zero: the first selection stays
        // on A and only the second diverts. If the owner-cost check were missing, the streak
        // would have built up while A was costlier and the first selection would divert to B.
        case.set_worker(A, CaseWorker::new().device_overlap_blocks(20));
        assert_eq!(select_n(&policy, &case, 2), vec![A, B]);
    }

    #[test]
    fn registers_under_its_type_name_and_validates_parameters() {
        let mut registry = RouterPluginRegistry::default();
        register(&mut registry).unwrap();

        for parameters in [
            "",
            "{}",
            "hotspot_detector: true",
            "hotspot_detector: true\nhotspot_window_requests: 64\nhotspot_min_samples: 8",
        ] {
            assert!(
                registered_policy(&registry, "lmetric", parameters, WorkerType::Aggregated).is_ok(),
                "{parameters:?} must be accepted"
            );
        }
        for parameters in [
            "hotspot_window_requests: 0",
            "hotspot_window_requests: 8\nhotspot_min_samples: 9",
            "hotspot_min_samples: 0",
            "hotspot_min_prefix_blocks: 0",
            "hotspot_min_hit_ratio: 1.5",
            "hotspot_min_hit_ratio: .nan",
            "hotspot_detecter: true",
        ] {
            assert!(
                registered_policy(&registry, "lmetric", parameters, WorkerType::Aggregated)
                    .is_err(),
                "{parameters:?} must be rejected"
            );
        }

        assert!(matches!(
            register(&mut registry),
            Err(WorkerSelectionPolicyRegistryError::Duplicate { name }) if name == "lmetric"
        ));
    }
}
