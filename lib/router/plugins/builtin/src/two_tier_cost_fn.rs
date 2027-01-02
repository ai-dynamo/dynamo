// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two-tier worker-selection cost function, the default KV policy.
//!
//! For each eligible worker the policy reads device and host-pinned KV overlap and
//! active-request count, then:
//!
//! 1. Load tier: if active-request spread exceeds `balance_abs_threshold` and the largest count
//!    exceeds `balance_rel_threshold` times the smallest, select the least-loaded worker.
//! 2. Cache tier: otherwise, if the largest *effective* KV overlap is strictly greater than
//!    `cache_threshold` of the request's block count, select the least-loaded worker holding that
//!    maximum overlap. Effective overlap is `device_blocks + host_cache_hit_weight * host_blocks`.
//! 3. Otherwise, select the least-loaded worker.
//!
//! Both load gates must hold to take step 1, so load displaces cache affinity only when the
//! imbalance is both large in absolute terms and disproportionate.
//! Step 1 reads the busiest and the least busy of all candidates, not the worker step 2 would
//! select: while one worker stays that far ahead, every request takes step 1, including one
//! whose prefix is cached on a lightly loaded worker.
//!
//! The tiers and their thresholds come from `experimental/sgl-router`'s `cache_aware_zmq`
//! policy, and the thresholds default to that router's values. Unlike that router, this policy
//! ranks by Dynamo's authoritative device and host-pinned KV overlap instead of an approximate
//! cache history, counts the incoming request in each worker's load, weighs that load by a
//! preferred taint, and samples ties uniformly instead of taking the first row.
//!
//! The weight on host-pinned blocks is the router-wide [`SelectionConfig::host_cache_hit_weight`]
//! (`DYN_ROUTER_HOST_CACHE_HIT_WEIGHT`, default 0.75), which the linear policy also reads.
//! Setting it to 0.0 ranks the cache tier by device overlap alone.
//!
//! A plain decode role and a zero `overlap_score_credit` take no cache inputs, so the policy
//! then selects the least-loaded worker.

use std::cell::RefCell;
use std::sync::Arc;

use dynamo_kv_router::plugins::worker_selection::*;

use parking_lot::Mutex;

/// Policy type selected under a `worker_selection` role.
pub const POLICY_TYPE: &str = "dynamo-two-tier-cost-fn";

type RandomStream = Option<Arc<Mutex<fastrand::Rng>>>;

/// The thresholds one policy runs with: the router's startup values, with a role's
/// `parameters` or a runtime update applied.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Thresholds {
    cache_threshold: f64,
    balance_abs_threshold: f64,
    balance_rel_threshold: f64,
}

impl From<TwoTierThresholds> for Thresholds {
    fn from(thresholds: TwoTierThresholds) -> Self {
        Self {
            cache_threshold: thresholds.cache_threshold(),
            balance_abs_threshold: thresholds.balance_abs_threshold(),
            balance_rel_threshold: thresholds.balance_rel_threshold(),
        }
    }
}

impl Thresholds {
    /// The complete parameter map, keyed by the `PATCH /router_policy` names.
    fn snapshot(&self) -> serde_json::Map<String, serde_json::Value> {
        [
            ("cache_threshold", self.cache_threshold),
            ("balance_abs_threshold", self.balance_abs_threshold),
            ("balance_rel_threshold", self.balance_rel_threshold),
        ]
        .into_iter()
        .map(|(name, value)| (name.to_owned(), serde_json::json!(value)))
        .collect()
    }
}

/// A role's `parameters`. An omitted key takes the router's value, so the threshold flags,
/// environment variables, and model-card values apply to a role that names this policy.
#[derive(Debug, Clone, Copy, Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Overrides {
    cache_threshold: Option<f64>,
    balance_abs_threshold: Option<f64>,
    balance_rel_threshold: Option<f64>,
}

impl Overrides {
    fn resolve(self, router: TwoTierThresholds) -> Thresholds {
        Thresholds {
            cache_threshold: self.cache_threshold.unwrap_or(router.cache_threshold()),
            balance_abs_threshold: self
                .balance_abs_threshold
                .unwrap_or(router.balance_abs_threshold()),
            balance_rel_threshold: self
                .balance_rel_threshold
                .unwrap_or(router.balance_rel_threshold()),
        }
    }
}

thread_local! {
    static REPLAY_TIES: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    static ACTIVE_REQUEST_COUNTS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

fn least_loaded(
    load: &[u64],
    rows: impl Iterator<Item = usize> + Clone,
    candidates: &[ScoredWorkerCandidate],
    rng: &RandomStream,
) -> Option<usize> {
    // Charge the incoming request too, so a preference distinguishes idle workers.
    let costs = |row: usize| {
        let multiplier = candidates[row].preferred_taint_multiplier().unwrap_or(1.0);
        (row, (load[row] as f64 + 1.0) * multiplier)
    };
    if let Some(rng) = rng {
        return REPLAY_TIES.with_borrow_mut(|ties| {
            ties.clear();
            let mut best = f64::INFINITY;
            for (row, cost) in rows.map(costs) {
                if cost < best {
                    best = cost;
                    ties.clear();
                }
                if cost == best {
                    ties.push(row);
                }
            }
            if ties.len() < 2 {
                return ties.first().copied();
            }
            ties.sort_unstable_by_key(|&row| {
                let worker = candidates[row].worker();
                (worker.worker_id, worker.dp_rank)
            });
            Some(ties[rng.lock().usize(0..ties.len())])
        });
    }
    // Integer loads tie often, so count the rows at the minimum and draw once: one RNG call
    // per selection, not one per tied row, and no buffered rows.
    let mut first = None;
    let mut best_cost = f64::INFINITY;
    let mut ties = 0;
    for (row, cost) in rows.clone().map(costs) {
        if cost < best_cost {
            best_cost = cost;
            first = Some(row);
            ties = 1;
        } else if cost == best_cost {
            ties += 1;
        }
    }
    if ties < 2 {
        return first;
    }
    // The same expression gives the same cost on both passes, so exact equality is intentional.
    let chosen = fastrand::usize(0..ties);
    if chosen == 0 {
        return first;
    }
    rows.map(costs)
        .filter(|&(_, cost)| cost == best_cost)
        .nth(chosen)
        .map(|(row, _)| row)
}

/// Add disjoint device and host matches with weighted host credit.
fn effective_overlap(cache: WorkerCacheInput<'_>, host_cache_weight: f64) -> f64 {
    cache.device_overlap_blocks() + host_cache_weight * cache.host_overlap_blocks()
}

/// Each row's active request count with the smallest and largest of them, read in one pass.
struct Load<'a> {
    counts: &'a [u64],
    min: u64,
    max: u64,
}

/// Apply the load gates, then weighted cache affinity, with least load as the fallback.
///
/// Cache and load rows must describe the same candidates in the same order. Empty or
/// mismatched inputs return `None`; a zero-block request falls back to least load.
fn select_row(
    thresholds: &Thresholds,
    host_cache_weight: f64,
    cache: WorkerCacheInputs<'_>,
    load: Load<'_>,
    request_blocks: u64,
    candidates: &[ScoredWorkerCandidate],
    rng: &RandomStream,
) -> Option<usize> {
    let Load {
        counts,
        min: min_load,
        max: max_load,
    } = load;
    if cache.is_empty() || cache.len() != counts.len() {
        return None;
    }

    if (max_load - min_load) as f64 > thresholds.balance_abs_threshold
        && max_load as f64 > thresholds.balance_rel_threshold * min_load as f64
    {
        return least_loaded(counts, 0..counts.len(), candidates, rng);
    }

    let max_overlap = cache
        .iter()
        .map(|item| effective_overlap(item, host_cache_weight))
        .max_by(f64::total_cmp)?;
    let cache_ratio = if request_blocks == 0 {
        0.0
    } else {
        max_overlap / request_blocks as f64
    };
    if cache_ratio > thresholds.cache_threshold {
        return least_loaded(
            counts,
            cache.iter().enumerate().filter_map(|(row, item)| {
                // Both values use the same expression, so exact equality is intentional.
                (effective_overlap(item, host_cache_weight) == max_overlap).then_some(row)
            }),
            candidates,
            rng,
        );
    }

    least_loaded(counts, 0..counts.len(), candidates, rng)
}

struct TwoTierCostFnPicker {
    thresholds: Thresholds,
    host_cache_weight: f64,
    rng: RandomStream,
    cache_enabled: bool,
}

impl WorkerPicker for TwoTierCostFnPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        // Active request counts, not `LOAD` rows: the host projects `LOAD` rows' decode cost
        // from every rank's overlap with active prompts, which this policy never reads.
        // Plain decode and zero-credit load-only configs omit `CACHE` so the host starts no indexer.
        if self.cache_enabled {
            WorkerInputs::CACHE | WorkerInputs::ACTIVE_REQUESTS | WorkerInputs::PREFERRED_TAINT
        } else {
            WorkerInputs::ACTIVE_REQUESTS | WorkerInputs::PREFERRED_TAINT
        }
    }

    /// Select a candidate row, reporting unavailable cache or load inputs as policy errors.
    fn pick(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        if input.is_empty() {
            return Err(WorkerSelectionPolicyError::failed("no eligible worker"));
        }
        if request.info().pinned_worker().is_some() {
            return Ok(0);
        }
        ACTIVE_REQUEST_COUNTS.with_borrow_mut(|counts| {
            counts.clear();
            let candidates = input.candidates();
            let rng = &self.rng;
            let mut min = u64::MAX;
            let mut max = 0;
            for row in 0..input.len() {
                let active = input.active_requests(row).ok_or_else(|| {
                    WorkerSelectionPolicyError::failed("active request counts unavailable")
                })?;
                min = min.min(active);
                max = max.max(active);
                counts.push(active);
            }
            if !self.cache_enabled {
                return least_loaded(counts, 0..counts.len(), candidates, rng)
                    .ok_or_else(|| WorkerSelectionPolicyError::failed("no eligible worker"));
            }
            let cache = input
                .cache()
                .ok_or_else(|| WorkerSelectionPolicyError::failed("cache input unavailable"))?;
            select_row(
                &self.thresholds,
                self.host_cache_weight,
                cache,
                Load { counts, min, max },
                request.request_blocks(),
                candidates,
                rng,
            )
            .ok_or_else(|| WorkerSelectionPolicyError::failed("no eligible worker"))
        })
    }
}

pub fn default_factory() -> WorkerSelectionPolicyFactory {
    default_factory_with_rng(None)
}

pub fn default_factory_with_rng(rng: RandomStream) -> WorkerSelectionPolicyFactory {
    factory(Overrides::default(), rng)
}

/// The parameter map the default policy starts with, as live selection and replay report it
/// for every role. It does not go through [`default_factory`], so a change of default must
/// re-export all three from the new default's module.
pub fn startup_policy_parameters(
    config: &SelectionConfig,
) -> serde_json::Map<String, serde_json::Value> {
    Overrides::default().resolve(config.two_tier()).snapshot()
}

/// Build a policy factory. Each key in `overrides` takes precedence over the router's value;
/// an omitted key follows the router.
fn factory(overrides: Overrides, rng: RandomStream) -> WorkerSelectionPolicyFactory {
    Arc::new(move |context| {
        let config = context.selection_config();
        let thresholds = overrides.resolve(config.two_tier());
        let role = context.worker_type();
        let cache_enabled = (role != WorkerType::Decode || config.conditional_disagg_enabled())
            && config.overlap_score_credit() != 0.0;
        let host_cache_weight = config.host_cache_hit_weight();
        let rng = rng.clone();
        let build = move |thresholds| {
            WorkerSelectionPolicy::new(
                role.as_str(),
                Vec::new(),
                Box::new(TwoTierCostFnPicker {
                    thresholds,
                    host_cache_weight,
                    cache_enabled,
                    rng: rng.clone(),
                }),
            )
            .with_exclusive_affinity(true)
        };
        build(thresholds).with_runtime_config(
            thresholds.snapshot(),
            Arc::new(move |values| {
                let thresholds: TwoTierThresholds =
                    serde_json::from_value(serde_json::Value::Object(values)).map_err(|error| {
                        RuntimePolicyError::InvalidParameters(error.to_string())
                    })?;
                thresholds
                    .validate()
                    .map_err(RuntimePolicyError::InvalidParameters)?;
                Ok(build(thresholds.into()))
            }),
        )
    })
}

/// Build a policy factory from a role's `parameters`. Its policies draw ties from `rng`.
fn provider(
    parameters: &WorkerSelectionPolicyParameters,
    rng: RandomStream,
) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyProviderError> {
    // `TwoTierThresholds` rejects an out-of-range value. The defaults it fills in for omitted
    // keys are valid, so this checks exactly the keys the role sets.
    let supplied: TwoTierThresholds = parameters.deserialize()?;
    supplied
        .validate()
        .map_err(WorkerSelectionPolicyProviderError::new)?;

    Ok(factory(parameters.deserialize()?, rng))
}

pub fn register(
    registry: &mut RouterPluginRegistry,
    rng: RandomStream,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    registry.register_worker_selection(
        POLICY_TYPE,
        Arc::new(move |parameters| provider(parameters, rng.clone())),
    )
}

#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::testing::{CaseWorker, SelectionCase};
    use dynamo_worker_selection::host::{SelectionConfigHostExt, TwoTierThresholdsHostExt};

    use super::*;

    const BLOCK_SIZE: u32 = 16;
    /// Ten blocks, so five overlapping blocks sit exactly on the 0.5 threshold.
    const TEN_BLOCKS: usize = 160;
    const A: u64 = 29;
    const B: u64 = 41;

    fn worker(id: u64) -> WorkerWithDpRank {
        WorkerWithDpRank::from_worker_id(id)
    }

    fn defaults() -> Thresholds {
        TwoTierThresholds::default().into()
    }

    /// Select among workers given as `(worker_id, device_overlap_blocks, active_requests)`.
    fn select(workers: [(u64, usize, usize); 2]) -> WorkerWithDpRank {
        select_with(defaults(), workers)
    }

    /// Apply custom parameters to device-only fixtures by supplying zero host overlap.
    fn select_with(thresholds: Thresholds, workers: [(u64, usize, usize); 2]) -> WorkerWithDpRank {
        select_tiers(
            thresholds,
            workers.map(|(id, device_blocks, active)| (id, device_blocks, 0, active)),
            SelectionConfig::default(),
        )
    }

    /// Select with `(worker_id, device_blocks, host_blocks, active_requests)` fixtures.
    fn select_tiers<const N: usize>(
        thresholds: Thresholds,
        workers: [(u64, usize, usize, usize); N],
        config: SelectionConfig,
    ) -> WorkerWithDpRank {
        let mut case = SelectionCase::new(TEN_BLOCKS, BLOCK_SIZE);
        for (id, device_blocks, host_blocks, active_requests) in workers {
            case.set_worker(
                id,
                CaseWorker::new()
                    .device_overlap_blocks(device_blocks)
                    .host_overlap_blocks(host_blocks)
                    .active_requests(active_requests)
                    .total_kv_blocks(1024),
            );
        }

        let policy = WorkerSelectionPolicy::new(
            "test",
            Vec::new(),
            Box::new(TwoTierCostFnPicker {
                thresholds,
                cache_enabled: true,
                host_cache_weight: config.host_cache_hit_weight(),
                rng: None,
            }),
        );
        case.select(&policy).unwrap()
    }

    #[test]
    fn samples_ties_in_both_tiers_and_the_fallback() {
        fastrand::seed(42);
        for (device_blocks, active_requests) in [(0, 0), (8, 4)] {
            let workers = [
                (A, device_blocks, active_requests),
                (B, device_blocks, active_requests),
            ];
            let observed: std::collections::HashSet<_> = (0..32).map(|_| select(workers)).collect();
            assert_eq!(observed, [worker(A), worker(B)].into());
        }
        let chosen: std::collections::HashSet<_> = (0..32)
            .map(|_| {
                select_tiers(
                    defaults(),
                    [(A, 0, 0, 0), (B, 0, 0, 0), (42, 10, 0, 40)],
                    SelectionConfig::default(),
                )
            })
            .collect();
        assert_eq!(chosen, [worker(A), worker(B)].into());
    }

    #[test]
    fn plain_decode_and_zero_credit_omit_cache_inputs() {
        let partition = RoutingPartitionRef::new("model", "default");
        let build = |config: &SelectionConfig, role: WorkerType| {
            default_factory()(WorkerSelectionPolicyContext::new(config, role, partition))
        };
        let plain = build(&SelectionConfig::default(), WorkerType::Decode);
        assert_eq!(
            plain.required_worker_inputs(),
            WorkerInputs::ACTIVE_REQUESTS | WorkerInputs::PREFERRED_TAINT
        );
        assert!(plain.uses_exclusive_affinity_target());

        let zero_credit = build(
            &SelectionConfig::default().with_overlap_score_credit(0.0),
            WorkerType::Aggregated,
        );
        assert_eq!(
            zero_credit.required_worker_inputs(),
            WorkerInputs::ACTIVE_REQUESTS | WorkerInputs::PREFERRED_TAINT
        );

        let conditional = build(
            &SelectionConfig::default().with_conditional_disagg_enabled(true),
            WorkerType::Decode,
        );
        assert_eq!(
            conditional.required_worker_inputs(),
            WorkerInputs::CACHE | WorkerInputs::ACTIVE_REQUESTS | WorkerInputs::PREFERRED_TAINT
        );
    }

    #[test]
    fn cache_tier_outranks_a_less_loaded_worker() {
        // Six GPU blocks outrank six CPU blocks and clear the 0.5 threshold despite more load.
        assert_eq!(
            select_tiers(
                defaults(),
                [(A, 0, 6, 0), (B, 6, 0, 4)],
                SelectionConfig::default(),
            ),
            worker(B)
        );
    }

    #[test]
    fn cache_tier_threshold_is_strict() {
        // Five of ten blocks is exactly 0.5, so the comparison fails and load decides.
        assert_eq!(select([(A, 0, 0), (B, 5, 4)]), worker(A));
    }

    #[test]
    fn parameters_override_the_upstream_defaults() {
        // Three of ten blocks is 0.3: below the 0.5 default, above a tuned 0.2 threshold.
        let workers = [(A, 0, 0), (B, 3, 4)];
        assert_eq!(select(workers), worker(A));

        let tuned = Thresholds {
            cache_threshold: 0.2,
            ..defaults()
        };
        assert_eq!(select_with(tuned, workers), worker(B));
    }

    /// CPU-only and mixed residency both provide six effective blocks at the default weight.
    #[test]
    fn host_overlap_can_win_the_cache_tier() {
        for (device_blocks, host_blocks) in [(0, 8), (3, 4)] {
            assert_eq!(
                select_tiers(
                    defaults(),
                    [(A, 0, 0, 0), (B, device_blocks, host_blocks, 4)],
                    SelectionConfig::default(),
                ),
                worker(B)
            );
        }
    }

    /// The weight is the router's `host_cache_hit_weight`; zero disables CPU cache affinity.
    #[test]
    fn host_cache_weight_follows_router_config() {
        for (router_weight, expected) in [(0.75, B), (0.25, A), (0.0, A)] {
            let config = SelectionConfig::default().with_host_cache_hit_weight(router_weight);
            assert_eq!(
                select_tiers(defaults(), [(A, 0, 0, 0), (B, 0, 8, 4)], config),
                worker(expected)
            );
        }
    }

    #[test]
    fn rejects_out_of_range_parameters() {
        let cache = |v| {
            TwoTierThresholds::default()
                .with_cache_threshold(v)
                .validate()
        };
        let ratio = |v| {
            TwoTierThresholds::default()
                .with_balance_rel_threshold(v)
                .validate()
        };

        assert!(cache(-0.1).is_err() && cache(1.1).is_err() && cache(f64::NAN).is_err());
        assert!(ratio(0.9).is_err() && ratio(f64::NAN).is_err());
        assert!(TwoTierThresholds::default().validate().is_ok());
    }

    #[test]
    fn load_tier_needs_both_gates() {
        // Spread 40 > 32 and 40 > 1.1 * 0: the load tier fires and ignores B's full overlap.
        assert_eq!(select([(A, 0, 0), (B, 10, 40)]), worker(A));
        // Spread 64 > 32, but 704 is not > 1.1 * 640, so the cache tier still decides. This pair
        // straddles the ratio boundary: 705 would clear it and take the load tier.
        assert_eq!(select([(A, 0, 640), (B, 10, 704)]), worker(B));
        assert_eq!(select([(A, 0, 640), (B, 10, 705)]), worker(A));
    }
}
