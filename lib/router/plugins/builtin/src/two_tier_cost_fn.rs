// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two-tier worker-selection cost function.
//!
//! Dynamo's built-in selector folds cache overlap and load into one additive cost. This policy
//! instead ranks on two tiers, taking the first that applies. For each eligible worker it reads
//! device and host-pinned KV overlap and active-request count, then:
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
//!
//! The thresholds and selection order are the exact implementation ported from
//! `experimental/sgl-router`'s `cache_aware_zmq` policy, using Dynamo's authoritative device-KV
//! overlap instead of that router's own approximate cache history. The thresholds are exposed as
//! instance parameters defaulting to that router's values.
//!
//! The weight on host-pinned blocks is the router-wide [`SelectionConfig::host_cache_hit_weight`]
//! (`DYN_ROUTER_HOST_CACHE_HIT_WEIGHT`, default 0.75), the same one the built-in selector uses.
//! Setting it to 0.0 reproduces the ported router's device-only cache ranking.
//!
//! Ties between equally ranked workers are sampled uniformly.

use std::cell::RefCell;
use std::sync::Arc;

use dynamo_kv_router::plugins::worker_selection::*;

use crate::default::sample_minimum;

/// Policy type selected under a `worker_selection` role.
pub const POLICY_TYPE: &str = "dynamo-two-tier-cost-fn";

/// Keep these equal to `experimental/sgl-router`'s `cache_aware_zmq` defaults, so an instance
/// uses the same load gates and cache threshold.
const DEFAULT_CACHE_THRESHOLD: f64 = 0.5;
const DEFAULT_BALANCE_ABS_THRESHOLD: usize = 32;
const DEFAULT_BALANCE_REL_THRESHOLD: f64 = 1.1;

/// Tunables for [`POLICY_TYPE`], named after their `sgl-router` counterparts.
///
/// Every field is optional. Unknown keys are rejected at startup rather than ignored,
/// so a misremembered name fails loudly.
#[derive(Debug, Clone, Copy, serde::Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Parameters {
    /// Minimum effective cache overlap on the best worker, as a fraction of request blocks,
    /// before the cache tier applies. Compared strictly.
    cache_threshold: f64,
    /// Minimum active-request spread before the load tier applies.
    balance_abs_threshold: usize,
    /// Minimum ratio of largest to smallest active-request count before the load tier applies.
    balance_rel_threshold: f64,
}

/// Startup values consumed by the picker: the tunables plus the router's host-cache weight.
struct PolicyParameters {
    cache_threshold: f64,
    balance_abs_threshold: usize,
    balance_rel_threshold: f64,
    host_cache_weight: f64,
}

impl Default for Parameters {
    /// Use the upstream load gates and cache threshold.
    fn default() -> Self {
        Self {
            cache_threshold: DEFAULT_CACHE_THRESHOLD,
            balance_abs_threshold: DEFAULT_BALANCE_ABS_THRESHOLD,
            balance_rel_threshold: DEFAULT_BALANCE_REL_THRESHOLD,
        }
    }
}

impl Parameters {
    /// Attach the router's host-cache weight.
    fn resolve(self, config: &SelectionConfig) -> PolicyParameters {
        PolicyParameters {
            cache_threshold: self.cache_threshold,
            balance_abs_threshold: self.balance_abs_threshold,
            balance_rel_threshold: self.balance_rel_threshold,
            host_cache_weight: config.host_cache_hit_weight(),
        }
    }

    /// Reject invalid thresholds before constructing the policy.
    fn validate(&self) -> Result<(), WorkerSelectionPolicyProviderError> {
        if !self.cache_threshold.is_finite() || !(0.0..=1.0).contains(&self.cache_threshold) {
            return Err(WorkerSelectionPolicyProviderError::new(
                "cache_threshold must be a finite number between 0.0 and 1.0",
            ));
        }
        if !self.balance_rel_threshold.is_finite() || self.balance_rel_threshold < 1.0 {
            return Err(WorkerSelectionPolicyProviderError::new(
                "balance_rel_threshold must be a finite number greater than or equal to 1.0",
            ));
        }
        Ok(())
    }
}

thread_local! {
    /// Each row's active request count, read once per pick.
    static ACTIVE_REQUEST_COUNTS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

fn least_loaded(load: &[u64], rows: impl Iterator<Item = usize>) -> Option<usize> {
    sample_minimum(rows.map(|row| (row, load[row])), u64::MAX, |ties| {
        fastrand::usize(0..ties)
    })
}

/// Add disjoint device and host matches with weighted host credit.
fn effective_overlap(cache: WorkerCacheInput<'_>, host_cache_weight: f64) -> f64 {
    cache.device_overlap_blocks() + host_cache_weight * cache.host_overlap_blocks()
}

/// Apply the load gates, then weighted cache affinity, with least load as the fallback.
///
/// `load` holds each row's active request count. Cache and load rows must describe the same
/// candidates in the same order. Empty or mismatched inputs return `None`; a zero-block
/// request falls back to least load.
fn select_row(
    parameters: &PolicyParameters,
    cache: WorkerCacheInputs<'_>,
    load: &[u64],
    request_blocks: u64,
) -> Option<usize> {
    if cache.is_empty() || cache.len() != load.len() {
        return None;
    }

    let min_load = load.iter().copied().min()?;
    let max_load = load.iter().copied().max()?;
    if max_load.saturating_sub(min_load) > parameters.balance_abs_threshold as u64
        && (max_load as f64) > parameters.balance_rel_threshold * (min_load as f64)
    {
        return least_loaded(load, 0..load.len());
    }

    let max_overlap = cache
        .iter()
        .map(|item| effective_overlap(item, parameters.host_cache_weight))
        .max_by(f64::total_cmp)?;
    let cache_ratio = if request_blocks == 0 {
        0.0
    } else {
        max_overlap / request_blocks as f64
    };
    if cache_ratio > parameters.cache_threshold {
        return least_loaded(
            load,
            cache.iter().enumerate().filter_map(|(row, item)| {
                // Both values use the same expression, so exact equality is intentional.
                (effective_overlap(item, parameters.host_cache_weight) == max_overlap)
                    .then_some(row)
            }),
        );
    }

    least_loaded(load, 0..load.len())
}

struct TwoTierCostFnPicker {
    parameters: PolicyParameters,
    cache_enabled: bool,
}

impl WorkerPicker for TwoTierCostFnPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        // Active request counts, not `LOAD` rows: the host projects `LOAD` rows' decode cost
        // from every rank's overlap with active prompts, which this policy never reads.
        // Plain decode and zero-credit load-only configs omit `CACHE` so the host starts no indexer.
        if self.cache_enabled {
            WorkerInputs::CACHE | WorkerInputs::ACTIVE_REQUESTS
        } else {
            WorkerInputs::ACTIVE_REQUESTS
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
        ACTIVE_REQUEST_COUNTS.with_borrow_mut(|load| {
            load.clear();
            for row in 0..input.len() {
                load.push(input.active_requests(row).ok_or_else(|| {
                    WorkerSelectionPolicyError::failed("active request counts unavailable")
                })?);
            }
            if !self.cache_enabled {
                return least_loaded(load, 0..load.len())
                    .ok_or_else(|| WorkerSelectionPolicyError::failed("no eligible worker"));
            }
            let cache = input
                .cache()
                .ok_or_else(|| WorkerSelectionPolicyError::failed("cache input unavailable"))?;
            select_row(&self.parameters, cache, load, request.request_blocks())
                .ok_or_else(|| WorkerSelectionPolicyError::failed("no eligible worker"))
        })
    }
}

pub fn default_factory() -> WorkerSelectionPolicyFactory {
    factory(Parameters::default())
}

fn factory(parameters: Parameters) -> WorkerSelectionPolicyFactory {
    Arc::new(move |context| {
        let config = context.selection_config();
        let cache_enabled = (context.worker_type() != WorkerType::Decode
            || config.conditional_disagg_enabled())
            && config.overlap_score_credit() != 0.0;
        WorkerSelectionPolicy::new(
            context.worker_type().as_str(),
            Vec::new(),
            Box::new(TwoTierCostFnPicker {
                parameters: parameters.resolve(config),
                cache_enabled,
            }),
        )
        .with_exclusive_affinity(true)
    })
}

/// Build a policy factory with instance overrides taking precedence over router settings.
fn provider(
    parameters: &WorkerSelectionPolicyParameters,
) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyProviderError> {
    let parameters: Parameters = parameters.deserialize()?;
    parameters.validate()?;

    Ok(factory(parameters))
}

pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    registry.register_worker_selection(POLICY_TYPE, Arc::new(provider))
}

#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::testing::{CaseWorker, SelectionCase};
    use dynamo_worker_selection::host::SelectionConfigHostExt;

    use super::*;

    const BLOCK_SIZE: u32 = 16;
    /// Ten blocks, so five overlapping blocks sit exactly on the 0.5 threshold.
    const TEN_BLOCKS: usize = 160;
    const A: u64 = 29;
    const B: u64 = 41;

    fn worker(id: u64) -> WorkerWithDpRank {
        WorkerWithDpRank::from_worker_id(id)
    }

    /// Select among workers given as `(worker_id, device_overlap_blocks, active_requests)`.
    fn select(workers: [(u64, usize, usize); 2]) -> WorkerWithDpRank {
        select_with(Parameters::default(), workers)
    }

    /// Apply custom parameters to device-only fixtures by supplying zero host overlap.
    fn select_with(parameters: Parameters, workers: [(u64, usize, usize); 2]) -> WorkerWithDpRank {
        select_tiers(
            parameters,
            workers.map(|(id, device_blocks, active)| (id, device_blocks, 0, active)),
            SelectionConfig::default(),
        )
    }

    /// Select with `(worker_id, device_blocks, host_blocks, active_requests)` fixtures.
    fn select_tiers<const N: usize>(
        parameters: Parameters,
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
        let parameters = parameters.resolve(&config);
        let policy = WorkerSelectionPolicy::new(
            "test",
            Vec::new(),
            Box::new(TwoTierCostFnPicker {
                parameters,
                cache_enabled: true,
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
                    Parameters::default(),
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
            WorkerInputs::ACTIVE_REQUESTS
        );
        assert!(plain.uses_exclusive_affinity_target());

        let zero_credit = build(
            &SelectionConfig::default().with_overlap_score_credit(0.0),
            WorkerType::Aggregated,
        );
        assert_eq!(
            zero_credit.required_worker_inputs(),
            WorkerInputs::ACTIVE_REQUESTS
        );

        let conditional = build(
            &SelectionConfig::default().with_conditional_disagg_enabled(true),
            WorkerType::Decode,
        );
        assert_eq!(
            conditional.required_worker_inputs(),
            WorkerInputs::CACHE | WorkerInputs::ACTIVE_REQUESTS
        );
    }

    #[test]
    fn cache_tier_outranks_a_less_loaded_worker() {
        // Six GPU blocks outrank six CPU blocks and clear the 0.5 threshold despite more load.
        assert_eq!(
            select_tiers(
                Parameters::default(),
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

        let tuned = Parameters {
            cache_threshold: 0.2,
            ..Parameters::default()
        };
        assert_eq!(select_with(tuned, workers), worker(B));
    }

    /// CPU-only and mixed residency both provide six effective blocks at the default weight.
    #[test]
    fn host_overlap_can_win_the_cache_tier() {
        for (device_blocks, host_blocks) in [(0, 8), (3, 4)] {
            assert_eq!(
                select_tiers(
                    Parameters::default(),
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
                select_tiers(Parameters::default(), [(A, 0, 0, 0), (B, 0, 8, 4)], config),
                worker(expected)
            );
        }
    }

    #[test]
    fn rejects_out_of_range_parameters() {
        let cache = |v| {
            Parameters {
                cache_threshold: v,
                ..Default::default()
            }
            .validate()
        };
        let ratio = |v| {
            Parameters {
                balance_rel_threshold: v,
                ..Default::default()
            }
            .validate()
        };

        assert!(cache(-0.1).is_err() && cache(1.1).is_err() && cache(f64::NAN).is_err());
        assert!(ratio(0.9).is_err() && ratio(f64::NAN).is_err());
        assert!(Parameters::default().validate().is_ok());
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
