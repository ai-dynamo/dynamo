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
//! Both load gates must hold to take step 1. In step 2, `prefill_gate_tokens` can divert
//! a request that tracks prefill to the cheapest eligible worker. Equal costs on diversion
//! resolve by worker ID and DP rank.
//!
//! The default thresholds and selection order are ported from
//! `experimental/sgl-router`'s `cache_aware_zmq` policy, using Dynamo's authoritative device-KV
//! overlap instead of that router's own approximate cache history. The thresholds are exposed as
//! instance parameters defaulting to that router's values.
//!
//! The weight on host-pinned blocks is the router-wide [`SelectionConfig::host_cache_hit_weight`]
//! (`DYN_ROUTER_HOST_CACHE_HIT_WEIGHT`, default 0.75), the same one the built-in selector uses.
//! Setting it to 0.0 reproduces the ported router's device-only cache ranking.
//!
//! By default, ties between workers resolve on candidate row order, which the host leaves
//! unspecified. This matches the ported implementation; note that Dynamo's built-in selector
//! instead samples uniformly among ties.

use std::cell::RefCell;
use std::sync::Arc;

use dynamo_kv_router::plugins::worker_selection::*;

/// Policy type selected under a `worker_selection` role.
pub const POLICY_TYPE: &str = "dynamo-two-tier-cost-fn";

/// Keep these equal to `experimental/sgl-router`'s `cache_aware_zmq` defaults, so an instance
/// uses the same load gates and cache threshold.
const DEFAULT_CACHE_THRESHOLD: f64 = 0.5;
const DEFAULT_BALANCE_ABS_THRESHOLD: usize = 32;
const DEFAULT_BALANCE_REL_THRESHOLD: f64 = 1.1;

/// Tunables for [`POLICY_TYPE`].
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
    /// Extra tokens the best cache match may cost. None disables the gate.
    prefill_gate_tokens: Option<usize>,
    /// Weight of the projected decode footprint in the gate's token estimate.
    kv_weight: f64,
}

/// Startup values consumed by the picker: the tunables plus the router's host-cache weight.
struct PolicyParameters {
    cache_threshold: f64,
    balance_abs_threshold: usize,
    balance_rel_threshold: f64,
    host_cache_weight: f64,
    prefill_gate_tokens: Option<usize>,
    kv_weight: f64,
}

impl Default for Parameters {
    /// Use the upstream load gates and cache threshold.
    fn default() -> Self {
        Self {
            cache_threshold: DEFAULT_CACHE_THRESHOLD,
            balance_abs_threshold: DEFAULT_BALANCE_ABS_THRESHOLD,
            balance_rel_threshold: DEFAULT_BALANCE_REL_THRESHOLD,
            prefill_gate_tokens: None,
            kv_weight: 0.0,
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
            prefill_gate_tokens: self.prefill_gate_tokens,
            kv_weight: self.kv_weight,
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
        if !self.kv_weight.is_finite() || self.kv_weight < 0.0 {
            return Err(WorkerSelectionPolicyProviderError::new(
                "kv_weight must be finite and non-negative",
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
    rows.min_by_key(|&row| load[row])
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
    request: &WorkerSelectionRequest<'_>,
    input: WorkerInputView<'_>,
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
    let request_blocks = request.request_blocks();
    let cache_ratio = if request_blocks == 0 {
        0.0
    } else {
        max_overlap / request_blocks as f64
    };
    if cache_ratio > parameters.cache_threshold {
        let best = least_loaded(
            load,
            cache.iter().enumerate().filter_map(|(row, item)| {
                // Both values use the same expression, so exact equality is intentional.
                (effective_overlap(item, parameters.host_cache_weight) == max_overlap)
                    .then_some(row)
            }),
        )?;
        return gate_cache_match(parameters, request, input, best);
    }

    least_loaded(load, 0..load.len())
}

fn gate_cache_match(
    parameters: &PolicyParameters,
    request: &WorkerSelectionRequest<'_>,
    input: WorkerInputView<'_>,
    best: usize,
) -> Option<usize> {
    let Some(gate) = parameters
        .prefill_gate_tokens
        .filter(|_| request.tracks_prefill_tokens())
    else {
        return Some(best);
    };

    let cache = input.cache()?;
    let loads = input.load()?;
    let candidates = input.candidates();
    let prompt = request.info().isl_tokens();
    let block_size = f64::from(request.block_size());
    let cost = |cache: WorkerCacheInput<'_>, load: &WorkerLoadInput| {
        let uncached = prompt.saturating_sub(cache.accounting_cache_estimate().1);
        let prefill = load.active_prefill_tokens().saturating_add(uncached);
        let kv = parameters.kv_weight * load.decode_cost_blocks() * block_size;
        (prefill as f64 + kv).min(f64::MAX)
    };
    let best_cost = cost(cache.get(best)?, loads.get(best)?);
    let (cheapest, min_cost) = cache
        .iter()
        .zip(loads)
        .map(|(cache, load)| cost(cache, load))
        .enumerate()
        .min_by(|(a, x), (b, y)| {
            x.total_cmp(y)
                .then_with(|| candidates[*a].worker().cmp(&candidates[*b].worker()))
        })?;
    Some(if best_cost > min_cost + gate as f64 {
        cheapest
    } else {
        best
    })
}

struct TwoTierCostFnPicker {
    parameters: PolicyParameters,
}

impl WorkerPicker for TwoTierCostFnPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        // Only the gate needs the host's per-rank load projections.
        if self.parameters.prefill_gate_tokens.is_some() {
            WorkerInputs::CACHE | WorkerInputs::LOAD
        } else {
            WorkerInputs::CACHE | WorkerInputs::ACTIVE_REQUESTS
        }
    }

    /// Select a candidate row, reporting unavailable cache or load inputs as policy errors.
    fn pick(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        let cache = input
            .cache()
            .ok_or_else(|| WorkerSelectionPolicyError::failed("cache input unavailable"))?;
        ACTIVE_REQUEST_COUNTS.with_borrow_mut(|load| {
            load.clear();
            if let Some(loads) = input.load() {
                load.extend(loads.iter().map(|row| row.active_requests() as u64));
            } else {
                for row in 0..input.len() {
                    load.push(input.active_requests(row).ok_or_else(|| {
                        WorkerSelectionPolicyError::failed("active request counts unavailable")
                    })?);
                }
            }
            select_row(&self.parameters, cache, load, request, input)
                .ok_or_else(|| WorkerSelectionPolicyError::failed("no eligible worker"))
        })
    }
}

/// Build a policy factory with instance overrides taking precedence over router settings.
fn provider(
    parameters: &WorkerSelectionPolicyParameters,
) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyProviderError> {
    let parameters: Parameters = parameters.deserialize()?;
    parameters.validate()?;

    Ok(Arc::new(move |context| {
        WorkerSelectionPolicy::new(
            context.worker_type().as_str(),
            Vec::new(),
            Box::new(TwoTierCostFnPicker {
                parameters: parameters.resolve(context.selection_config()),
            }),
        )
    }))
}

pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    registry.register_worker_selection(POLICY_TYPE, Arc::new(provider))
}

#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::testing::{CaseWorker, SelectionCase, registered_policy};
    use dynamo_worker_selection::host::{SelectionConfigHostExt, WorkerSelectionRequestHostExt};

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
    fn select_tiers(
        parameters: Parameters,
        workers: [(u64, usize, usize, usize); 2],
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
            Box::new(TwoTierCostFnPicker { parameters }),
        );
        case.select(&policy).unwrap()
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

    fn policy(yaml: &str) -> Result<WorkerSelectionPolicy, WorkerSelectionPolicyRegistryError> {
        let mut registry = RouterPluginRegistry::default();
        register(&mut registry).unwrap();
        registered_policy(&registry, POLICY_TYPE, yaml, WorkerType::Aggregated)
    }

    // A costs 160 tokens. B has 160 booked and 32 uncached, plus four decode blocks.
    fn queued_match() -> SelectionCase {
        SelectionCase::new(TEN_BLOCKS, BLOCK_SIZE)
            .worker(A, CaseWorker::new())
            .worker(
                B,
                CaseWorker::new()
                    .device_overlap_blocks(8)
                    .active_prefill_tokens(160)
                    .active_decode_blocks(4),
            )
    }

    #[test]
    fn disabled_gate_keeps_cache_affinity_without_load_projections() {
        for yaml in ["", "prefill_gate_tokens: null", "kv_weight: 0.25"] {
            let policy = policy(yaml).unwrap();
            assert_eq!(
                policy.required_worker_inputs(),
                WorkerInputs::CACHE | WorkerInputs::ACTIVE_REQUESTS
            );
            assert_eq!(queued_match().select(&policy).unwrap(), worker(B));
        }
    }

    #[test]
    fn gate_diverts_only_above_the_token_limit() {
        for (gate, expected) in [(33, B), (32, B), (31, A), (0, A)] {
            let policy = policy(&format!("prefill_gate_tokens: {gate}")).unwrap();
            assert_eq!(queued_match().select(&policy).unwrap(), worker(expected));
        }
    }

    #[test]
    fn kv_weight_converts_decode_blocks_to_tokens() {
        // Four blocks at 16 tokens and weight 0.25 add 16 tokens to B's 32-token excess.
        for (weight, gate, expected) in [(0.0, 47, B), (0.25, 47, A), (0.25, 48, B)] {
            let policy =
                policy(&format!("prefill_gate_tokens: {gate}\nkv_weight: {weight}")).unwrap();
            assert_eq!(queued_match().select(&policy).unwrap(), worker(expected));
        }
    }

    #[test]
    fn untracked_request_ignores_the_gate() {
        // SelectionCase always tracks prefill. Give the picker the same rows without tracking.
        struct Untracked(TwoTierCostFnPicker);

        impl WorkerPicker for Untracked {
            fn required_worker_inputs(&self) -> WorkerInputs {
                self.0.required_worker_inputs()
            }

            fn pick(
                &self,
                request: &WorkerSelectionRequest<'_>,
                input: WorkerInputView<'_>,
            ) -> Result<usize, WorkerSelectionPolicyError> {
                let request = WorkerSelectionRequest::new(request.info(), request.block_size())
                    .with_prefill_tracking(false);
                self.0.pick(&request, input)
            }
        }

        let parameters = Parameters {
            prefill_gate_tokens: Some(0),
            kv_weight: 0.25,
            ..Default::default()
        }
        .resolve(&SelectionConfig::default());
        let policy = WorkerSelectionPolicy::new(
            "test",
            vec![],
            Box::new(Untracked(TwoTierCostFnPicker { parameters })),
        );
        assert_eq!(queued_match().select(&policy).unwrap(), worker(B));
    }

    #[test]
    fn gate_preserves_weighted_cache_ranking_within_budget() {
        // B holds seven effective blocks to A's six, so its 32 booked tokens cost 16 extra.
        let case = SelectionCase::new(TEN_BLOCKS, BLOCK_SIZE)
            .worker(A, CaseWorker::new().device_overlap_blocks(6))
            .worker(
                B,
                CaseWorker::new()
                    .device_overlap_blocks(4)
                    .host_overlap_blocks(4)
                    .active_prefill_tokens(32),
            );
        for (gate, expected) in [(16, B), (15, A)] {
            let policy = policy(&format!("prefill_gate_tokens: {gate}")).unwrap();
            assert_eq!(case.select(&policy).unwrap(), worker(expected));
        }
    }

    #[test]
    fn gate_only_compares_eligible_workers_and_breaks_cost_ties_by_id() {
        let policy = policy("prefill_gate_tokens: 0").unwrap();
        let case = queued_match().worker(7, CaseWorker::new().active_requests(1));
        assert_eq!(case.select(&policy).unwrap(), worker(7));
        assert_eq!(
            case.allowed_worker_ids([B]).select(&policy).unwrap(),
            worker(B)
        );
    }

    #[test]
    fn gate_leaves_load_tier_and_weak_matches_alone() {
        let parameters = Parameters {
            prefill_gate_tokens: Some(0),
            ..Default::default()
        };
        assert_eq!(select_with(parameters, [(A, 0, 0), (B, 10, 40)]), worker(A));
        assert_eq!(select_with(parameters, [(A, 0, 0), (B, 5, 4)]), worker(A));
    }

    #[test]
    fn gate_handles_large_token_estimates() {
        let case = SelectionCase::new(TEN_BLOCKS, BLOCK_SIZE)
            .worker(A, CaseWorker::new())
            .worker(
                B,
                CaseWorker::new()
                    .device_overlap_blocks(8)
                    .active_prefill_tokens(usize::MAX),
            );
        assert_eq!(case.select(&policy("").unwrap()).unwrap(), worker(B));
        assert_eq!(
            case.select(&policy("prefill_gate_tokens: 0").unwrap())
                .unwrap(),
            worker(A)
        );
    }

    #[test]
    fn rejects_invalid_kv_weights_at_startup() {
        for weight in ["-0.1", ".nan", ".inf", "-.inf"] {
            let result = policy(&format!("kv_weight: {weight}"));
            assert!(matches!(
                result,
                Err(WorkerSelectionPolicyRegistryError::Provider { source, .. })
                    if source.to_string().contains("kv_weight")
            ));
        }
    }
}
