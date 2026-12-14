// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two-tier worker-selection cost function.
//!
//! Dynamo's built-in selector folds cache overlap and load into one additive cost. This policy
//! instead ranks on two tiers, taking the first that applies. For each eligible worker it reads
//! device and host-pinned KV overlap and active-request count, then:
//!
//! 1. Load tier: if active-request spread exceeds `balance_abs_threshold` and the largest count
//!    exceeds `balance_rel_threshold` times the smallest, select the worker with the fewest active
//!    requests.
//! 2. Cache tier: otherwise, if the largest *effective* KV overlap is strictly greater than
//!    `cache_threshold` of the request's block count, select the least-loaded worker holding that
//!    maximum overlap. Effective overlap is `device_blocks + host_cache_hit_weight * host_blocks`.
//! 3. Otherwise, select the least-loaded worker.
//!
//! Both load gates must hold to take step 1, so load displaces cache affinity only when the
//! imbalance is both large in absolute terms and disproportionate.
//!
//! In steps 2 and 3, "least loaded" means fewest active requests. With `load: prefill_tokens` it
//! means fewest whole prefill batches once the request is booked, then fewest active requests: the
//! worker's booked prefill tokens plus the request's tokens not cached on it (none when the
//! request does not track prefill tokens), divided by its prefill budget and rounded down. Less
//! than one batch is one engine step of prefill, so it does not outweigh request counts. The
//! budget is the worker's `max_num_batched_tokens`; a worker that reports none or 0 gets the
//! router's default, as the busy thresholds do, which in practice ranks it by request counts.
//! Step 1 picks by active requests in both modes, since that is what its gates compare.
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
//! Ties between equally ranked workers resolve on candidate row order, which the host leaves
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
    /// What the cache tier's ties and the fallback rank workers by. The load tier compares and
    /// picks by active requests whichever is set.
    load: Load,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum Load {
    /// Fewest active requests, as `sgl-router` ranks them.
    #[default]
    ActiveRequests,
    /// Fewest whole prefill batches once the request is booked, then fewest active requests. A
    /// worker's batches are its booked prefill tokens plus the request's tokens the host's cache
    /// estimate does not cover (none when the request does not track prefill tokens), divided by
    /// its `max_num_batched_tokens` and rounded down. A worker that reports none or 0 gets the
    /// router's default budget, so in practice ranks by requests.
    PrefillTokens,
}

/// Startup values consumed by the picker: the tunables plus the router's host-cache weight.
struct PolicyParameters {
    cache_threshold: f64,
    balance_abs_threshold: usize,
    balance_rel_threshold: f64,
    load: Load,
    host_cache_weight: f64,
}

impl Default for Parameters {
    /// Use the upstream load gates and cache threshold.
    fn default() -> Self {
        Self {
            cache_threshold: DEFAULT_CACHE_THRESHOLD,
            balance_abs_threshold: DEFAULT_BALANCE_ABS_THRESHOLD,
            balance_rel_threshold: DEFAULT_BALANCE_REL_THRESHOLD,
            load: Load::default(),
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
            load: self.load,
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

/// One row's load. The cache tier's ties and the fallback rank rows by these fields in order,
/// then by row order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct RowLoad {
    /// Whole prefill batches once the request is booked; zero under [`Load::ActiveRequests`].
    prefill_batches: u64,
    active_requests: u64,
}

thread_local! {
    /// Each row's load, read once per pick.
    static ROW_LOADS: RefCell<Vec<RowLoad>> = const { RefCell::new(Vec::new()) };
}

fn least_loaded(load: &[RowLoad], rows: impl Iterator<Item = usize>) -> Option<usize> {
    rows.min_by_key(|&row| load[row])
}

/// Add disjoint device and host matches with weighted host credit.
fn effective_overlap(cache: WorkerCacheInput<'_>, host_cache_weight: f64) -> f64 {
    cache.device_overlap_blocks() + host_cache_weight * cache.host_overlap_blocks()
}

/// Apply the load gates, then weighted cache affinity, with least load as the fallback.
///
/// Cache and load rows must describe the same candidates in the same order. Empty or
/// mismatched inputs return `None`; a zero-block request falls back to least load.
fn select_row(
    parameters: &PolicyParameters,
    cache: WorkerCacheInputs<'_>,
    load: &[RowLoad],
    request_blocks: u64,
) -> Option<usize> {
    if cache.is_empty() || cache.len() != load.len() {
        return None;
    }

    let min_load = load.iter().map(|row| row.active_requests).min()?;
    let max_load = load.iter().map(|row| row.active_requests).max()?;
    if max_load.saturating_sub(min_load) > parameters.balance_abs_threshold as u64
        && (max_load as f64) > parameters.balance_rel_threshold * (min_load as f64)
    {
        return (0..load.len()).min_by_key(|&row| load[row].active_requests);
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
}

impl WorkerPicker for TwoTierCostFnPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        // Only `LOAD` rows carry booked prefill tokens, but the host also projects their decode
        // cost from every rank's overlap with active prompts, which this policy never reads.
        match self.parameters.load {
            Load::ActiveRequests => WorkerInputs::CACHE | WorkerInputs::ACTIVE_REQUESTS,
            Load::PrefillTokens => WorkerInputs::CACHE | WorkerInputs::LOAD,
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
        ROW_LOADS.with_borrow_mut(|loads| {
            loads.clear();
            match self.parameters.load {
                Load::ActiveRequests => {
                    for row in 0..input.len() {
                        let active_requests = input.active_requests(row).ok_or_else(|| {
                            WorkerSelectionPolicyError::failed("active request counts unavailable")
                        })?;
                        loads.push(RowLoad {
                            prefill_batches: 0,
                            active_requests,
                        });
                    }
                }
                Load::PrefillTokens => {
                    let load = input.load().ok_or_else(|| {
                        WorkerSelectionPolicyError::failed("load input unavailable")
                    })?;
                    // A prompt whose prefill runs elsewhere adds no prefill tokens.
                    let isl_tokens = if request.tracks_prefill_tokens() {
                        request.info().isl_tokens()
                    } else {
                        0
                    };
                    for (row, (load, cache)) in load.iter().zip(cache.iter()).enumerate() {
                        let info = input.info(row).ok_or_else(|| {
                            WorkerSelectionPolicyError::failed("worker info unavailable")
                        })?;
                        let (_, cached_tokens) = cache.accounting_cache_estimate();
                        let tokens =
                            load.active_prefill_tokens() + isl_tokens.saturating_sub(cached_tokens);
                        loads.push(RowLoad {
                            prefill_batches: tokens as u64 / info.capacity().prefill_budget(),
                            active_requests: load.active_requests() as u64,
                        });
                    }
                }
            }
            select_row(&self.parameters, cache, loads, request.request_blocks())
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
    use dynamo_worker_selection::host::SelectionConfigHostExt;

    use super::*;

    const BLOCK_SIZE: u32 = 16;
    /// Ten blocks, so five overlapping blocks sit exactly on the 0.5 threshold.
    const TEN_BLOCKS: usize = 160;
    const A: u64 = 29;
    const B: u64 = 41;
    const C: u64 = 53;
    /// Prefill budget of every worker in the `select_booked` fixtures.
    const BATCH: u64 = 8192;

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
        let workers = workers.map(|(id, device_blocks, host_blocks, active_requests)| {
            let worker = CaseWorker::new()
                .device_overlap_blocks(device_blocks)
                .host_overlap_blocks(host_blocks)
                .active_requests(active_requests);
            (id, worker)
        });
        select_workers(parameters, workers, config)
    }

    /// Select with `(worker_id, device_blocks, active_requests, active_prefill_tokens)` fixtures.
    fn select_booked<const N: usize>(
        parameters: Parameters,
        workers: [(u64, usize, usize, usize); N],
    ) -> WorkerWithDpRank {
        let workers = workers.map(|(id, device_blocks, active_requests, prefill_tokens)| {
            let worker = CaseWorker::new()
                .device_overlap_blocks(device_blocks)
                .active_requests(active_requests)
                .active_prefill_tokens(prefill_tokens)
                .max_num_batched_tokens(BATCH);
            (id, worker)
        });
        select_workers(parameters, workers, SelectionConfig::default())
    }

    fn select_workers<const N: usize>(
        parameters: Parameters,
        workers: [(u64, CaseWorker); N],
        config: SelectionConfig,
    ) -> WorkerWithDpRank {
        select_case(
            SelectionCase::new(TEN_BLOCKS, BLOCK_SIZE),
            parameters,
            workers,
            config,
        )
    }

    fn select_case<const N: usize>(
        mut case: SelectionCase,
        parameters: Parameters,
        workers: [(u64, CaseWorker); N],
        config: SelectionConfig,
    ) -> WorkerWithDpRank {
        for (id, worker) in workers {
            case.set_worker(id, worker.total_kv_blocks(1024));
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

    fn by_prefill() -> Parameters {
        Parameters {
            load: Load::PrefillTokens,
            ..Parameters::default()
        }
    }

    #[test]
    fn load_parses_and_selects_its_inputs() {
        let mut registry = RouterPluginRegistry::default();
        register(&mut registry).unwrap();
        let inputs = |parameters| {
            registered_policy(&registry, POLICY_TYPE, parameters, WorkerType::Aggregated)
                .map(|policy| policy.required_worker_inputs())
                .ok()
        };
        let by_requests = WorkerInputs::CACHE | WorkerInputs::ACTIVE_REQUESTS;
        let by_prefill = WorkerInputs::CACHE | WorkerInputs::LOAD;

        assert_eq!(inputs(""), Some(by_requests));
        assert_eq!(inputs("load: active_requests"), Some(by_requests));
        assert_eq!(inputs("load: prefill_tokens"), Some(by_prefill));
        assert_eq!(inputs("load: queued_tokens"), None);
    }

    #[test]
    fn prefill_tokens_ignores_bookings_under_one_batch() {
        // B and C have a few thousand tokens booked, under one batch, so the cold prompt goes to
        // the fewest requests rather than to A's empty prefill queue.
        let workers = [(A, 0, 70, 0), (B, 0, 60, 3000), (C, 0, 62, 3000)];
        assert_eq!(select_booked(by_prefill(), workers), worker(B));
    }

    #[test]
    fn prefill_tokens_moves_a_prompt_off_a_worker_a_batch_behind() {
        // A's 8,032 booked plus the 160-token prompt fill a batch, so B wins despite more
        // requests; one token less and A's fewer requests decide.
        assert_eq!(
            select_booked(by_prefill(), [(A, 0, 1, 8032), (B, 0, 3, 0)]),
            worker(B)
        );
        assert_eq!(
            select_booked(by_prefill(), [(A, 0, 1, 8031), (B, 0, 3, 0)]),
            worker(A)
        );
    }

    #[test]
    fn prefill_tokens_ignores_an_untracked_prompt() {
        // The mirror of the case above: a prompt whose prefill runs elsewhere adds no tokens, so
        // A's 8,032 booked stay under a batch and its fewer requests win.
        let booked = |active_requests, prefill_tokens| {
            CaseWorker::new()
                .active_requests(active_requests)
                .active_prefill_tokens(prefill_tokens)
                .max_num_batched_tokens(BATCH)
        };
        let case = SelectionCase::new(TEN_BLOCKS, BLOCK_SIZE).track_prefill_tokens(false);
        let workers = [(A, booked(1, 8032)), (B, booked(3, 0))];
        assert_eq!(
            select_case(case, by_prefill(), workers, SelectionConfig::default()),
            worker(A)
        );
    }

    #[test]
    fn prefill_tokens_counts_only_the_uncached_prompt() {
        // Four of ten blocks is below the cache threshold, so step 3 decides: A's 8,050 booked
        // plus 160 uncached tokens fill a batch, B's 8,050 plus 96 do not.
        let workers = [(A, 0, 1, 8050), (B, 4, 2, 8050)];
        assert_eq!(select_booked(by_prefill(), workers), worker(B));
    }

    #[test]
    fn prefill_tokens_breaks_cache_tier_ties() {
        // B and C share the maximum overlap and C is a batch less booked; A holds no overlap, so
        // the cache tier passes over it.
        let workers = [(A, 0, 0, 0), (B, 6, 4, 9000), (C, 6, 5, 100)];
        assert_eq!(select_booked(Parameters::default(), workers), worker(B));
        assert_eq!(select_booked(by_prefill(), workers), worker(C));
    }

    #[test]
    fn load_tier_gates_and_picks_on_active_requests() {
        for parameters in [Parameters::default(), by_prefill()] {
            // A request spread of 10 keeps the load tier shut however far apart booked prefill
            // is, so B's full overlap decides.
            let workers = [(A, 0, 0, 0), (B, 10, 10, 50_000)];
            assert_eq!(select_booked(parameters, workers), worker(B));
            // A spread of 40 opens it, and it picks the fewest requests over A's full overlap and
            // B's six batches of booked prefill.
            let workers = [(A, 10, 40, 0), (B, 0, 0, 50_000)];
            assert_eq!(select_booked(parameters, workers), worker(B));
        }
    }

    #[test]
    fn prefill_tokens_takes_a_zero_budget_as_unreported() {
        // A reports a budget of 0 and gets the default, so its 9,000 booked tokens stay under one
        // batch and its fewer requests win over B's empty queue.
        let a = CaseWorker::new()
            .active_requests(1)
            .active_prefill_tokens(9000)
            .max_num_batched_tokens(0);
        let b = CaseWorker::new()
            .active_requests(3)
            .max_num_batched_tokens(BATCH);
        let workers = [(A, a), (B, b)];
        assert_eq!(
            select_workers(by_prefill(), workers, SelectionConfig::default()),
            worker(A)
        );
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
