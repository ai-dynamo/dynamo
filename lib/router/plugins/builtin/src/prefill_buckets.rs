// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::sync::Arc;

use dynamo_kv_router::plugins::experimental::prefill_ranks::{PrefillRank, prefill_ranks};
use dynamo_kv_router::plugins::worker_selection::*;
use serde::Deserialize;

const POLICY_TYPE: &str = "prefill-buckets";
const GROUP_TAINT: &str = "prefill-group=";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    default: DefaultGroup,
    buckets: Vec<Bucket>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DefaultGroup {
    group: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bucket {
    name: String,
    group: String,
    #[serde(rename = "match")]
    criteria: Criteria,
    #[serde(default)]
    borrow_by_default: BorrowByDefault,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct BorrowByDefault {
    #[serde(default)]
    enabled: bool,
    default_busy_threshold: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Criteria {
    min_input_tokens: Option<usize>,
    cache_hit_ratio_below: Option<f64>,
}

impl Parameters {
    fn validate(&self) -> Result<(), WorkerSelectionPolicyProviderError> {
        let invalid = WorkerSelectionPolicyProviderError::new;
        let valid_name = |name: &str| !name.is_empty() && name.trim() == name;
        if !valid_name(&self.default.group) {
            return Err(invalid("default.group must be a nonempty group name"));
        }
        let mut names = HashSet::new();
        for bucket in &self.buckets {
            if !valid_name(&bucket.name)
                || bucket.name == "default"
                || !names.insert(bucket.name.as_str())
            {
                return Err(invalid(
                    "bucket names must be unique, nonempty and distinct from default",
                ));
            }
            if !valid_name(&bucket.group) || bucket.group == self.default.group {
                return Err(invalid(
                    "bucket groups must be nonempty and distinct from the default group",
                ));
            }
            let criteria = &bucket.criteria;
            if criteria.min_input_tokens.is_none() && criteria.cache_hit_ratio_below.is_none() {
                return Err(invalid("a bucket must have at least one match condition"));
            }
            if criteria
                .cache_hit_ratio_below
                .is_some_and(|ratio| !(0.0..=1.0).contains(&ratio))
            {
                return Err(invalid("cache_hit_ratio_below must be in [0, 1]"));
            }
            let borrow = &bucket.borrow_by_default;
            if borrow.enabled && borrow.default_busy_threshold.is_none() {
                return Err(WorkerSelectionPolicyProviderError::new(format!(
                    "bucket '{}': borrow_by_default.default_busy_threshold is required when borrowing is enabled",
                    bucket.name
                )));
            }
            if borrow
                .default_busy_threshold
                .is_some_and(|threshold| !threshold.is_finite() || threshold < 0.0)
            {
                return Err(WorkerSelectionPolicyProviderError::new(format!(
                    "bucket '{}': borrow_by_default.default_busy_threshold must be finite and nonnegative",
                    bucket.name
                )));
            }
        }
        Ok(())
    }

    fn home_group(&self, prompt_tokens: usize, cache_hit_ratio: Option<f64>) -> &str {
        self.buckets
            .iter()
            .find(|bucket| {
                bucket
                    .criteria
                    .min_input_tokens
                    .is_none_or(|limit| prompt_tokens >= limit)
                    && bucket
                        .criteria
                        .cache_hit_ratio_below
                        .is_none_or(|limit| cache_hit_ratio.is_some_and(|ratio| ratio < limit))
            })
            .map_or(&self.default.group, |bucket| &bucket.group)
    }
}

fn worker_group<'a>(rank: &'a PrefillRank<'_>) -> Option<&'a str> {
    let mut groups = rank
        .taints()
        .iter()
        .filter_map(|taint| taint.strip_prefix(GROUP_TAINT));
    let group = groups.next()?;
    (!group.is_empty() && groups.next().is_none()).then_some(group)
}

fn busy(rank: &PrefillRank<'_>) -> Option<f64> {
    let budget = rank.token_budget().filter(|&budget| budget != 0)?;
    Some(rank.active_prefill_tokens()? as f64 / budget as f64)
}

fn fits_borrowed_prefill(rank: &PrefillRank<'_>, prompt_tokens: usize) -> bool {
    let Some((active, budget)) = rank.active_prefill_tokens().zip(rank.token_budget()) else {
        return false;
    };
    let uncached = prompt_tokens.saturating_sub(rank.gpu_cached_tokens());
    budget != 0 && active.saturating_add(uncached) as u64 <= budget
}

struct PrefillBucketPicker(Arc<Parameters>);

impl WorkerPicker for PrefillBucketPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::CACHE | WorkerInputs::LOAD | WorkerInputs::PREFILL_RANKS
    }

    fn pick(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        if request.info().pinned_worker().is_some() {
            // RoutingEligibility validated the exact rank and supplied only its row.
            return Ok(0);
        }
        let ranks = prefill_ranks(input)
            .ok_or_else(|| WorkerSelectionPolicyError::failed("Prefill rank inputs unavailable"))?;
        let parameters = &self.0;
        let prompt_tokens = request.info().isl_tokens();
        let mut regular_ranks = ranks
            .values()
            .filter(|rank| worker_group(rank) == Some(parameters.default.group.as_str()));
        let best_gpu_hit = regular_ranks
            .clone()
            .map(PrefillRank::gpu_cached_tokens)
            .max();
        let cache_hit_ratio = best_gpu_hit
            .map(|tokens| tokens.min(prompt_tokens) as f64 / prompt_tokens.max(1) as f64);
        let home = parameters.home_group(prompt_tokens, cache_hit_ratio);

        // A bucket can lend only when all compatible default ranks exceed its threshold.
        let least_default_busy = if request.tracks_prefill_tokens()
            && home == parameters.default.group
            && best_gpu_hit.is_some()
        {
            regular_ranks.try_fold(f64::INFINITY, |least, rank| {
                busy(rank).map(|busy| least.min(busy))
            })
        } else {
            None
        };
        let mut best = None::<(usize, f64)>;
        let mut borrowed = None::<(usize, f64)>;
        for (row, candidate) in input.candidates().iter().enumerate() {
            let Some(rank) = ranks.get(&candidate.worker()) else {
                continue;
            };
            let Some(group) = worker_group(rank) else {
                continue;
            };
            let slot = if group == home {
                &mut best
            } else if least_default_busy.is_some_and(|busy| {
                parameters.buckets.iter().any(|bucket| {
                    bucket.group == group
                        && bucket.borrow_by_default.enabled
                        && bucket
                            .borrow_by_default
                            .default_busy_threshold
                            .is_some_and(|threshold| busy > threshold)
                })
            }) && fits_borrowed_prefill(rank, prompt_tokens)
            {
                &mut borrowed
            } else {
                continue;
            };
            if slot.is_none_or(|(_, cost)| candidate.cost() < cost) {
                *slot = Some((row, candidate.cost()));
            }
        }
        borrowed
            .or(best)
            .map(|(row, _)| row)
            .ok_or(WorkerSelectionPolicyError::NoCapacity)
    }
}

fn provider(
    parameters: &WorkerSelectionPolicyParameters,
) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyProviderError> {
    let parameters: Parameters = parameters.deserialize()?;
    parameters.validate()?;
    let parameters = Arc::new(parameters);
    Ok(Arc::new(move |context| {
        if context.worker_type() == WorkerType::Prefill {
            super::default::with_picker(
                context.selection_config(),
                context.worker_type(),
                Box::new(PrefillBucketPicker(Arc::clone(&parameters))),
            )
        } else {
            super::default_factory()(context)
        }
    }))
}

pub(super) fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), RouterPluginRegistryError> {
    registry.register_worker_selection(POLICY_TYPE, Arc::new(provider))?;
    Ok(())
}
