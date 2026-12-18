// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;

use super::check_candidate_policy;
use dynamo_admission::host::QueueRejection;
use dynamo_kv_hashing::multimodal::BlockExtraInfo;
use dynamo_kv_hints::KvHint;
use dynamo_kv_indexer::host::RoutingDecisionHashes;
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use dynamo_runtime::{dynamo_nvtx_keyed_range, nvtx, pipeline::Error};
use dynamo_scheduler::host::{
    AdvisoryWorkerLoad, RequestLifecycle, RouterConfigOverride, RoutingConstraints,
    RoutingEligibility,
};
use dynamo_session_affinity::host::WorkerAffinityTarget;

use crate::{
    AdmittedBooking, FindBestMatchAdmission, FindBestMatchOutcome, routing_host::RoutingHost,
    session_affinity::AffinityTarget,
};
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
use dynamo_frontend_protocols::{
    TokenIdType, request_state::tracker::RequestPhase, worker::preprocessor::RoutingHints,
};

#[cfg(test)]
use dynamo_lora::LoraFilter;
#[cfg(test)]
use dynamo_lora::runtime::constrain_runtime_lora_workers;

pub(super) struct WorkerSelection {
    pub(super) worker: WorkerWithDpRank,
    /// The booking's handle until the request's cleanup takes it over.
    pub(super) booking: Option<AdmittedBooking>,
    #[cfg(feature = "redis-admission")]
    pub(super) redis: Option<dynamo_scheduler::host::RedisLease>,
    pub(super) overlap_amount: u32,
    pub(super) effective_overlap_blocks: f64,
    pub(super) cached_tokens: usize,
    pub(super) selected_raw_cached_tokens: Option<usize>,
    /// Greatest raw router-visible overlap among eligible workers, in tokens.
    pub(super) max_raw_cached_tokens: Option<usize>,
    pub(super) potential_decode_blocks: u64,
    pub(super) selected_worker_load: Option<AdvisoryWorkerLoad>,
    pub(super) routing_hashes: Option<RoutingDecisionHashes>,
    pub(super) kv_hint: Option<KvHint>,
    pub(super) request_lifecycle: Option<Box<RequestLifecycle>>,
    /// Set by the request classifier; replaces the request's `priority` on dispatch.
    pub(super) backend_priority: Option<i32>,
    /// Policy class resolved by the request classifier, when overridden.
    pub(super) policy_class: Option<String>,
}

// Transient return value; `Routed` is moved into `WorkerSelection` right away.
#[allow(clippy::large_enum_variant)]
pub(super) enum SelectionOutcome {
    Routed(WorkerSelection),
    QueueRejected(QueueRejection),
}

impl SelectionOutcome {
    pub(super) fn into_result(self) -> Result<WorkerSelection, Error> {
        match self {
            Self::Routed(selection) => Ok(selection),
            Self::QueueRejected(rejection) => Err(rejection.into()),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct RoutingRequestParts<'a> {
    pub(super) token_ids: &'a [TokenIdType],
    pub(super) block_mm_infos: Option<&'a [Option<BlockExtraInfo>]>,
}

impl<'a> RoutingRequestParts<'a> {
    pub(super) fn new(request: &'a PreprocessedRequest) -> Self {
        let (token_ids, block_mm_infos) = request.block_mm_routing_info();
        Self {
            token_ids,
            block_mm_infos,
        }
    }
}

pub(super) struct SelectionOptions {
    pub(super) pinned_target: Option<AffinityTarget>,
    pub(super) affinity_target: Option<AffinityTarget>,
    pub(super) planned_worker: Option<WorkerWithDpRank>,
    pub(super) policy_class: Option<String>,
    pub(super) session_context: Option<dynamo_router_protocol::session::SessionContext>,
    pub(super) admission: FindBestMatchAdmission,
}

struct BestMatchArgs<'a> {
    lora_policy: dynamo_lora::policy::RequestPolicy,
    context_id: &'a str,
    routing_parts: RoutingRequestParts<'a>,
    router_config_override: Option<&'a RouterConfigOverride>,
    update_states: bool,
    return_routing_hashes: bool,
    lora_name: Option<String>,
    cache_namespace: Option<String>,
    priority_jump: f64,
    strict_priority: u32,
    policy_class: Option<String>,
    session_context: Option<dynamo_router_protocol::session::SessionContext>,
    expected_output_tokens: Option<u32>,
    needs_uncached_prefill: bool,
    affinity_target: Option<WorkerAffinityTarget>,
    pinned_worker: Option<WorkerWithDpRank>,
    allowed_worker_ids: Option<HashSet<WorkerId>>,
    routing_constraints: RoutingConstraints,
    admission: FindBestMatchAdmission,
}

impl RoutingHost {
    pub(super) fn check_current_kv_candidate(
        &self,
        request: &PreprocessedRequest,
        worker: u64,
    ) -> Result<(), Error> {
        if !crate::lora_routing::requires_policy(request) {
            return Ok(());
        }
        let policy = self
            .kv_router()
            .admission_policy
            .as_ref()
            .ok_or_else(dynamo_lora::policy::RequestPolicy::capability_error)?;
        let routing = request
            .routing
            .as_ref()
            .ok_or_else(dynamo_lora::policy::RequestPolicy::capability_error)?;
        let live = self.inner.client.instance_ids_avail().into_iter().collect();
        let workers = self.kv_router().workers_with_configs.borrow();
        let default_constraints = RoutingConstraints::default();
        policy.check_current(
            request,
            worker,
            &workers,
            &live,
            routing.allowed_worker_ids.clone(),
            routing
                .routing_constraints
                .as_ref()
                .unwrap_or(&default_constraints),
        )?;
        Ok(())
    }

    #[cfg(feature = "redis-admission")]
    async fn redis_match(
        &self,
        args: BestMatchArgs<'_>,
        redis: &dynamo_scheduler::host::RedisAdmission,
    ) -> Result<SelectionOutcome, Error> {
        use dynamo_scheduler::host::PromptView;
        let router = self.kv_router();
        let partition = &router.selection;
        let eligible = || {
            let mut candidates = Vec::new();
            let available: HashSet<_> =
                self.inner.client.instance_ids_avail().into_iter().collect();
            let configs = router.workers_with_configs.borrow();
            RoutingEligibility::new(
                args.allowed_worker_ids.as_ref(),
                None,
                args.pinned_worker,
                &args.routing_constraints,
            )
            .for_each_eligible_worker_rank(&configs, |rank, _| {
                if available.contains(&rank.worker_id) {
                    candidates.push(rank);
                }
            });
            candidates
        };
        let candidates = eligible();
        anyhow::ensure!(
            !candidates.is_empty(),
            "no workers eligible for Redis booking"
        );
        let prompt = PromptView {
            token_ids: Some(args.routing_parts.token_ids),
            mm_routing_info: None,
            block_mm_infos: args.routing_parts.block_mm_infos,
            block_hashes: None,
            sequence_hashes: None,
            isl_tokens: None,
            lora_name: args.lora_name.as_deref(),
            cache_namespace: args.cache_namespace.as_deref(),
            lookahead_tokens: Some(router.lookahead_tokens()),
        };
        let (lease, overlap) = partition
            .core()
            .select_redis(
                partition.partition_key(),
                redis,
                args.context_id,
                args.strict_priority,
                prompt,
                candidates,
            )
            .await?;
        let worker = lease.worker;
        anyhow::ensure!(
            eligible().contains(&worker),
            "worker left while waiting for Redis admission"
        );
        let blocks = overlap
            .effective_overlap_blocks
            .get(&worker)
            .copied()
            .unwrap_or_default();
        let cached = overlap
            .effective_cached_tokens
            .get(&worker)
            .copied()
            .unwrap_or_default();
        Ok(SelectionOutcome::Routed(WorkerSelection {
            worker,
            booking: None,
            redis: Some(lease),
            overlap_amount: blocks.round() as u32,
            effective_overlap_blocks: blocks,
            cached_tokens: cached,
            selected_raw_cached_tokens: Some(cached),
            max_raw_cached_tokens: overlap.effective_cached_tokens.values().copied().max(),
            potential_decode_blocks: 0,
            selected_worker_load: None,
            routing_hashes: None,
            kv_hint: None,
            request_lifecycle: None,
            backend_priority: None,
            policy_class: args.policy_class,
        }))
    }

    async fn select_best_match(&self, args: BestMatchArgs<'_>) -> Result<SelectionOutcome, Error> {
        #[cfg(feature = "redis-admission")]
        if args.update_states
            && matches!(args.admission, FindBestMatchAdmission::WithAdmission)
            && let Some(redis) = self.kv_router().selection.redis.as_ref()
        {
            return Box::pin(self.redis_match(args, redis)).await;
        }
        let admitted = self
            .kv_router()
            .find_best_match_details_with_policy_class_inner(
                Some(args.context_id),
                args.routing_parts.token_ids,
                args.routing_parts.block_mm_infos,
                args.router_config_override,
                args.update_states,
                args.return_routing_hashes,
                args.lora_name,
                args.cache_namespace,
                args.priority_jump,
                args.strict_priority,
                args.policy_class,
                args.session_context,
                args.expected_output_tokens,
                args.affinity_target,
                args.pinned_worker,
                args.allowed_worker_ids,
                args.routing_constraints,
                args.admission,
                Some(args.lora_policy),
                args.needs_uncached_prefill,
            )
            .await?;
        match admitted.outcome {
            FindBestMatchOutcome::Routed {
                worker,
                overlap_blocks,
                effective_overlap_blocks,
                cached_tokens,
                selected_raw_cached_tokens,
                max_raw_cached_tokens,
                potential_decode_blocks,
                routing_hashes,
                kv_hint,
            } => Ok(SelectionOutcome::Routed(WorkerSelection {
                worker,
                booking: admitted.booking,
                #[cfg(feature = "redis-admission")]
                redis: None,
                overlap_amount: overlap_blocks,
                effective_overlap_blocks,
                cached_tokens,
                selected_raw_cached_tokens,
                max_raw_cached_tokens,
                potential_decode_blocks,
                selected_worker_load: admitted.advisory_load,
                routing_hashes,
                kv_hint,
                request_lifecycle: None,
                backend_priority: admitted.backend_priority,
                policy_class: admitted.policy_class,
            })),
            FindBestMatchOutcome::QueueRejected { rejection } => {
                Ok(SelectionOutcome::QueueRejected(rejection))
            }
        }
    }

    /// Select a worker using either a phase-specific pin or KV overlap.
    pub(super) async fn select_worker_outcome(
        &self,
        context_id: &str,
        request: &PreprocessedRequest,
        routing_parts: RoutingRequestParts<'_>,
        phase: RequestPhase,
        is_query_only: bool,
        options: SelectionOptions,
    ) -> Result<SelectionOutcome, Error> {
        let nvtx_key = nvtx::request_key(context_id);
        let _nvtx_select = dynamo_nvtx_keyed_range!("route.select_worker", nvtx_key);
        let routing = request.routing.as_ref();
        let explicit_pin = pinned_worker_hint(phase, routing);
        let lora_name = routing.and_then(|routing| routing.lora_name.clone());
        let cache_namespace = routing.and_then(|routing| routing.cache_namespace.clone());
        let priority_jump = routing
            .and_then(|routing| routing.priority_jump)
            .unwrap_or(0.0);
        let strict_priority = routing
            .and_then(|routing| routing.strict_priority)
            .unwrap_or(0);
        let expected_output_tokens = routing.and_then(|routing| routing.expected_output_tokens);
        let needs_uncached_prefill =
            phase == RequestPhase::Aggregated && request.output_options.prompt_logprobs.is_some();
        let routing_constraints = routing
            .and_then(|routing| routing.routing_constraints.clone())
            .unwrap_or_default();
        let mut allowed_worker_ids = routing.and_then(|routing| routing.allowed_worker_ids.clone());
        check_candidate_policy(request, self.kv_router().admission_policy.is_some())?;
        if crate::lora_routing::requires_policy(request)
            && let Some(policy) = self.kv_router().admission_policy.as_ref()
        {
            let workers = self.kv_router().workers_with_configs.borrow();
            let live = self.inner.client.instance_ids_avail().into_iter().collect();
            let pins = explicit_pin
                .map(|(worker, _)| worker)
                .into_iter()
                .chain(options.pinned_target.map(|target| target.worker_id))
                .collect::<Vec<_>>();
            allowed_worker_ids = policy.restrict(
                request,
                &workers,
                &live,
                allowed_worker_ids,
                &routing_constraints,
                &pins,
            )?;
        }
        let migration_excluded_worker_ids = request
            .migration_state
            .as_ref()
            .map(|state| state.excluded_worker_ids())
            .unwrap_or_default();
        if explicit_pin.is_none() && !migration_excluded_worker_ids.is_empty() {
            let workers = self.kv_router().workers_with_configs.borrow();
            let eligible =
                allowed_worker_ids.get_or_insert_with(|| workers.keys().copied().collect());
            eligible.retain(|worker_id| {
                workers.get(worker_id).is_some_and(|config| {
                    routing_constraints.is_compatible_with_worker_taints(&config.taints)
                }) && !migration_excluded_worker_ids.contains(worker_id)
            });
            if eligible.is_empty()
                && let Some(error) = request
                    .migration_state
                    .as_ref()
                    .and_then(|state| state.exhausted_error())
            {
                return Err(anyhow::anyhow!(error));
            }
        }
        let return_routing_hashes =
            !is_query_only && self.kv_router().indexer().records_routing_decisions();
        let SelectionOptions {
            pinned_target,
            affinity_target,
            planned_worker,
            policy_class,
            session_context,
            admission,
        } = options;
        let worker_only_affinity = pinned_target.filter(|target| target.dp_rank.is_none());
        if let Some(target) = worker_only_affinity {
            match &mut allowed_worker_ids {
                Some(allowed_workers) => {
                    allowed_workers.retain(|worker_id| *worker_id == target.worker_id);
                }
                None => {
                    allowed_worker_ids = Some(HashSet::from([target.worker_id]));
                }
            }
        }
        let explicit_pin = match (explicit_pin, worker_only_affinity) {
            (Some((worker_id, None)), Some(affinity_target))
                if worker_id == affinity_target.worker_id =>
            {
                // A worker-only session binding allows the KV scheduler to select this
                // request's rank, so do not turn a matching worker-only request hint into an
                // exact-rank pin.
                None
            }
            (explicit_pin, _) => explicit_pin,
        };
        let affinity_pin = pinned_target.and_then(|target| {
            target
                .dp_rank
                .map(|dp_rank| (target.worker_id, Some(dp_rank)))
        });
        // A pin from the session binding alone is an affinity decision: forward it as the
        // affinity target so the scheduler logs and measures it as one.
        let pin_is_affinity_only = explicit_pin.is_none() && affinity_pin.is_some();
        let requested_pin = merge_affinity_pin(explicit_pin, affinity_pin);
        let pinned_worker = match planned_worker {
            Some(planned_worker) => {
                if let Some((worker_id, dp_rank)) = requested_pin
                    && (worker_id != planned_worker.worker_id
                        || dp_rank.is_some_and(|dp_rank| dp_rank != planned_worker.dp_rank))
                {
                    return Err(anyhow::anyhow!(
                        "Previewed worker {} dp_rank {} conflicts with requested worker {} dp_rank {:?}",
                        planned_worker.worker_id,
                        planned_worker.dp_rank,
                        worker_id,
                        dp_rank,
                    ));
                }
                Some(planned_worker)
            }
            None => match requested_pin {
                Some((worker_id, requested_dp_rank)) => Some(resolve_pinned_worker_rank(
                    worker_id,
                    requested_dp_rank,
                    self.kv_router().unique_dp_rank_for_worker(worker_id),
                )?),
                None => None,
            },
        };
        let Some(pinned_worker) = pinned_worker else {
            let _nvtx_kv = dynamo_nvtx_keyed_range!("route.kv_match", nvtx_key);
            let selection = self
                .select_best_match(BestMatchArgs {
                    lora_policy: crate::lora_routing::request_policy(request),
                    context_id,
                    routing_parts,
                    router_config_override: request.router_config_override.as_ref(),
                    update_states: !is_query_only,
                    return_routing_hashes,
                    lora_name,
                    cache_namespace,
                    priority_jump,
                    strict_priority,
                    policy_class,
                    session_context,
                    expected_output_tokens,
                    needs_uncached_prefill,
                    affinity_target: affinity_target
                        .map(|target| WorkerAffinityTarget::new(target.worker_id, target.dp_rank)),
                    pinned_worker: None,
                    allowed_worker_ids,
                    routing_constraints: routing_constraints.clone(),
                    admission,
                })
                .await?;

            if !is_query_only && let SelectionOutcome::Routed(selection) = &selection {
                let total_blocks = routing_parts
                    .token_ids
                    .len()
                    .div_ceil(self.kv_router().block_size() as usize);
                // tests/utils/router_logs.py parses the structured fields on this event.
                tracing::debug!(
                    request_id = %context_id,
                    worker_id = selection.worker.worker_id,
                    dp_rank = selection.worker.dp_rank,
                    overlap_blocks = selection.overlap_amount,
                    total_blocks,
                    "[ROUTING] Best: worker_{} dp_rank={} with {}/{} blocks overlap",
                    selection.worker.worker_id,
                    selection.worker.dp_rank,
                    selection.overlap_amount,
                    total_blocks,
                );
            }

            return Ok(selection);
        };
        {
            let configs = self.kv_router().workers_with_configs.borrow();
            let eligibility = RoutingEligibility::new(
                allowed_worker_ids.as_ref(),
                None,
                Some(pinned_worker),
                &routing_constraints,
            );
            if let Err(error) = eligibility.validate_worker_rank(&configs, pinned_worker) {
                return Err(anyhow::anyhow!(
                    "Pinned worker {} dp_rank {} is not eligible: {error}",
                    pinned_worker.worker_id,
                    pinned_worker.dp_rank
                ));
            }
        }

        tracing::debug!(
            worker_id = pinned_worker.worker_id,
            dp_rank = pinned_worker.dp_rank,
            ?phase,
            "Routing to specified worker"
        );

        self.select_best_match(BestMatchArgs {
            lora_policy: crate::lora_routing::request_policy(request),
            context_id,
            routing_parts,
            router_config_override: request.router_config_override.as_ref(),
            update_states: !is_query_only,
            return_routing_hashes,
            lora_name,
            cache_namespace,
            priority_jump,
            strict_priority,
            policy_class,
            session_context,
            expected_output_tokens,
            needs_uncached_prefill,
            affinity_target: pin_is_affinity_only.then(|| pinned_worker.into()),
            pinned_worker: Some(pinned_worker),
            allowed_worker_ids,
            routing_constraints,
            admission,
        })
        .await
    }
}

#[cfg(test)]
fn pin_runtime_lora_workers(
    filter: &LoraFilter,
    lora_name: &str,
    eligible: &HashSet<u64>,
    requested_workers: impl IntoIterator<Item = u64>,
) -> Result<HashSet<u64>, Error> {
    Ok(dynamo_lora::policy::RequestPolicy::pin_workers(
        filter,
        lora_name,
        eligible,
        requested_workers,
    )?)
}

fn merge_affinity_pin(
    explicit: Option<(u64, Option<u32>)>,
    affinity: Option<(u64, Option<u32>)>,
) -> Option<(u64, Option<u32>)> {
    match (explicit, affinity) {
        (Some((worker_id, None)), Some((affinity_worker_id, affinity_rank)))
            if worker_id == affinity_worker_id =>
        {
            Some((worker_id, affinity_rank))
        }
        (Some(explicit), _) => Some(explicit),
        (None, affinity) => affinity,
    }
}

fn resolve_pinned_worker_rank(
    worker_id: WorkerId,
    requested_dp_rank: Option<u32>,
    unique_dp_rank: Option<u32>,
) -> Result<WorkerWithDpRank, Error> {
    let Some(dp_rank) = requested_dp_rank.or(unique_dp_rank) else {
        return Err(anyhow::anyhow!(
            "Pinned worker {worker_id} requires an explicit dp_rank because it has multiple or unknown DP ranks"
        ));
    };

    Ok(WorkerWithDpRank::new(worker_id, dp_rank))
}

fn pinned_worker_hint(
    phase: RequestPhase,
    routing: Option<&RoutingHints>,
) -> Option<(u64, Option<u32>)> {
    let routing = routing?;
    match phase {
        RequestPhase::Prefill => {
            let worker_id = routing.prefill_worker_id.or(routing.backend_instance_id)?;
            let dp_rank = routing.prefill_dp_rank.or(routing.dp_rank);
            Some((worker_id, dp_rank))
        }
        RequestPhase::Decode => {
            let worker_id = routing.decode_worker_id.or(routing.backend_instance_id)?;
            Some((worker_id, routing.dp_rank))
        }
        RequestPhase::Aggregated => {
            let worker_id = routing.decode_worker_id.or(routing.backend_instance_id)?;
            Some((worker_id, routing.dp_rank))
        }
    }
}

#[cfg(test)]
mod tests {
    use dynamo_lora::runtime::{
        RUNTIME_LORA_PROTOCOL_VERSION, RUNTIME_LORA_SCHEMES_RUNTIME_KEY,
        RUNTIME_LORA_SUPPORT_RUNTIME_KEY, RUNTIME_LORA_VERSIONS_RUNTIME_KEY,
    };
    use dynamo_runtime::error::{DynamoError, ErrorType};
    use std::collections::{HashMap, HashSet};

    use dynamo_router_protocol::worker::WorkerWithDpRank;
    use dynamo_scheduler::host::{RoutingConstraints, RoutingEligibility, WorkerEligibilityError};

    use super::*;
    use dynamo_frontend_protocols::{
        request_state::tracker::RequestPhase, worker::preprocessor::RoutingHints,
    };
    use dynamo_lora::{
        filter::LoraFilter, routing::table::LoraRoutingTable, state_tracker::LoraStateTracker,
    };
    use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;

    fn runtime_config(capability: &str, scheme: &str) -> ModelRuntimeConfig {
        let mut config = ModelRuntimeConfig::default();
        config.taints.insert(capability.to_string());
        config
            .set_engine_specific(RUNTIME_LORA_SUPPORT_RUNTIME_KEY, true)
            .unwrap();
        config
            .set_engine_specific(
                RUNTIME_LORA_VERSIONS_RUNTIME_KEY,
                vec![RUNTIME_LORA_PROTOCOL_VERSION],
            )
            .unwrap();
        config
            .set_engine_specific(RUNTIME_LORA_SCHEMES_RUNTIME_KEY, vec![scheme])
            .unwrap();
        config
    }

    #[test]
    fn resolve_pinned_worker_rank_uses_explicit_rank_including_zero() {
        let worker = resolve_pinned_worker_rank(7, Some(0), Some(3)).unwrap();
        assert_eq!(worker.worker_id, 7);
        assert_eq!(worker.dp_rank, 0);
    }

    #[test]
    fn runtime_lora_capability_is_applied_before_lora_affinity() {
        let capability = "dynamo.runtime-lora/v2".to_string();
        let capable = runtime_config(&capability, "wandb-artifact");
        let workers = HashMap::from([(1, ModelRuntimeConfig::default()), (2, capable)]);
        let constraints = RoutingConstraints {
            required_taints: HashSet::from([capability]),
            ..Default::default()
        };
        let live = HashSet::from([1, 2]);

        let eligible = constrain_runtime_lora_workers(true, None, &live, &workers, &constraints);

        assert_eq!(eligible, Some(HashSet::from([2])));
    }

    #[test]
    fn runtime_lora_rejects_heterogeneous_resolver_sets() {
        let capability = "dynamo.runtime-lora/v2".to_string();
        let wandb = runtime_config(&capability, "wandb-artifact");
        let custom = runtime_config(&capability, "custom");
        let workers = HashMap::from([(1, wandb), (2, custom)]);
        let constraints = RoutingConstraints {
            required_taints: HashSet::from([capability]),
            ..Default::default()
        };
        let live = HashSet::from([1, 2]);

        let eligible = constrain_runtime_lora_workers(true, None, &live, &workers, &constraints);

        assert_eq!(eligible, Some(HashSet::new()));
    }

    #[test]
    fn runtime_lora_excludes_configured_workers_that_are_not_live() {
        let capability = "dynamo.runtime-lora/v2".to_string();
        let stale = runtime_config(&capability, "custom");
        let capable = runtime_config(&capability, "wandb-artifact");
        let workers = HashMap::from([(1, stale), (2, capable)]);
        let live = HashSet::from([2]);
        let constraints = RoutingConstraints {
            required_taints: HashSet::from([capability]),
            ..Default::default()
        };

        let eligible = constrain_runtime_lora_workers(true, None, &live, &workers, &constraints);

        assert_eq!(eligible, Some(HashSet::from([2])));
    }

    #[test]
    fn runtime_lora_rejects_incomplete_advertised_capability() {
        let capability = "dynamo.runtime-lora/v2".to_string();
        let constraints = RoutingConstraints {
            required_taints: HashSet::from([capability.clone()]),
            ..Default::default()
        };
        let mut missing_support = runtime_config(&capability, "wandb-artifact");
        missing_support
            .runtime_data
            .remove(RUNTIME_LORA_SUPPORT_RUNTIME_KEY);
        let mut false_support = runtime_config(&capability, "wandb-artifact");
        false_support
            .set_engine_specific(RUNTIME_LORA_SUPPORT_RUNTIME_KEY, false)
            .unwrap();
        let mut wrong_version = runtime_config(&capability, "wandb-artifact");
        wrong_version
            .set_engine_specific(RUNTIME_LORA_VERSIONS_RUNTIME_KEY, vec![1_u32])
            .unwrap();

        for config in [missing_support, false_support, wrong_version] {
            let workers = HashMap::from([
                (1, config),
                (2, runtime_config(&capability, "wandb-artifact")),
            ]);
            assert_eq!(
                constrain_runtime_lora_workers(
                    true,
                    None,
                    &HashSet::from([1, 2]),
                    &workers,
                    &constraints,
                ),
                Some(HashSet::from([2]))
            );
        }
    }

    #[test]
    fn runtime_lora_excludes_sglang_like_workers_without_capability() {
        let capability = "dynamo.runtime-lora/v2".to_string();
        let workers = HashMap::from([(1, ModelRuntimeConfig::default())]);
        let live = HashSet::from([1]);
        let constraints = RoutingConstraints {
            required_taints: HashSet::from([capability]),
            ..Default::default()
        };

        assert_eq!(
            constrain_runtime_lora_workers(true, None, &live, &workers, &constraints),
            Some(HashSet::new())
        );
    }

    #[test]
    fn runtime_lora_affinity_pins_unknown_adapter_to_one_worker() {
        let filter = LoraFilter::new(LoraRoutingTable::new(), LoraStateTracker::new());
        let eligible = HashSet::from([1, 2, 3]);

        let first = pin_runtime_lora_workers(&filter, "dyn-lora-test", &eligible, []).unwrap();
        let second = pin_runtime_lora_workers(&filter, "dyn-lora-test", &eligible, []).unwrap();

        assert_eq!(first.len(), 1);
        assert_eq!(first, second);
        assert!(first.is_subset(&eligible));
        let pinned = *first.iter().next().unwrap();
        assert_eq!(
            pin_runtime_lora_workers(&filter, "dyn-lora-test", &eligible, [pinned]).unwrap(),
            first
        );
        let alternate = *eligible.difference(&first).next().unwrap();
        assert_eq!(
            pin_runtime_lora_workers(&filter, "dyn-lora-test", &eligible, [alternate]).unwrap(),
            HashSet::from([alternate])
        );
        let error = pin_runtime_lora_workers(&filter, "dyn-lora-test", &eligible, [4]).unwrap_err();
        assert_eq!(
            error.downcast_ref::<DynamoError>().unwrap().error_type(),
            ErrorType::InvalidArgument
        );
    }

    #[test]
    fn resolve_pinned_worker_rank_uses_unique_rank_when_unset() {
        let worker = resolve_pinned_worker_rank(7, None, Some(3)).unwrap();
        assert_eq!(worker.worker_id, 7);
        assert_eq!(worker.dp_rank, 3);
    }

    #[test]
    fn resolve_pinned_worker_rank_rejects_unresolved_rank() {
        let error = resolve_pinned_worker_rank(7, None, None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("requires an explicit dp_rank"));
    }

    #[test]
    fn affinity_pin_supplies_rank_for_matching_explicit_worker() {
        assert_eq!(
            merge_affinity_pin(Some((7, None)), Some((7, Some(0)))),
            Some((7, Some(0)))
        );
        assert_eq!(
            merge_affinity_pin(Some((7, Some(2))), Some((7, Some(3)))),
            Some((7, Some(2)))
        );
    }

    #[test]
    fn pinned_worker_hint_prefill_uses_prefill_worker_before_backend() {
        let routing = RoutingHints {
            backend_instance_id: Some(1),
            prefill_worker_id: Some(2),
            dp_rank: Some(3),
            prefill_dp_rank: Some(4),
            ..Default::default()
        };

        assert_eq!(
            pinned_worker_hint(RequestPhase::Prefill, Some(&routing)),
            Some((2, Some(4)))
        );
    }

    #[test]
    fn pinned_worker_hint_decode_uses_decode_worker_before_backend() {
        let routing = RoutingHints {
            backend_instance_id: Some(1),
            decode_worker_id: Some(5),
            dp_rank: Some(6),
            ..Default::default()
        };

        assert_eq!(
            pinned_worker_hint(RequestPhase::Decode, Some(&routing)),
            Some((5, Some(6)))
        );
    }

    #[test]
    fn pinned_worker_hint_aggregated_uses_decode_worker_before_backend() {
        let routing = RoutingHints {
            backend_instance_id: Some(9),
            decode_worker_id: Some(5),
            dp_rank: Some(7),
            ..Default::default()
        };

        assert_eq!(
            pinned_worker_hint(RequestPhase::Aggregated, Some(&routing)),
            Some((5, Some(7)))
        );
    }

    #[test]
    fn affinity_validation_ignores_transient_overload() {
        let worker = WorkerWithDpRank::new(7, 0);
        let configs = HashMap::from([(7, ModelRuntimeConfig::default())]);
        let constraints = RoutingConstraints::default();
        let overloaded = HashSet::from([7]);
        let scheduling_eligibility =
            RoutingEligibility::new(None, Some(&overloaded), Some(worker), &constraints);
        let affinity_eligibility = RoutingEligibility::new(None, None, Some(worker), &constraints);

        assert_eq!(
            scheduling_eligibility
                .validate_worker_rank(&configs, worker)
                .err(),
            Some(WorkerEligibilityError::WorkerOverloaded { worker_id: 7 })
        );
        assert!(
            affinity_eligibility
                .validate_worker_rank(&configs, worker)
                .is_ok()
        );
    }
}
