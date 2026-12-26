// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! # Dynamo Router Host
//!
//! The router's request path. It embeds the selection core of `lib/router/kv-router` and adds
//! what a running request needs around it: session affinity, booking ownership, dispatch,
//! cancellation, migration, and the optional encode and prefill hops. `README.md` next to this
//! file has the layer map and the booking lifecycle.
//!
//! The model catalog (`dynamo_discovery`) builds the routers of this crate and passes in
//! what they need from above. This crate depends on `dynamo-state-sync`, which keeps the state it
//! reads up to date, and never on `dynamo-llm`.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Instant,
};

use anyhow::Result;
use dynamo_kv_events::event::RouterEvent;
use dynamo_kv_hashing::multimodal::BlockExtraInfo;
use dynamo_kv_hashing::routing::{BlockHashOptions, TokensWithHashes, compute_block_hash_for_seq};
use dynamo_kv_hints::KvHint;
use dynamo_kv_indexer::host::{
    ApproximateLruIncarnation, ApproximateLruStats, KvRouterError, LowerTierQueryOptions,
    RoutingDecisionHashes, SessionPrefixIndexer, TieredMatchDetails, max_reusable_blocks,
};
use dynamo_kv_router::config::{KvRouterConfig, min_initial_workers_from_env};
use dynamo_kv_router::plugins::experimental::resident_blocks::RESIDENT_BLOCKS;
use dynamo_kv_router::plugins::host::HintPolicyFactory;
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::host::check_role;
use dynamo_kv_router::plugins::request_classifier::{RequestClassifier, RequestClassifierContext};
#[cfg(test)]
use dynamo_kv_router::plugins::worker_selection::WorkerSelectionPolicy;
use dynamo_kv_router::plugins::worker_selection::{
    WorkerInfo, WorkerInputs, WorkerSelectionPolicyContext, WorkerSelectionPolicyFactory,
};
use dynamo_kv_router::tracking_hash::tracking_hash_context;
use dynamo_router_protocol::identity::{DEFAULT_ROUTING_GROUP, RoutingPartitionRef};
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use dynamo_runtime::{
    CancellationToken,
    component::{Client, Endpoint},
    error::{DynamoError, ErrorType},
    pipeline::error::PipelineError,
    traits::DistributedRuntimeProvider,
};
use dynamo_scheduler::host::{
    BookingHandle, CacheHitEstimates, CacheHitWeights, KvSchedulerError, OverlapAnalysis,
    OverloadedWorkerProvider, PotentialLoad, PrefillLoadEstimator, PromptView,
    RejectThresholdsProvider, RouterConfigOverride, RoutingConstraints, Selected,
    SelectionAdmission, SelectionError, SelectionOperation, SelectionOutcome, SelectionRun,
    SessionBinding, SharedKvCache, TrackingHashAlgorithm, TrackingHashContext, TrackingHashScope,
    WorkerAvailabilityProvider, WorkerConfigLike, WorkerInfoExt,
    cache_hit_estimates_from_tiered_matches, effective_prefill_tokens,
};
use dynamo_slot_tracker::host::{PrefillLoadHint, SchedulerBookingDescriptor};
use dynamo_worker_selection::host::SelectionConfig;

pub use dynamo_scheduler::host::OverlapScoresResponse;

pub(crate) mod embedded;
pub mod encoder_router;
pub mod lora_demand;
#[cfg(test)]
mod lora_demand_tests;
mod managed;
pub mod metrics;
pub mod plugins;
pub mod prefill_router;
mod request_lease;
pub mod role_routing;
mod routing_host;
pub(crate) use routing_host::hosted_picker;
pub(crate) use routing_host::hosted_request;
pub mod worker_set_target;

pub mod lora_routing;
pub mod migration;
mod scheduler_load;
pub mod session_affinity;

// Only the tracing guard of the shared test helpers is used here.
#[cfg(test)]
#[allow(dead_code)]
#[path = "../../../transports/src/test_utils.rs"]
mod test_utils;

pub use encoder_router::EncoderRouter;
pub use managed::ManagedKvRouter;
pub use prefill_router::PrefillRouter;
pub use routing_host::{EVERY_ROLE, check_hint_policies_route_on_kv_path};
pub use routing_host::{
    KvPushRouter, LlmDispatch, MultimodalCache, RoutingHost, RoutingHostBuilder,
};

use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_state_sync::{
    indexer::{self, Indexer, KvEventSourceRequirement},
    load::SchedulerLoadSender,
    membership::KvSourceMembershipWatch,
    runtime_configs::RuntimeConfigWatch,
    sequence::{SequenceError, SequenceRequest},
};

/// Where a `KvRouter` gets the worker-selection policy its partition runs.
#[derive(Clone, Default)]
pub enum SelectionPolicySource {
    /// The linked policy `KvRouterConfig` names for the worker role, resolved
    /// from the installed [`plugins::router_plugin_registry`]; Dynamo's
    /// default scorer and picker when it names none.
    #[default]
    Registry,
    /// This factory, called once per routing partition.
    Factory(WorkerSelectionPolicyFactory),
    /// A factory whose instance for the router's own partition is already
    /// built and probed; see [`PreparedSelectionPolicy`].
    Prepared(PreparedSelectionPolicy),
}

impl SelectionPolicySource {
    /// Resolve to the factory the partition will call. The label argument is retained for
    /// compatibility; the factory receives the typed worker role.
    pub fn resolve(
        &self,
        config: &KvRouterConfig,
        worker_type: WorkerType,
        _label: &'static str,
    ) -> Result<WorkerSelectionPolicyFactory> {
        match self {
            Self::Factory(factory) => Ok(factory.clone()),
            Self::Prepared(prepared) => Ok(prepared.factory.clone()),
            Self::Registry => plugins::router_plugin_registry()
                .resolve_for_worker_type(config, worker_type)?
                .ok_or_else(|| {
                    dynamo_kv_router::plugins::worker_selection::WorkerSelectionPolicyRegistryError::MissingDefault
                        .into()
                }),
        }
    }

    /// Construct the policy instance for the router's own partition (`model_name`
    /// in [`DEFAULT_ROUTING_GROUP`]) once and read its required inputs. An
    /// already `Prepared` source is returned as-is, so chained callers never
    /// invoke the factory a second time for that partition.
    pub fn prepare(
        self,
        config: &KvRouterConfig,
        worker_type: WorkerType,
        label: &'static str,
        model_name: Option<&str>,
    ) -> Result<PreparedSelectionPolicy> {
        let prepared = match self {
            Self::Prepared(prepared) => prepared,
            source => PreparedSelectionPolicy::prepare(
                source.resolve(config, worker_type, label)?,
                config,
                worker_type,
                model_name,
            )?,
        };
        if !prepared.inputs().contains(WorkerInputs::CACHE) {
            anyhow::ensure!(
                !config.serve_indexer,
                "serve_indexer requires the worker-selection policy to declare WorkerInputs::CACHE"
            );
            anyhow::ensure!(
                !config.enable_session_prefix_index,
                "enable_session_prefix_index requires the worker-selection policy to declare WorkerInputs::CACHE"
            );
            // Resident block counts come from the indexer that CACHE starts. The input is
            // experimental; this check is the frontend's only use of that namespace.
            anyhow::ensure!(
                !prepared.inputs().contains(RESIDENT_BLOCKS),
                "RESIDENT_BLOCKS requires the worker-selection policy to declare WorkerInputs::CACHE"
            );
        }
        Ok(prepared)
    }
}

/// One constructed policy instance: its required worker inputs, and a factory
/// that hands this instance to the first request for `partition` (the key
/// `embedded::EmbeddedSelection::start` builds) and defers every other call to
/// the wrapped factory. This keeps the one-call-per-partition contract while
/// letting the router read the inputs of the instance that actually serves.
///
/// Preparing also resolves the role's hint policies and checks, with [`check_role`], that they
/// fit the policy, so a bad combination fails when the router is built.
#[derive(Clone)]
pub struct PreparedSelectionPolicy {
    factory: WorkerSelectionPolicyFactory,
    inputs: WorkerInputs,
    prepare_inputs: WorkerInputs,
    hint_policies: HintPolicyFactory,
}

impl PreparedSelectionPolicy {
    fn prepare(
        inner: WorkerSelectionPolicyFactory,
        config: &KvRouterConfig,
        worker_type: WorkerType,
        model_name: Option<&str>,
    ) -> Result<Self> {
        let key = embedded::embedded_partition_key(model_name);
        let policy = inner(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(config),
            worker_type,
            key.as_ref(),
        ));
        let inputs =
            dynamo_scheduler::host::WorkerSelector::<ModelRuntimeConfig>::required_worker_inputs(
                &policy,
            );
        let hint_policies = plugins::router_plugin_registry().resolve_hint_policies(config)?;
        let prepare_inputs = check_role(
            worker_type,
            &policy,
            hint_policies.instances(&SelectionConfig::from(config), worker_type, key.as_ref()),
            config,
        )?;
        let slot = Arc::new(parking_lot::Mutex::new(Some(policy)));
        let factory: WorkerSelectionPolicyFactory = Arc::new(move |context| {
            if context.partition() == key.as_ref()
                && let Some(policy) = slot.lock().take()
            {
                return policy;
            }
            inner(context)
        });
        Ok(Self {
            factory,
            inputs,
            prepare_inputs,
            hint_policies,
        })
    }

    /// The optional worker inputs the prepared instance consumes.
    pub fn inputs(&self) -> WorkerInputs {
        self.inputs
    }

    /// The worker inputs whose resources the router starts: the policy's, plus those of the
    /// role's configured hint policies. Default hint policies add none.
    pub fn prepare_inputs(&self) -> WorkerInputs {
        self.prepare_inputs
    }

    /// The resolved hint policies the router's partitions run.
    pub fn hint_policies(&self) -> &HintPolicyFactory {
        &self.hint_policies
    }
}

#[derive(Clone, Copy)]
struct ApproximateLruRankRegistration {
    incarnation: ApproximateLruIncarnation,
    capacity: Option<usize>,
    reconciled: bool,
    retiring: bool,
}

#[derive(Default)]
struct ApproximateLruRankRegistry {
    ranks: HashMap<WorkerWithDpRank, ApproximateLruRankRegistration>,
    next_incarnation: ApproximateLruIncarnation,
}

impl ApproximateLruRankRegistry {
    fn register(
        &mut self,
        worker: WorkerWithDpRank,
        capacity: Option<usize>,
    ) -> ApproximateLruRankRegistration {
        self.next_incarnation = self.next_incarnation.wrapping_add(1).max(1);
        let registration = ApproximateLruRankRegistration {
            incarnation: self.next_incarnation,
            capacity,
            reconciled: false,
            retiring: false,
        };
        self.ranks.insert(worker, registration);
        registration
    }
}

type ApproximateLruRanks = Arc<parking_lot::Mutex<ApproximateLruRankRegistry>>;

async fn reconcile_approximate_lru_snapshot(
    indexer: &Indexer,
    snapshot: &HashMap<WorkerId, ModelRuntimeConfig>,
    registry: &ApproximateLruRanks,
) -> Result<(), KvRouterError> {
    let mut advertised = HashMap::new();
    for (&worker_id, config) in snapshot {
        let capacity = config
            .total_kv_blocks
            .and_then(|blocks| usize::try_from(blocks).ok())
            .filter(|blocks| *blocks > 0);
        let end_rank = config
            .data_parallel_start_rank
            .saturating_add(config.data_parallel_size);
        for dp_rank in config.data_parallel_start_rank..end_rank {
            advertised.insert(WorkerWithDpRank::new(worker_id, dp_rank), capacity);
        }
    }

    let retirements = {
        let mut registry = registry.lock();
        for (worker, registration) in &mut registry.ranks {
            if !advertised.contains_key(worker) {
                registration.retiring = true;
                registration.reconciled = false;
            }
        }
        let retirements = registry
            .ranks
            .iter()
            .filter(|(_, registration)| registration.retiring)
            .map(|(&worker, registration)| (worker, registration.incarnation))
            .collect::<Vec<_>>();

        for (worker, advertised_capacity) in advertised {
            let mut registration = match registry.ranks.get(&worker).copied() {
                Some(registration) if registration.retiring => continue,
                Some(mut registration) => {
                    // Missing capacity pins this worker incarnation to TTL until removal.
                    let effective_capacity = registration.capacity.and(advertised_capacity);
                    if registration.capacity == effective_capacity && registration.reconciled {
                        continue;
                    }
                    registration.capacity = effective_capacity;
                    registration
                }
                None => registry.register(worker, advertised_capacity),
            };
            if registration.capacity.is_none() {
                tracing::warn!(
                    worker_id = worker.worker_id,
                    dp_rank = worker.dp_rank,
                    "Approximate LRU requires a positive per-rank total_kv_blocks; clearing this rank and using TTL until it is removed and re-registered"
                );
            }
            registration.reconciled = indexer
                .set_approximate_lru_capacity_now(
                    worker,
                    registration.incarnation,
                    registration.capacity,
                )
                .is_ok();
            registry.ranks.insert(worker, registration);
        }
        retirements
    };

    for (worker, incarnation) in retirements {
        indexer
            .reset_worker_dp_rank_and_wait(worker.worker_id, worker.dp_rank)
            .await?;
        let mut registry = registry.lock();
        if registry.ranks.get(&worker).is_some_and(|registration| {
            registration.retiring && registration.incarnation == incarnation
        }) {
            registry.ranks.remove(&worker);
        }
    }

    Ok(())
}

/// What an earlier pass found for a worker: the ranks it declared when the
/// worker is hybrid, `None` when the worker is dense.
type RecurrentRanksSeen = HashMap<WorkerId, Option<std::ops::Range<u32>>>;

/// What one pass over the runtime configs found for the indexer.
#[derive(Debug, Default)]
struct RecurrentRankChanges {
    /// Hybrid ranks that no earlier pass declared.
    undeclared: Vec<WorkerWithDpRank>,
    /// Ranks an earlier pass declared that are gone: every rank of a worker
    /// that left, and the ranks a worker no longer has.
    departed: Vec<WorkerWithDpRank>,
}

/// The hybrid ranks in `workers` that no earlier pass declared, and the
/// ranks an earlier pass declared that `workers` no longer has. `seen`
/// matches `workers` afterwards.
///
/// A worker's layout is read once. It follows from the model the worker
/// serves, which does not change under a worker id, so `seen` keeps dense
/// workers too and a later pass skips them: a change to one worker's runtime
/// config does not read the layout of the whole fleet again. A worker that
/// left is forgotten, so it is read and declared again when it returns.
///
/// The caller holds the watch's borrow, which blocks the watch's sender, so
/// this touches no indexer.
fn recurrent_rank_changes(
    workers: &HashMap<WorkerId, ModelRuntimeConfig>,
    seen: &mut RecurrentRanksSeen,
) -> RecurrentRankChanges {
    let mut changes = RecurrentRankChanges::default();
    let seen_before = seen.len();
    let mut still_here = 0;
    for (&worker_id, config) in workers {
        let earlier = seen.get(&worker_id);
        still_here += usize::from(earlier.is_some());
        // Dense, as an earlier pass found.
        if matches!(earlier, Some(None)) {
            continue;
        }
        let Ok(ranks) = config.data_parallel_rank_range() else {
            continue;
        };
        // Declared with these ranks on an earlier pass.
        let earlier = earlier.and_then(Option::as_ref);
        if earlier == Some(&ranks) {
            continue;
        }
        // The worker joins its recurrent groups and publishes one event per
        // complete checkpoint, so the group list only says whether it has any.
        let is_hybrid = config
            .runtime_data
            .get("kv_cache_group_layout_v1")
            .and_then(|layout| layout.get("recurrent_groups"))
            .and_then(serde_json::Value::as_array)
            .is_some_and(|groups| !groups.is_empty());
        if !is_hybrid {
            // Hybrid on an earlier pass: the ranks it declared are gone.
            changes.departed.extend(
                earlier
                    .cloned()
                    .into_iter()
                    .flatten()
                    .map(|rank| WorkerWithDpRank::new(worker_id, rank)),
            );
            seen.insert(worker_id, None);
            continue;
        }
        // The worker's ranks changed: the ones it no longer has are gone.
        if let Some(earlier) = earlier {
            changes.departed.extend(
                earlier
                    .clone()
                    .filter(|rank| !ranks.contains(rank))
                    .map(|rank| WorkerWithDpRank::new(worker_id, rank)),
            );
        }
        changes.undeclared.extend(
            ranks
                .clone()
                .map(|rank| WorkerWithDpRank::new(worker_id, rank)),
        );
        seen.insert(worker_id, Some(ranks));
    }
    // A worker of an earlier pass has left: the ranks it declared are gone.
    if still_here < seen_before {
        seen.retain(|&worker_id, ranks| {
            let stays = workers.contains_key(&worker_id);
            if !stays {
                changes.departed.extend(
                    ranks
                        .clone()
                        .into_iter()
                        .flatten()
                        .map(|rank| WorkerWithDpRank::new(worker_id, rank)),
                );
            }
            stays
        });
    }
    changes
}

fn start_recurrent_layout_reconciler(
    indexer: Indexer,
    mut workers: RuntimeConfigWatch,
    cancellation: CancellationToken,
) {
    tokio::spawn(async move {
        // What earlier passes found, so that a change to one worker's
        // runtime config does not read or declare the whole fleet again.
        let mut seen = RecurrentRanksSeen::new();
        loop {
            // The borrow ends with this statement, before the indexer is touched.
            let changes = recurrent_rank_changes(&workers.borrow_and_update(), &mut seen);
            // One call each: the first pass names the whole fleet, and the
            // indexer copies its worker summaries once per call, or once per
            // checkpoint lane on a local indexer, not once per rank.
            indexer.retire_recurrent_layouts(&changes.departed);
            indexer.declare_recurrent_layouts(&changes.undeclared);
            tokio::select! {
                _ = cancellation.cancelled() => break,
                changed = workers.changed() => if changed.is_err() { break; },
            }
        }
    });
}

fn start_approximate_lru_reconciler(
    indexer: Indexer,
    mut workers: RuntimeConfigWatch,
    registry: ApproximateLruRanks,
    cancellation: CancellationToken,
) {
    tokio::spawn(async move {
        loop {
            let changed = tokio::select! {
                _ = cancellation.cancelled() => break,
                changed = workers.changed() => changed,
            };
            if changed.is_err() {
                break;
            }
            let snapshot = workers.borrow_and_update().clone();
            if let Err(error) =
                reconcile_approximate_lru_snapshot(&indexer, &snapshot, &registry).await
            {
                tracing::error!(%error, "Failed to reconcile approximate LRU capacities");
            }
        }
    });
}

fn start_approximate_lru_metrics(
    indexer: Indexer,
    metrics: Arc<metrics::ApproximateLruMetrics>,
    cancellation: CancellationToken,
) {
    tokio::spawn(async move {
        let mut previous = ApproximateLruStats::default();
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(1));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                _ = cancellation.cancelled() => break,
                _ = interval.tick() => {
                    match indexer.approximate_lru_stats().await {
                        Ok(stats) => metrics.observe(stats, &mut previous),
                        Err(error) => tracing::warn!(%error, "Failed to collect approximate LRU metrics"),
                    }
                }
            }
        }
    });
}

pub(crate) fn to_worker_selection_session_context(
    context: &dynamo_frontend_protocols::worker::preprocessor::AgentContext,
) -> dynamo_router_protocol::session::SessionContext {
    use dynamo_frontend_protocols::worker::preprocessor::{AgentContext, InputTrigger};
    use dynamo_router_protocol::session::{SessionContext, WorkerSelectionInputTrigger};

    // Keep this exhaustive so a new wire-level field must be handled here.
    let AgentContext {
        session_id,
        parent_session_id,
        session_final,
        agent_headers,
        input_trigger,
    } = context;
    let input_trigger = input_trigger.map(|trigger| match trigger {
        InputTrigger::UserMessage => WorkerSelectionInputTrigger::UserMessage,
        InputTrigger::ToolResult => WorkerSelectionInputTrigger::ToolResult,
        InputTrigger::Other => WorkerSelectionInputTrigger::Other,
    });
    SessionContext::new(
        session_id.clone(),
        parent_session_id.clone(),
        *session_final,
        input_trigger,
    )
    .with_agent_headers(agent_headers.clone())
}

pub enum FindBestMatchOutcome {
    Routed {
        worker: WorkerWithDpRank,
        overlap_blocks: u32,
        effective_overlap_blocks: f64,
        cached_tokens: usize,
        selected_raw_cached_tokens: Option<usize>,
        max_raw_cached_tokens: Option<usize>,
        potential_decode_blocks: u64,
        routing_hashes: Option<RoutingDecisionHashes>,
        kv_hint: Option<KvHint>,
    },
    QueueRejected {
        rejection: dynamo_admission::host::QueueRejection,
    },
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum FindBestMatchAdmission {
    WithAdmission,
    WithoutAdmission,
}

/// A routed outcome with the booking's handle, when the request was booked.
/// Dropping the handle frees the booking; the caller commits it into its own
/// cleanup.
#[doc(hidden)]
pub struct AdmittedFindBestMatchOutcome {
    pub(crate) outcome: FindBestMatchOutcome,
    pub(crate) booking: Option<AdmittedBooking>,
    /// The selected worker's scheduler-load snapshot; set only by advisory
    /// probes (`FindBestMatchAdmission::WithoutAdmission`), which never book.
    pub(crate) advisory_load: Option<dynamo_scheduler::host::AdvisoryWorkerLoad>,
    /// Set by the request classifier; replaces the request's `priority` on dispatch.
    pub(crate) backend_priority: Option<i32>,
    /// The policy class the request classifier set, when it overrode the request's.
    pub(crate) policy_class: Option<String>,
}

impl AdmittedFindBestMatchOutcome {
    #[doc(hidden)]
    pub fn into_parts(self) -> (FindBestMatchOutcome, Option<AdmittedBooking>) {
        (self.outcome, self.booking)
    }
}

/// Keeps feature-owned demand attached to its scheduler booking until enrollment.
#[doc(hidden)]
pub struct AdmittedBooking {
    handle: BookingHandle,
    demand: Option<crate::lora_demand::LoraDemandLease>,
}

impl AdmittedBooking {
    pub(crate) fn commit(
        self,
    ) -> (
        SchedulerBookingDescriptor,
        Option<crate::lora_demand::LoraDemandLease>,
    ) {
        (self.handle.commit(), self.demand)
    }

    pub(crate) async fn release(self) -> Result<(), SequenceError> {
        drop(self.demand);
        self.handle.release().await
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct WorkerCacheHitEstimate {
    pub effective_overlap_blocks: f64,
}

impl WorkerCacheHitEstimate {
    pub fn rounded_overlap_blocks(self) -> u32 {
        self.effective_overlap_blocks.round() as u32
    }
}

fn cache_hit_for_worker(
    cache_hit_estimates: &CacheHitEstimates,
    worker: WorkerWithDpRank,
) -> WorkerCacheHitEstimate {
    WorkerCacheHitEstimate {
        effective_overlap_blocks: cache_hit_estimates
            .effective_overlap_blocks
            .get(&worker)
            .copied()
            .unwrap_or(0.0),
    }
}

/// Context marking a router's refusal of an unknown policy class when the request enters its
/// class. It wraps the unchanged `DynamoError` and displays as it, so hosts see the same class,
/// reason, status and message; the prefill handoff recognizes this refusal by type.
#[derive(Debug)]
pub(crate) struct UnknownPolicyClassRefusal(DynamoError);

impl std::fmt::Display for UnknownPolicyClassRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

fn map_scheduler_error(error: dynamo_scheduler::host::KvSchedulerError) -> anyhow::Error {
    // Keep the two overload cases apart. A single overloaded worker can be
    // retried elsewhere; a pool with no free worker cannot, and migrating it
    // would just bounce the request around. A filter rejection or a pool with
    // no eligible worker is unavailable, not overload, and becomes HTTP 503.
    let unknown_policy_class = matches!(
        error,
        dynamo_scheduler::host::KvSchedulerError::UnknownPolicyClass(_)
    );
    let (error_type, overloaded) = match error {
        dynamo_scheduler::host::KvSchedulerError::PinnedWorkerOverloaded { .. } => {
            (ErrorType::WorkerOverloaded, true)
        }
        dynamo_scheduler::host::KvSchedulerError::AllEligibleWorkersOverloaded => {
            (ErrorType::ResourceExhausted, true)
        }
        dynamo_scheduler::host::KvSchedulerError::DeadlineExceeded => {
            (ErrorType::DeadlineExceeded, false)
        }
        dynamo_scheduler::host::KvSchedulerError::AllEligibleWorkersFiltered => {
            (ErrorType::Unavailable, false)
        }
        dynamo_scheduler::host::KvSchedulerError::NoEndpoints => {
            // The frontend logs Unavailable errors only at debug level.
            tracing::warn!("KV router cannot route request: {error}");
            (ErrorType::Unavailable, false)
        }
        dynamo_scheduler::host::KvSchedulerError::UnknownPolicyClass(_) => {
            (ErrorType::InvalidArgument, false)
        }
        _ => return error.into(),
    };

    let message = error.to_string();
    let error = DynamoError::builder()
        .error_type(error_type)
        .message(message.clone());
    let error = if error_type == ErrorType::DeadlineExceeded {
        error.reason(
            dynamo_runtime::error::ErrorReason::new("router.queue_deadline_exceeded")
                .expect("registered queue deadline reason"),
        )
    } else {
        error
    };
    if overloaded {
        error
            .cause(PipelineError::ServiceOverloaded(message))
            .build()
            .into()
    } else if unknown_policy_class {
        let error = error.build();
        anyhow::Error::new(error.clone()).context(UnknownPolicyClassRefusal(error))
    } else {
        error.build().into()
    }
}

/// KV events from engines the frontend dials directly: the ZMQ ingress, with two
/// differences. Its listeners feed the frontend's own index, built as the
/// runtime ingress builds its own, so it has the component's indexer metrics
/// and session updates; the index the selection core would create has
/// neither. And an engine advertising no publishers at all stays schedulable
/// without prefix-cache scoring, as it does behind a sidecar; the plain ZMQ
/// ingress holds such a worker back as incomplete.
struct DirectKvIngress {
    listeners: dynamo_kv_router::services::selection::ZmqDirectIngress,
    indexer: Indexer,
}

impl DirectKvIngress {
    fn new(indexer: Indexer) -> Self {
        Self {
            listeners: Default::default(),
            indexer,
        }
    }
}

#[async_trait::async_trait]
impl dynamo_scheduler::host::KvEventIngress for DirectKvIngress {
    fn attach(
        &self,
        index: &Arc<dynamo_scheduler::host::IndexRegistry>,
        cancel_token: CancellationToken,
    ) {
        self.listeners.attach(index, cancel_token);
    }

    fn open(
        &self,
        index: &dynamo_scheduler::host::IndexRegistry,
        key: &dynamo_router_protocol::identity::RoutingPartitionId,
        block_size: u32,
    ) -> Indexer {
        // The listeners claim the partition's index from the registry.
        index.adopt_indexer(key.clone(), block_size, self.indexer.clone())
    }

    fn missing_metadata(
        &self,
        record: &dynamo_scheduler::host::WorkerCatalogRecord,
    ) -> Vec<String> {
        if record.listener_endpoints().is_empty() {
            return Vec::new();
        }
        self.listeners.missing_metadata(record)
    }

    async fn reconcile(
        &self,
        previous: Option<&dynamo_scheduler::host::WorkerCatalogRecord>,
        record: &dynamo_scheduler::host::WorkerCatalogRecord,
    ) -> Result<(), SelectionError> {
        self.listeners.reconcile(previous, record).await
    }

    async fn detach(&self, record: &dynamo_scheduler::host::WorkerCatalogRecord) {
        self.listeners.detach(record).await;
    }
}

/// A KvRouter only decides which worker you should use. It doesn't send you there.
/// TODO: Rename this to indicate it only selects a worker, it does not route.
pub struct KvRouter {
    pub(crate) admission_policy: Option<Arc<crate::lora_routing::LoraKvPolicy>>,
    indexer: Indexer,
    selection: embedded::EmbeddedSelection,
    required_worker_inputs: dynamo_kv_router::plugins::worker_selection::WorkerInputs,
    workers_with_configs: RuntimeConfigWatch,
    block_size: u32,
    kv_router_config: KvRouterConfig,
    prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
    cancellation_token: CancellationToken,
    client: Client,
    lookahead_tokens: u32,
    ingress: Option<Arc<indexer::RuntimeIngress>>,
    tracking_hash: TrackingHashContext,
    tracking_model_name: String,
    approximate_lru_ranks: ApproximateLruRanks,
    request_leases: request_lease::RequestLeaseManager,
    /// Optional external shared KV cache pool. When present, `find_best_match`
    /// queries it in parallel with the indexer and factors shared hits into scoring.
    shared_cache: Option<Arc<dyn SharedKvCache>>,
    teardown_task_guard: Option<dynamo_runtime::engine::EngineContextGuard>,
    /// Optional session-aware logical prefix index.
    session_prefix_index: Option<Arc<SessionPrefixIndexer>>,
}

fn resolve_tracking_model_name(
    algorithm: TrackingHashAlgorithm,
    model_name: Option<&str>,
) -> Result<String> {
    if algorithm == TrackingHashAlgorithm::KeyedXxh3V1 {
        return model_name
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
            .ok_or_else(|| {
                anyhow::anyhow!("model_name is required for keyed router tracking hashes")
            });
    }
    Ok(model_name.unwrap_or_default().to_owned())
}

impl KvRouter {
    #[cfg(feature = "testing")]
    pub fn lora_demand_for_testing(&self) -> Option<&Arc<crate::lora_demand::LoraDemand>> {
        self.admission_policy
            .as_ref()
            .expect("test router must have a LoRA admission policy")
            .demand()
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn new(
        endpoint: Endpoint,
        client: Client,
        workers_with_configs: RuntimeConfigWatch,
        kv_source_membership: Option<KvSourceMembershipWatch>,
        block_size: u32,
        policy: SelectionPolicySource,
        kv_router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        metric_worker_type: &'static str,
        model_name: Option<String>,
        lookahead_tokens: u32,
        shared_cache: Option<Arc<dyn SharedKvCache>>,
        lora_filter: Option<Arc<dynamo_lora::LoraFilter>>,
    ) -> Result<Self> {
        Self::new_with_worker_role(
            endpoint,
            client,
            workers_with_configs,
            kv_source_membership,
            block_size,
            policy,
            kv_router_config,
            prefill_load_estimator,
            None,
            metric_worker_type,
            model_name,
            lookahead_tokens,
            shared_cache,
            lora_filter,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn new_with_worker_role(
        endpoint: Endpoint,
        client: Client,
        workers_with_configs: RuntimeConfigWatch,
        kv_source_membership: Option<KvSourceMembershipWatch>,
        block_size: u32,
        policy: SelectionPolicySource,
        kv_router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        worker_role: Option<WorkerType>,
        metric_worker_type: &'static str,
        model_name: Option<String>,
        lookahead_tokens: u32,
        shared_cache: Option<Arc<dyn SharedKvCache>>,
        lora_filter: Option<Arc<dynamo_lora::LoraFilter>>,
    ) -> Result<Self> {
        let parent_token = endpoint.component().drt().child_token();
        let scheduler_load = SchedulerLoadSender::disabled(parent_token.child_token());

        Self::new_with_worker_role_and_scheduler_load(
            endpoint,
            client,
            workers_with_configs,
            kv_source_membership,
            block_size,
            policy,
            kv_router_config,
            prefill_load_estimator,
            worker_role,
            metric_worker_type,
            model_name,
            lookahead_tokens,
            shared_cache,
            lora_filter.map(|filter| crate::lora_routing::LoraKvPolicy::kv(filter, None)),
            scheduler_load,
            parent_token,
            false,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn new_with_worker_role_and_scheduler_load(
        endpoint: Endpoint,
        client: Client,
        workers_with_configs: RuntimeConfigWatch,
        kv_source_membership: Option<KvSourceMembershipWatch>,
        block_size: u32,
        policy: SelectionPolicySource,
        kv_router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        worker_role: Option<WorkerType>,
        metric_worker_type: &'static str,
        model_name: Option<String>,
        lookahead_tokens: u32,
        shared_cache: Option<Arc<dyn SharedKvCache>>,
        admission_policy: Option<Arc<crate::lora_routing::LoraKvPolicy>>,
        scheduler_load: SchedulerLoadSender,
        parent_token: CancellationToken,
        has_direct_kv_events: bool,
    ) -> Result<Self> {
        let mut kv_router_config = kv_router_config.unwrap_or_default();
        kv_router_config
            .apply_policy_config()
            .map_err(anyhow::Error::msg)?;
        kv_router_config.validate().map_err(anyhow::Error::msg)?;
        let worker_type = worker_role.unwrap_or(WorkerType::Aggregated);
        let prepared = policy.prepare(
            &kv_router_config,
            worker_type,
            metric_worker_type,
            model_name.as_deref(),
        )?;
        // A configured hint policy that reads KV copy sources starts the KV index even when the
        // worker-selection policy does not read it.
        let required_worker_inputs = prepared.inputs();
        let index_inputs = prepared.prepare_inputs();
        let hint_policies = prepared.hint_policies().clone();
        let policy_factory = prepared.factory;
        // The model manager gates client construction as well, but preserve the capability boundary for
        // direct KvRouter callers.
        let shared_cache = if index_inputs.contains(WorkerInputs::CACHE) {
            shared_cache
        } else {
            None
        };
        let tracking_hash = tracking_hash_context(&kv_router_config)?;
        let tracking_model_name =
            resolve_tracking_model_name(tracking_hash.algorithm(), model_name.as_deref())?;
        let kv_event_source_requirement =
            KvEventSourceRequirement::derive(worker_role, &kv_router_config, index_inputs);
        let component = endpoint.component();
        // All chooser tasks are children of the routing load context owner.
        let cancellation_token = parent_token.child_token();
        let cancellation_guard = cancellation_token.clone().drop_guard();
        let min_initial_workers = min_initial_workers_from_env()?;
        let session_prefix_index = kv_router_config
            .enable_session_prefix_index
            .then(|| Arc::new(SessionPrefixIndexer::new()));
        if let (Some(cache), Some(index)) = (shared_cache.as_ref(), session_prefix_index.as_ref()) {
            cache.attach_session_prefix_index(Arc::clone(index));
        }

        // Engines the frontend dials directly publish KV events on their own ZMQ
        // sockets, which the selection core subscribes to per worker rank;
        // otherwise the runtime ingress feeds the index from the event plane.
        let (ingress, runtime_ingress, indexer): (
            Arc<dyn dynamo_scheduler::host::KvEventIngress>,
            Option<Arc<indexer::RuntimeIngress>>,
            Indexer,
        ) = if has_direct_kv_events {
            // Other routers find a served index through discovery, and a
            // frontend that dials its engines keeps a process-local one:
            // nothing could reach the index. Say so, not start without it.
            anyhow::ensure!(
                !kv_router_config.serve_indexer,
                "serve_indexer is not supported when the frontend dials its engines directly: \
                 its discovery is process-local, so no other router could find the served index"
            );
            let indexer = indexer::build(
                component,
                &kv_router_config,
                block_size,
                model_name.as_deref(),
                cancellation_token.child_token(),
                session_prefix_index.clone(),
                plugins::mode_selectors(),
            )
            .await?;
            (
                Arc::new(DirectKvIngress::new(indexer.clone())),
                None,
                indexer,
            )
        } else {
            let runtime_ingress = indexer::RuntimeIngress::start(indexer::RuntimeIngressArgs {
                endpoint: &endpoint,
                kv_router_config: &kv_router_config,
                block_size,
                model_name: model_name.as_deref(),
                worker_role,
                metric_worker_type,
                worker_inputs: index_inputs,
                kv_event_source_requirement,
                kv_source_membership,
                cancellation_token: cancellation_token.clone(),
                session_prefix_index: session_prefix_index.clone(),
                remote_indexer_selectors: plugins::mode_selectors(),
            })
            .await?;
            let indexer = runtime_ingress.indexer().clone();
            (runtime_ingress.clone(), Some(runtime_ingress), indexer)
        };
        // Without KV events no checkpoint can arrive, so declaring a worker
        // hybrid would only take away the credit its recorded prefixes earn.
        // An indexer that keeps no layouts has nothing to reconcile.
        if kv_router_config.use_kv_events && indexer.keeps_recurrent_layouts() {
            start_recurrent_layout_reconciler(
                indexer.clone(),
                workers_with_configs.clone(),
                cancellation_token.clone(),
            );
        }
        let approximate_lru_metrics = metrics::ApproximateLruMetrics::from_component(component);
        let configured_policy = kv_router_config.router_approximate_cache_policy.to_string();
        let effective_policy = if matches!(indexer, Indexer::None) {
            "disabled"
        } else if indexer.uses_approximate_lru() {
            "lru"
        } else {
            "ttl"
        };
        approximate_lru_metrics.set_policies(&configured_policy, effective_policy);

        if min_initial_workers > 0 && !kv_router_config.skip_initial_worker_wait {
            let mut startup_watch = workers_with_configs.clone();
            let _ = startup_watch
                .wait_for(|m| m.len() >= min_initial_workers)
                .await
                .map_err(|_| {
                    anyhow::anyhow!(
                        "runtime config watch closed before {} workers appeared",
                        min_initial_workers
                    )
                })?;
        }

        let approximate_lru_ranks = Arc::new(parking_lot::Mutex::new(
            ApproximateLruRankRegistry::default(),
        ));
        if indexer.uses_approximate_lru() {
            let snapshot = workers_with_configs.borrow().clone();
            reconcile_approximate_lru_snapshot(&indexer, &snapshot, &approximate_lru_ranks).await?;
            start_approximate_lru_reconciler(
                indexer.clone(),
                workers_with_configs.clone(),
                Arc::clone(&approximate_lru_ranks),
                cancellation_token.child_token(),
            );
            start_approximate_lru_metrics(
                indexer.clone(),
                approximate_lru_metrics,
                cancellation_token.child_token(),
            );
        }

        let client_for_overload = client.clone();
        let overloaded_worker_provider: OverloadedWorkerProvider =
            Arc::new(move || client_for_overload.overloaded_instance_ids());

        // The queue checks the live busy thresholds against its own booked load at
        // selection; the worker monitor keeps only the decode check on the engine-reported
        // `kv_used_blocks`, the signal the queue cannot see.
        let reject_thresholds = scheduler_load.route_busy_thresholds().map(|thresholds| {
            Arc::new(move || thresholds.get().into()) as RejectThresholdsProvider
        });

        let client_for_registration = client.clone();
        let registration_availability_provider: dynamo_state_sync::metrics::RegistrationAvailabilityProvider =
            Arc::new(move || client_for_registration.available_instance_ids());

        let client_for_availability = client.clone();
        let available_worker_provider: WorkerAvailabilityProvider =
            Arc::new(move || client_for_availability.available_instance_ids());

        let request_leases =
            request_lease::RequestLeaseManager::new(cancellation_token.child_token());
        let (selection, replica_ingress) = embedded::EmbeddedSelection::start(
            embedded::EmbeddedSelectionArgs {
                kv_router_config: kv_router_config.clone(),
                worker_role,
                metric_worker_type,
                model_name: model_name.clone(),
                block_size,
                lookahead_tokens,
                prefill_load_estimator: prefill_load_estimator.clone(),
                overloaded_worker_provider,
                reject_thresholds,
                available_worker_provider,
                registration_availability_provider,
                shared_cache: shared_cache.clone(),
                ingress,
                scheduler_load,
                endpoint: endpoint.clone(),
                // One process may host several routers for the same endpoint, and peers
                // tell their mirrored bookings apart by this id, so it is per router.
                router_id: rand::random(),
                policy_factory,
                hint_policies,
            },
            workers_with_configs.clone(),
            Some(request_leases.replica_observer()),
            cancellation_token.child_token(),
        )
        .await?;
        request_leases.set_scheduler(selection.scheduler().booking_cleanup());
        // Peers count each keepalive as progress on their copy of the booking.
        if kv_router_config.router_replica_sync {
            request_leases.start_keepalives(
                selection.scheduler().prefill_keepalive(),
                cancellation_token.child_token(),
            );
        }

        // Inbound lifecycle events start only now that their consumer can
        // release bookings.
        replica_ingress.start().await?;
        tracing::info!("KV Routing initialized");
        let cancellation_token = cancellation_guard.disarm();
        Ok(Self {
            admission_policy,
            indexer,
            selection,
            required_worker_inputs,
            workers_with_configs,
            block_size,
            kv_router_config,
            prefill_load_estimator,
            cancellation_token,
            client,
            lookahead_tokens,
            ingress: runtime_ingress,
            tracking_hash,
            tracking_model_name,
            approximate_lru_ranks,
            request_leases,
            shared_cache,
            teardown_task_guard: None,
            session_prefix_index,
        })
    }

    /// Attach a request classifier before placing this router into service.
    /// Classifier lifecycles belong to aggregated routing and, in disaggregated serving, to
    /// the `PrefillRouter` in front of a prefill set's router.
    pub fn with_request_classifier(self, classifier: impl RequestClassifier) -> Result<Self> {
        self.install_request_classifier(Box::new(classifier))?;
        Ok(self)
    }

    /// Attach a catalog-created request classifier before placing this router into service.
    pub fn install_request_classifier(&self, classifier: Box<dyn RequestClassifier>) -> Result<()> {
        if !self
            .selection
            .scheduler()
            .install_request_classifier(classifier, self.cancellation_token.child_token())
        {
            anyhow::bail!("request classifier is already configured");
        }
        tracing::info!(model = %self.tracking_model_name, "installed linked request classifier");
        Ok(())
    }

    pub(crate) fn worker_infos_from_configs(
        configs: &HashMap<WorkerId, ModelRuntimeConfig>,
    ) -> Vec<WorkerInfo> {
        configs
            .iter()
            .flat_map(|(&worker_id, config)| {
                let start = config.data_parallel_start_rank();
                let end = start.saturating_add(config.data_parallel_size());
                (start..end)
                    .map(move |rank| WorkerInfo::of(WorkerWithDpRank::new(worker_id, rank), config))
            })
            .collect()
    }

    /// Cached per-rank capacity and registration state for this router's classifier.
    pub fn request_classifier_context(&self) -> RequestClassifierContext {
        let workers = self.workers_with_configs.clone();
        RequestClassifierContext::new(self.block_size, move || {
            Self::worker_infos_from_configs(&workers.borrow())
        })
    }

    /// Attach a shared request classifier runtime before placing this router into service.
    pub(crate) fn install_request_classifier_runtime(
        &self,
        runtime: Arc<dynamo_admission::RequestClassifierRuntime>,
    ) -> Result<()> {
        if !self
            .selection
            .scheduler()
            .install_request_classifier_runtime(runtime)
        {
            anyhow::bail!("request classifier is already configured");
        }
        tracing::info!(model = %self.tracking_model_name, "installed shared request classifier runtime");
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn request_classifier_runtime(
        &self,
    ) -> Option<Arc<dynamo_admission::RequestClassifierRuntime>> {
        self.selection.scheduler().request_classifier_runtime()
    }

    pub(crate) fn begin_request_lifecycle(
        &self,
        request_id: &str,
    ) -> Result<Option<dynamo_scheduler::host::RequestLifecycle>, KvSchedulerError> {
        self.selection
            .scheduler()
            .begin_request_lifecycle(request_id)
    }

    pub fn set_teardown_task_guard(
        &mut self,
        task_guard: dynamo_runtime::engine::EngineContextGuard,
    ) {
        if let Some(ingress) = &self.ingress {
            ingress.set_task_guard(task_guard.clone());
        }
        self.teardown_task_guard = Some(task_guard);
    }

    /// Get a reference to the client used by this KvRouter
    pub fn client(&self) -> &Client {
        &self.client
    }

    pub fn indexer(&self) -> &Indexer {
        &self.indexer
    }

    pub fn kv_router_config(&self) -> &KvRouterConfig {
        &self.kv_router_config
    }

    pub fn policy_control(&self) -> &Arc<dynamo_scheduler::host::RuntimePolicyControl> {
        self.selection.scheduler().policy_control()
    }

    pub fn required_worker_inputs(
        &self,
    ) -> dynamo_kv_router::plugins::worker_selection::WorkerInputs {
        self.required_worker_inputs
    }

    pub fn lookahead_tokens(&self) -> u32 {
        self.lookahead_tokens
    }

    fn approximate_lru_rank_registration(
        &self,
        worker: WorkerWithDpRank,
    ) -> Option<ApproximateLruRankRegistration> {
        if !self.indexer.uses_approximate_lru() {
            return None;
        }
        // Serialize the authoritative MRC recheck with rank retirement. A request
        // that observed the prior snapshot cannot re-register a rank after its
        // reset has begun.
        let mut registry = self.approximate_lru_ranks.lock();
        if registry
            .ranks
            .get(&worker)
            .is_some_and(|registration| registration.retiring)
        {
            return None;
        }
        let configs = self.workers_with_configs.borrow();
        let config = configs.get(&worker.worker_id)?;
        let end_rank = config
            .data_parallel_start_rank
            .saturating_add(config.data_parallel_size);
        if !(config.data_parallel_start_rank..end_rank).contains(&worker.dp_rank) {
            return None;
        }
        let capacity = config
            .total_kv_blocks
            .and_then(|blocks| usize::try_from(blocks).ok())
            .filter(|blocks| *blocks > 0);
        drop(configs);

        let mut registration = match registry.ranks.get(&worker).copied() {
            Some(registration) => registration,
            None => registry.register(worker, capacity),
        };
        if registration.reconciled {
            return Some(registration);
        }
        if let Err(error) = self.indexer.set_approximate_lru_capacity_now(
            worker,
            registration.incarnation,
            registration.capacity,
        ) {
            tracing::warn!(
                worker_id = worker.worker_id,
                dp_rank = worker.dp_rank,
                %error,
                "Failed to register approximate LRU rank"
            );
            return None;
        }
        registration.reconciled = true;
        registry.ranks.insert(worker, registration);
        Some(registration)
    }

    fn tracking_hash_scope(&self) -> TrackingHashScope<'_> {
        TrackingHashScope {
            partition: RoutingPartitionRef::new(&self.tracking_model_name, DEFAULT_ROUTING_GROUP),
            block_size: self.block_size,
        }
    }

    fn cache_hit_estimates_from_tiered_matches(
        &self,
        tiered_matches: &TieredMatchDetails,
    ) -> CacheHitEstimates {
        cache_hit_estimates_from_tiered_matches(
            &CacheHitWeights::from(&self.kv_router_config),
            self.block_size,
            tiered_matches,
        )
    }

    fn cache_hit_for_worker(
        &self,
        cache_hit_estimates: &CacheHitEstimates,
        worker: WorkerWithDpRank,
    ) -> WorkerCacheHitEstimate {
        cache_hit_for_worker(cache_hit_estimates, worker)
    }

    pub async fn record_routing_decision(
        &self,
        mut tokens_with_hashes: TokensWithHashes,
        worker: WorkerWithDpRank,
    ) -> Result<(), KvRouterError> {
        // This public compatibility path has no admitted attempt identity. LRU
        // mutations require acquire/release fencing, so leave them unchanged.
        if self.indexer.uses_approximate_lru() {
            return Ok(());
        }
        self.indexer
            .process_routing_decision_for_request(&mut tokens_with_hashes, worker)
            .await
    }

    /// Record an update that has no admitted request attempt. Capacity-bounded
    /// LRU requires acquire/release lifecycle fencing, so query-only callers
    /// intentionally leave it unchanged. TTL recording retains its existing behavior.
    #[doc(hidden)]
    pub async fn record_query_only_routing_decision(
        &self,
        tokens_with_hashes: TokensWithHashes,
        worker: WorkerWithDpRank,
    ) -> Result<(), KvRouterError> {
        if self.indexer.uses_approximate_lru() {
            return Ok(());
        }
        self.record_routing_decision(tokens_with_hashes, worker)
            .await
    }

    /// Install the detached lifecycle used by public request-ID admissions.
    /// Registration precedes the fallible routing update, and its temporary
    /// owner releases the exact booking if this future is cancelled.
    #[doc(hidden)]
    pub async fn enroll_public_request_attempt(
        &self,
        booking: AdmittedBooking,
        routing_decision: Option<TokensWithHashes>,
    ) -> Result<(), KvRouterError> {
        // Nothing awaits between taking the booking over and registering it.
        let (booking, demand) = booking.commit();
        let worker = booking.worker;
        let lru_registration = self.approximate_lru_rank_registration(worker);
        let approximate_lru = lru_registration.and_then(|registration| {
            self.indexer.begin_approximate_lru_request(
                worker,
                registration.incarnation,
                booking.attempt_id,
            )
        });
        let enrollment = self.request_leases.register_detached_with_demand(
            booking,
            approximate_lru.clone(),
            demand,
        );

        let Some(mut tokens_with_hashes) = routing_decision else {
            enrollment.commit();
            return Ok(());
        };
        if let Some(mut lease) = approximate_lru {
            let token_count = tokens_with_hashes.len();
            let local_hashes = tokens_with_hashes.get_or_compute_block_hashes().to_vec();
            let sequence_hashes = tokens_with_hashes.get_or_compute_seq_hashes().to_vec();
            let private_blocks = routing_host::prompt_private_blocks(
                token_count,
                local_hashes.len(),
                usize::try_from(self.block_size).unwrap_or(usize::MAX),
            );
            if let Err(error) = lease
                .acquire(
                    RoutingDecisionHashes {
                        local_hashes,
                        sequence_hashes,
                    },
                    private_blocks,
                )
                .await
            {
                enrollment.finish().await;
                return Err(error);
            }
            enrollment.commit();
            return Ok(());
        }
        if self.indexer.uses_approximate_lru() {
            enrollment.commit();
            return Ok(());
        }
        let result = self
            .record_routing_decision(tokens_with_hashes, worker)
            .await;
        match result {
            Ok(()) => {
                enrollment.commit();
                Ok(())
            }
            Err(error) => {
                enrollment.finish().await;
                Err(error)
            }
        }
    }

    pub(crate) async fn record_routing_decision_hashes(
        &self,
        hashes: RoutingDecisionHashes,
        worker: WorkerWithDpRank,
    ) -> Result<(), KvRouterError> {
        self.indexer
            .record_routing_decision_hashes(worker, hashes)
            .await
    }

    /// Give these tokens, find the worker with the best weighted cache hit.
    /// Returns the full match details for the selected worker.
    ///
    /// When `pinned_worker` is Some, scheduling and queueing are constrained to
    /// that exact worker/rank.
    ///
    /// When `allowed_worker_ids` is Some, only workers in that set are considered for selection.
    #[allow(clippy::too_many_arguments)]
    pub async fn find_best_match_details_with_policy_class(
        &self,
        context_id: Option<&str>,
        tokens: &[u32],
        block_mm_infos: Option<&[Option<BlockExtraInfo>]>,
        router_config_override: Option<&RouterConfigOverride>,
        update_states: bool,
        return_routing_hashes: bool,
        lora_name: Option<String>,
        cache_namespace: Option<String>,
        priority_jump: f64,
        strict_priority: u32,
        policy_class: Option<String>,
        session_context: Option<dynamo_router_protocol::session::SessionContext>,
        expected_output_tokens: Option<u32>,
        pinned_worker: Option<WorkerWithDpRank>,
        allowed_worker_ids: Option<HashSet<WorkerId>>,
        routing_constraints: RoutingConstraints,
    ) -> anyhow::Result<FindBestMatchOutcome> {
        let admitted = self
            .find_best_match_details_with_policy_class_admitted(
                context_id,
                tokens,
                block_mm_infos,
                router_config_override,
                update_states,
                return_routing_hashes,
                lora_name,
                cache_namespace,
                priority_jump,
                strict_priority,
                policy_class,
                session_context,
                expected_output_tokens,
                pinned_worker,
                allowed_worker_ids,
                routing_constraints,
            )
            .await?;
        if let Some(booking) = admitted.booking {
            self.enroll_public_request_attempt(booking, None).await?;
        }
        Ok(admitted.outcome)
    }

    /// Return the admitted routing wrapper without enrolling its booking handle
    /// in a detached lease. Internal bindings use this to attach optional LRU state
    /// before installing the one shared request lease.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub async fn find_best_match_details_with_policy_class_admitted(
        &self,
        context_id: Option<&str>,
        tokens: &[u32],
        block_mm_infos: Option<&[Option<BlockExtraInfo>]>,
        router_config_override: Option<&RouterConfigOverride>,
        update_states: bool,
        return_routing_hashes: bool,
        lora_name: Option<String>,
        cache_namespace: Option<String>,
        priority_jump: f64,
        strict_priority: u32,
        policy_class: Option<String>,
        session_context: Option<dynamo_router_protocol::session::SessionContext>,
        expected_output_tokens: Option<u32>,
        pinned_worker: Option<WorkerWithDpRank>,
        allowed_worker_ids: Option<HashSet<WorkerId>>,
        routing_constraints: RoutingConstraints,
    ) -> anyhow::Result<AdmittedFindBestMatchOutcome> {
        self.find_best_match_details_with_policy_class_inner(
            context_id,
            tokens,
            block_mm_infos,
            router_config_override,
            update_states,
            return_routing_hashes,
            lora_name,
            cache_namespace,
            priority_jump,
            strict_priority,
            policy_class,
            session_context,
            expected_output_tokens,
            None,
            pinned_worker,
            allowed_worker_ids,
            routing_constraints,
            FindBestMatchAdmission::WithAdmission,
            None,
            false,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn find_best_match_details_with_policy_class_inner(
        &self,
        context_id: Option<&str>,
        tokens: &[u32],
        block_mm_infos: Option<&[Option<BlockExtraInfo>]>,
        router_config_override: Option<&RouterConfigOverride>,
        update_states: bool,
        return_routing_hashes: bool,
        lora_name: Option<String>,
        cache_namespace: Option<String>,
        priority_jump: f64,
        strict_priority: u32,
        policy_class: Option<String>,
        session_context: Option<dynamo_router_protocol::session::SessionContext>,
        expected_output_tokens: Option<u32>,
        affinity_target: Option<dynamo_session_affinity::host::WorkerAffinityTarget>,
        pinned_worker: Option<WorkerWithDpRank>,
        allowed_worker_ids: Option<HashSet<WorkerId>>,
        routing_constraints: RoutingConstraints,
        admission: FindBestMatchAdmission,
        lora_policy: Option<dynamo_lora::policy::RequestPolicy>,
        needs_uncached_prefill: bool,
    ) -> anyhow::Result<AdmittedFindBestMatchOutcome> {
        let start = Instant::now();
        if update_states && context_id.is_none() {
            anyhow::bail!("context_id must be provided if update_states is true");
        }
        let is_admitted_routing = matches!(admission, FindBestMatchAdmission::WithAdmission);
        let session_index_context = if is_admitted_routing {
            self.session_prefix_index
                .as_ref()
                .and(session_context.as_ref())
                .map(|session| session.session_id().to_owned())
        } else {
            None
        };
        let core_admission = match admission {
            FindBestMatchAdmission::WithAdmission if update_states => SelectionAdmission::Lease {
                request_id: context_id.expect("validated above").to_string(),
            },
            FindBestMatchAdmission::WithAdmission => SelectionAdmission::Query {
                request_id: context_id.map(str::to_string),
            },
            FindBestMatchAdmission::WithoutAdmission => SelectionAdmission::Preview {
                request_id: context_id.map(str::to_string),
            },
        };
        let refresh = self.admission_policy.as_ref().and_then(|policy| {
            policy.eligibility_refresh(
                lora_policy.unwrap_or_else(|| dynamo_lora::policy::RequestPolicy::new(None)),
                lora_name.clone(),
                allowed_worker_ids.clone().map(Arc::new),
                pinned_worker.map(|worker| worker.worker_id),
                self.workers_with_configs.clone(),
            )
        });
        let SelectionRun {
            result: outcome,
            lookup,
        } = self
            .selection
            .run_selection_with_refresh(
                SelectionOperation {
                    key: self.selection.partition_key().clone(),
                    prompt: PromptView {
                        token_ids: Some(tokens),
                        mm_routing_info: None,
                        block_mm_infos,
                        block_hashes: None,
                        sequence_hashes: None,
                        isl_tokens: None,
                        lora_name: lora_name.as_deref(),
                        cache_namespace: cache_namespace.as_deref(),
                        lookahead_tokens: Some(self.lookahead_tokens),
                    },
                    router_config_override: router_config_override.cloned(),
                    expected_output_tokens,
                    priority_jump,
                    strict_priority,
                    policy_class,
                    session_context,
                    session: SessionBinding::None,
                    affinity_target,
                    pinned_worker,
                    allowed_worker_ids,
                    routing_constraints,
                    admission: core_admission,
                    track_active_blocks: self.kv_router_config.router_track_active_blocks,
                    return_routing_hashes: return_routing_hashes || session_index_context.is_some(),
                    // Hosted selections do not populate the public reservation replay cache.
                    replay_id: None,
                },
                !needs_uncached_prefill,
                refresh,
            )
            .await;
        if lookup.is_some_and(|lookup| lookup.shared_cache_error)
            && let Some(m) = metrics::RoutingOverheadMetrics::get()
        {
            m.inc_shared_cache_errors();
        }
        let selected = match outcome {
            Ok(SelectionOutcome::Selected(selected)) => selected,
            Ok(SelectionOutcome::QueueRejected { rejection }) => {
                return Ok(AdmittedFindBestMatchOutcome {
                    outcome: FindBestMatchOutcome::QueueRejected { rejection },
                    booking: None,
                    advisory_load: None,
                    backend_priority: None,
                    policy_class: None,
                });
            }
            Err(SelectionError::Scheduler(error)) => return Err(map_scheduler_error(error)),
            Err(SelectionError::Indexer(error)) => return Err(error.into()),
            // The partition has no schedulable worker: the scheduler's own answer.
            Err(SelectionError::NotReady(_)) => {
                return Err(map_scheduler_error(KvSchedulerError::NoEndpoints));
            }
            Err(error) => return Err(error.into()),
        };
        let Selected {
            mut response,
            advisory_load,
            isl_tokens,
            kv_hint,
            routing_hashes,
            shared_cache_hits,
            booking,
            backend_priority,
            policy_class,
            ..
        } = selected;
        if update_states && is_admitted_routing && booking.is_none() {
            anyhow::bail!("booked selection returned no booking handle");
        }
        // The wrapper owns demand even if an awaited indexing update is cancelled.
        let booking = booking.map(|handle| AdmittedBooking {
            handle,
            demand: self
                .admission_policy
                .as_ref()
                .zip(lora_name)
                .and_then(|(policy, name)| policy.begin_demand(name, lora_policy)),
        });
        // Publish the selection trace here, on the routing task and before any
        // awaited bookkeeping (the session prefix refresh below can be cancelled),
        // so every caller of this method (routing hosts, prefill reservations, the
        // Python binding) emits exactly one row.
        if let (Some(request_id), Some(trace)) = (context_id, response.selection_trace.take()) {
            dynamo_telemetry::request_trace::emit_router_selection(
                request_id,
                self.worker_type(),
                trace,
            );
        }
        // Indexing failures never affect routing.
        if let (Some(session_id), Some(block_hashes)) =
            (session_index_context.as_ref(), routing_hashes.as_deref())
            && let Some(mut residency_version) =
                self.indexer.session_residency_version(response.best_worker)
        {
            for attempt in 0..2 {
                match self
                    .indexer
                    .find_primary_match_details_ref(block_hashes)
                    .await
                {
                    Ok(match_details) => {
                        let Some(current_version) =
                            self.indexer.session_residency_version(response.best_worker)
                        else {
                            break;
                        };
                        if current_version != residency_version {
                            if attempt == 0 {
                                residency_version = current_version;
                                continue;
                            }
                            tracing::debug!(
                                worker = ?response.best_worker,
                                "skipping session prefix match during concurrent KV eviction"
                            );
                            break;
                        }

                        if let Some(matched_hash) = match_details
                            .last_matched_hashes
                            .get(&response.best_worker)
                            .copied()
                            && let Err(err) = self.indexer.enqueue_session_match(
                                session_id,
                                response.best_worker,
                                matched_hash,
                                residency_version,
                            )
                        {
                            tracing::warn!(%err, "failed to record session prefix match");
                        }
                        break;
                    }
                    Err(err) => {
                        tracing::warn!(%err, "failed to refresh session prefix match");
                        break;
                    }
                }
            }
        }

        let routing_hashes = if return_routing_hashes {
            routing_hashes.map(RoutingDecisionHashes::from_local_hashes)
        } else {
            None
        };
        let overlap_blocks = response.effective_overlap_blocks.round() as u32;

        // Routing metrics stay scoped to requests admitted by this call.
        if is_admitted_routing {
            let total_elapsed = start.elapsed();
            if let (Some(lookup), Some(m)) = (lookup, metrics::RoutingOverheadMetrics::get()) {
                let hash_elapsed = lookup.block_hashing;
                let seq_hash_elapsed = hash_elapsed + lookup.seq_hashing;
                let find_matches_elapsed = seq_hash_elapsed + lookup.lookups;
                m.observe(
                    hash_elapsed,
                    seq_hash_elapsed,
                    lookup.indexer,
                    lookup.shared_cache,
                    find_matches_elapsed,
                    total_elapsed,
                );
            }
            if let (Some(hits), Some(m)) = (shared_cache_hits, metrics::RouterRequestMetrics::get())
            {
                let num_blocks = isl_tokens / self.block_size as usize;
                if num_blocks > 0 {
                    m.shared_cache_hit_rate
                        .observe(hits.total_hits() as f64 / num_blocks as f64);
                }
                // What the scorer credits: the run past the worker's device, host and
                // disk prefix. A multi-rank worker's snapshot holds its deepest rank.
                let local_blocks = overlap_blocks.max(response.selected_worker_tiers.disk_blocks);
                m.shared_cache_beyond_blocks
                    .observe(hits.loadable_beyond(local_blocks) as f64);
            }
        }

        // Advisory selections carry no booking or hint and always a load
        // snapshot; admitted ones the reverse (`SelectionCore::select_or_reject`).
        debug_assert_eq!(
            advisory_load.is_some(),
            !is_admitted_routing,
            "advisory load is set exactly for without-admission selection"
        );
        Ok(AdmittedFindBestMatchOutcome {
            outcome: FindBestMatchOutcome::Routed {
                worker: response.best_worker,
                overlap_blocks,
                effective_overlap_blocks: response.effective_overlap_blocks,
                cached_tokens: response.cached_tokens,
                selected_raw_cached_tokens: response.selected_raw_cached_tokens,
                max_raw_cached_tokens: response.max_raw_cached_tokens,
                potential_decode_blocks: response.potential_decode_blocks as u64,
                routing_hashes,
                kv_hint,
            },
            booking,
            advisory_load,
            backend_priority,
            policy_class,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn add_request(
        &self,
        request_id: String,
        tokens: &[u32],
        block_mm_infos: Option<&[Option<BlockExtraInfo>]>,
        cached_tokens: usize,
        expected_output_tokens: Option<u32>,
        worker: WorkerWithDpRank,
        lora_name: Option<String>,
        cache_namespace: Option<String>,
        router_config_override: Option<&RouterConfigOverride>,
    ) {
        let isl_tokens = tokens.len();
        let hash_options = BlockHashOptions {
            block_mm_infos,
            lora_name: lora_name.as_deref(),
            cache_namespace: cache_namespace.as_deref(),
            lookahead_tokens: Some(self.lookahead_tokens),
        };

        let maybe_seq_hashes = self
            .kv_router_config
            .compute_seq_hashes_for_tracking_with_context(
                &self.tracking_hash,
                self.tracking_hash_scope(),
                tokens,
                router_config_override,
                hash_options,
                None,
            );
        let track_prefill_tokens = self
            .kv_router_config
            .track_prefill_tokens(router_config_override);
        let prefill_load_hint =
            self.prefill_load_hint_for(isl_tokens, cached_tokens, track_prefill_tokens);

        let admission = self
            .selection
            .scheduler()
            .add_request_admitted(SequenceRequest {
                request_id: request_id.clone(),
                token_sequence: maybe_seq_hashes,
                track_prefill_tokens,
                expected_output_tokens,
                prefill_load_hint,
                worker,
            })
            .await;
        let attempt_id = match admission {
            Ok(attempt_id) => attempt_id,
            Err(error) => {
                tracing::warn!(%request_id, %error, "Failed to add request");
                return;
            }
        };
        let demand = self
            .admission_policy
            .as_ref()
            .zip(lora_name)
            .and_then(|(policy, name)| policy.begin_demand(name, None));
        self.request_leases
            .register_detached_with_demand(
                SchedulerBookingDescriptor {
                    request_id,
                    worker,
                    attempt_id,
                },
                None,
                demand,
            )
            .commit();
    }

    pub async fn mark_prefill_completed(&self, request_id: &str) -> Result<(), SequenceError> {
        self.selection
            .scheduler()
            .mark_prefill_completed(request_id)
            .await?;
        self.request_leases.touch_request(request_id);
        Ok(())
    }

    pub async fn free(&self, request_id: &str) -> Result<(), SequenceError> {
        if self.request_leases.finish_request(request_id).await {
            return Ok(());
        }
        self.selection.scheduler().free(request_id).await
    }

    pub fn affinity_coordinator(
        &self,
        ttl: std::time::Duration,
        mode: crate::session_affinity::SessionAffinityMode,
    ) -> anyhow::Result<crate::session_affinity::AffinityCoordinator> {
        self.selection.affinity_coordinator(ttl, mode)
    }

    pub(crate) fn request_lease_manager(&self) -> &request_lease::RequestLeaseManager {
        &self.request_leases
    }

    pub(crate) async fn mark_prefill_completed_if_booking(
        &self,
        booking: &SchedulerBookingDescriptor,
    ) -> Result<(), KvSchedulerError> {
        self.selection
            .scheduler()
            .mark_prefill_completed_if_booking(booking)
            .await
            .map(|_| ())
    }

    /// Number of requests currently parked in the scheduler queue.
    pub fn pending_count(&self) -> usize {
        self.selection.scheduler().pending_count()
    }

    fn prefill_load_hint_for(
        &self,
        isl_tokens: usize,
        cached_tokens: usize,
        track_prefill_tokens: bool,
    ) -> Option<PrefillLoadHint> {
        if !track_prefill_tokens {
            return None;
        }

        let effective_isl = effective_prefill_tokens(isl_tokens, cached_tokens);
        if effective_isl == 0 {
            return None;
        }
        let prefix = isl_tokens - effective_isl;

        let expected_prefill_duration = match &self.prefill_load_estimator {
            Some(estimator) => match estimator.predict_prefill_duration(1, effective_isl, prefix) {
                Ok(expected_prefill_duration) => Some(expected_prefill_duration),
                Err(error) => {
                    tracing::warn!(
                        effective_isl,
                        prefix,
                        "failed to predict prefill duration for direct add_request path: {error}"
                    );
                    None
                }
            },
            None => None,
        };

        Some(PrefillLoadHint {
            initial_effective_prefill_tokens: effective_isl,
            expected_prefill_duration,
        })
    }

    /// Get the worker type for this router ("prefill" or "decode").
    /// Used for Prometheus metric labeling.
    pub fn worker_type(&self) -> &'static str {
        self.selection.worker_type()
    }

    /// Return the worker's unique global DP rank when it owns exactly one rank.
    pub fn unique_dp_rank_for_worker(&self, worker_id: WorkerId) -> Option<u32> {
        let configs = self.workers_with_configs.borrow();
        let config = configs.get(&worker_id)?;
        (config.data_parallel_size == 1).then_some(config.data_parallel_start_rank)
    }

    pub(crate) async fn update_output_if_booking(
        &self,
        booking: &SchedulerBookingDescriptor,
        num_blocks: usize,
        decay_fraction: Option<f64>,
        progress: Option<dynamo_slot_tracker::host::DecodeProgressUpdate>,
    ) -> Result<(), KvSchedulerError> {
        self.selection
            .scheduler()
            .update_output_if_booking(booking, num_blocks, decay_fraction, progress)
            .await
    }

    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    /// Compute the overlap blocks for a given token sequence and worker.
    /// This queries the indexer to find the effective weighted cache hit.
    pub async fn get_overlap_blocks(
        &self,
        tokens: &[u32],
        block_mm_infos: Option<&[Option<BlockExtraInfo>]>,
        worker: WorkerWithDpRank,
        lora_name: Option<&str>,
        cache_namespace: Option<&str>,
    ) -> Result<u32, KvRouterError> {
        Ok(self
            .get_cache_hit_estimate(tokens, block_mm_infos, worker, lora_name, cache_namespace)
            .await?
            .rounded_overlap_blocks())
    }

    /// Tiered matches for a prompt of `prompt_tokens`, with the limit worker
    /// selection applies: an engine reuses nothing past the block before its
    /// final prompt token.
    async fn find_matches_by_tier_for_prompt(
        &self,
        block_hashes: Vec<dynamo_kv_hashing::LocalBlockHash>,
        prompt_tokens: usize,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        self.indexer
            .find_matches_by_tier_with_limit(
                block_hashes,
                LowerTierQueryOptions::default(),
                Some(max_reusable_blocks(prompt_tokens, self.block_size)),
            )
            .await
    }

    pub(crate) async fn get_cache_hit_estimate(
        &self,
        tokens: &[u32],
        block_mm_infos: Option<&[Option<BlockExtraInfo>]>,
        worker: WorkerWithDpRank,
        lora_name: Option<&str>,
        cache_namespace: Option<&str>,
    ) -> Result<WorkerCacheHitEstimate, KvRouterError> {
        let block_hashes = compute_block_hash_for_seq(
            tokens,
            self.block_size,
            BlockHashOptions {
                block_mm_infos,
                lora_name,
                cache_namespace,
                lookahead_tokens: Some(self.lookahead_tokens),
            },
        );
        let tiered_matches = self
            .find_matches_by_tier_for_prompt(block_hashes, tokens.len())
            .await?;
        let cache_hit_estimates = self.cache_hit_estimates_from_tiered_matches(&tiered_matches);
        Ok(self.cache_hit_for_worker(&cache_hit_estimates, worker))
    }

    /// Get potential prefill and decode loads for all workers
    pub async fn get_potential_loads(
        &self,
        tokens: &[u32],
        router_config_override: Option<&RouterConfigOverride>,
        block_mm_infos: Option<&[Option<BlockExtraInfo>]>,
        lora_name: Option<&str>,
        cache_namespace: Option<&str>,
    ) -> Result<Vec<PotentialLoad>> {
        let isl_tokens = tokens.len();
        let hash_options = BlockHashOptions {
            block_mm_infos,
            lora_name,
            cache_namespace,
            lookahead_tokens: Some(self.lookahead_tokens),
        };
        let block_hashes = compute_block_hash_for_seq(tokens, self.block_size, hash_options);

        let maybe_seq_hashes = self
            .kv_router_config
            .compute_seq_hashes_for_tracking_with_context(
                &self.tracking_hash,
                self.tracking_hash_scope(),
                tokens,
                router_config_override,
                hash_options,
                Some(&block_hashes),
            );
        let track_prefill_tokens = self
            .kv_router_config
            .track_prefill_tokens(router_config_override);
        let tiered_matches = self
            .find_matches_by_tier_for_prompt(block_hashes, tokens.len())
            .await?;
        let cache_hit_estimates = self.cache_hit_estimates_from_tiered_matches(&tiered_matches);

        Ok(self.selection.scheduler().get_potential_loads(
            maybe_seq_hashes,
            isl_tokens,
            cache_hit_estimates.cached_tokens,
            track_prefill_tokens,
        ))
    }

    /// Return per-worker KV overlap by storage tier.
    ///
    /// Device, host-pinned, and disk values are keyed by `(worker_id, dp_rank)`.
    /// Shared-cache hits are global to the request, so each worker row reports
    /// only the shared blocks that rank can load past its local prefix. LoRA
    /// requests skip the shared cache, as worker selection does.
    pub async fn get_overlap_scores(
        &self,
        tokens: &[u32],
        block_mm_infos: Option<&[Option<BlockExtraInfo>]>,
        lora_name: Option<&str>,
        cache_namespace: Option<&str>,
        include_shared: bool,
    ) -> Result<OverlapScoresResponse, KvRouterError> {
        let hash_options = BlockHashOptions {
            block_mm_infos,
            lora_name,
            cache_namespace,
            lookahead_tokens: Some(self.lookahead_tokens),
        };
        let block_hashes = compute_block_hash_for_seq(tokens, self.block_size, hash_options);
        let num_blocks = block_hashes.len();

        let tiered_matches = self
            .find_matches_by_tier_for_prompt(block_hashes, tokens.len())
            .await?;

        let (shared_hits, shared_error) = if include_shared && lora_name.is_none_or(str::is_empty) {
            if let Some(shared_cache) = self.shared_cache.as_ref() {
                match shared_cache
                    .check_blocks(tokens, self.block_size, cache_namespace)
                    .await
                {
                    Ok(hits) => (Some(hits), None),
                    Err(err) => {
                        tracing::warn!(error = %err, "Shared cache overlap query failed");
                        (None, Some(err.to_string()))
                    }
                }
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let shared_enabled = include_shared && self.shared_cache.is_some();
        let expected_workers = {
            let configs = self.workers_with_configs.borrow();
            configs
                .iter()
                .flat_map(|(&worker_id, config)| {
                    let start = config.data_parallel_start_rank();
                    let end = start.saturating_add(config.data_parallel_size());
                    (start..end).map(move |dp_rank| WorkerWithDpRank::new(worker_id, dp_rank))
                })
                .collect::<Vec<_>>()
        };
        Ok(OverlapAnalysis::new(
            &CacheHitWeights::from(&self.kv_router_config),
            self.block_size,
            &tiered_matches,
        )
        .scores_response(
            num_blocks,
            expected_workers,
            shared_enabled,
            shared_hits.as_ref(),
            shared_error,
        ))
    }

    /// Dump all events from the indexer
    pub async fn dump_events(&self) -> Result<Vec<RouterEvent>, KvRouterError> {
        self.indexer.dump_events().await
    }
}

impl Drop for KvRouter {
    fn drop(&mut self) {
        tracing::info!("Dropping KvRouter - cancelling background tasks");
        self.cancellation_token.cancel();
    }
}

#[cfg(test)]
mod tests;
