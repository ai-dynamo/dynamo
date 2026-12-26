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

const PRESENT_WORKER_CONFIG_CATCHUP_TIMEOUT: std::time::Duration =
    std::time::Duration::from_secs(30);

async fn wait_for_present_worker_configs(
    client: &Client,
    workers_with_configs: &RuntimeConfigWatch,
    cancellation_token: &CancellationToken,
) -> Result<()> {
    wait_for_present_worker_configs_with_timeout(
        client.instance_avail_watcher(),
        workers_with_configs.clone(),
        cancellation_token,
        PRESENT_WORKER_CONFIG_CATCHUP_TIMEOUT,
    )
    .await
}

async fn wait_for_present_worker_configs_with_timeout(
    mut avail_watch: tokio::sync::watch::Receiver<Vec<u64>>,
    mut config_watch: RuntimeConfigWatch,
    cancellation_token: &CancellationToken,
    timeout: std::time::Duration,
) -> Result<()> {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let (all_present, present_count, config_count) = {
            let present = avail_watch.borrow_and_update();
            let configs = config_watch.borrow_and_update();
            (
                present.iter().all(|id| configs.contains_key(id)),
                present.len(),
                configs.len(),
            )
        };
        if all_present {
            return Ok(());
        }
        tokio::select! {
            biased;
            _ = cancellation_token.cancelled() => {
                anyhow::bail!("cancelled while waiting for present worker runtime configs");
            }
            changed = avail_watch.changed() => {
                if changed.is_err() {
                    anyhow::bail!(
                        "instance watcher closed before present worker runtime configs appeared"
                    );
                }
            }
            changed = config_watch.changed() => {
                changed.map_err(|_| {
                    anyhow::anyhow!(
                        "runtime config watch closed before present worker runtime configs appeared"
                    )
                })?;
            }
            _ = tokio::time::sleep_until(deadline) => {
                tracing::warn!(
                    present = present_count,
                    configs = config_count,
                    "Timed out waiting for runtime configs of present workers; continuing startup recovery"
                );
                return Ok(());
            }
        }
    }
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
        Self::new_with_worker_role_and_scheduler_load_and_initial_workers(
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
            admission_policy,
            scheduler_load,
            parent_token,
            has_direct_kv_events,
            false,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn new_with_worker_role_and_scheduler_load_and_initial_workers(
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
        min_initial_workers_satisfied: bool,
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
        let recovery_waits_for_admitted_configs = !has_direct_kv_events
            && index_inputs.reads_kv_index()
            && kv_event_source_requirement.should_subscribe()
            && kv_router_config.wait_for_recovery;
        let wait_for_initial_workers = || async {
            if min_initial_workers > 0 && !kv_router_config.skip_initial_worker_wait {
                if min_initial_workers_satisfied {
                    // When local KV recovery runs, StartupRecovery tracks admitted workers
                    // with missing runtime configs inside its single 570-second recovery budget.
                    if !recovery_waits_for_admitted_configs {
                        wait_for_present_worker_configs(
                            &client,
                            &workers_with_configs,
                            &cancellation_token,
                        )
                        .await?;
                    }
                } else {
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
            }
            Ok::<_, anyhow::Error>(())
        };
        if kv_router_config.wait_for_recovery {
            wait_for_initial_workers().await?;
        }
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
                runtime_configs: Some(workers_with_configs.clone()),
                admitted_workers: Some(client.instance_avail_watcher()),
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

        if !kv_router_config.wait_for_recovery {
            wait_for_initial_workers().await?;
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
mod tests {
    use super::*;
    use dynamo_kv_hashing::routing::compute_seq_hash_for_block;
    use dynamo_kv_router::plugins::worker_selection::{
        WorkerCandidate, WorkerCapacity, WorkerFilter, WorkerInputView, WorkerPicker,
        WorkerSelectionPolicyError, WorkerSelectionRequest,
    };
    use std::collections::{HashMap, HashSet};

    use async_trait::async_trait;
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
    use tokio::sync::watch;

    use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;

    #[test]
    fn all_filtered_workers_map_to_unavailable() {
        let error = map_scheduler_error(KvSchedulerError::AllEligibleWorkersFiltered);
        let dynamo_error = error
            .downcast_ref::<DynamoError>()
            .expect("filtered workers should produce a DynamoError");

        assert_eq!(dynamo_error.error_type(), ErrorType::Unavailable);

        let error = map_scheduler_error(KvSchedulerError::NoEndpoints);
        let dynamo_error = dynamo_error::http::find_canonical_error_in_chain(error.as_ref())
            .expect("no eligible worker should produce a DynamoError");
        assert_eq!(dynamo_error.error_type(), ErrorType::Unavailable);
        assert_eq!(
            dynamo_error.message(),
            "no endpoints available to route work"
        );
        assert!(matches!(
            dynamo_error::http::http_action_for_error(dynamo_error),
            dynamo_error::http::ClientErrorAction::Respond { status, .. } if status.as_u16() == 503
        ));

        let error = map_scheduler_error(KvSchedulerError::AllEligibleWorkersOverloaded);
        let dynamo_error = error
            .downcast_ref::<DynamoError>()
            .expect("overloaded workers should produce a DynamoError");

        assert_eq!(dynamo_error.error_type(), ErrorType::ResourceExhausted);
    }

    #[test]
    fn unknown_policy_class_maps_to_invalid_argument() {
        let error =
            map_scheduler_error(KvSchedulerError::UnknownPolicyClass("missing".to_string()));
        let dynamo_error = error
            .downcast_ref::<DynamoError>()
            .expect("an unknown policy class should produce a DynamoError");

        assert_eq!(dynamo_error.error_type(), ErrorType::InvalidArgument);
        assert_eq!(dynamo_error.message(), "unknown policy class \"missing\"");
        assert_eq!(dynamo_error.reason().as_str(), "request.invalid_argument");
        // The refusal context displays as the error and leaves it the one hosts classify.
        assert!(error.downcast_ref::<UnknownPolicyClassRefusal>().is_some());
        assert_eq!(error.to_string(), dynamo_error.to_string());
        assert_eq!(
            dynamo_error::http::find_canonical_error_in_chain(error.as_ref()),
            Some(dynamo_error)
        );
    }

    #[test]
    fn queue_deadline_keeps_its_reason_through_serialization() {
        let error = map_scheduler_error(KvSchedulerError::DeadlineExceeded);
        let error = error.downcast_ref::<DynamoError>().unwrap();
        let decoded: DynamoError =
            serde_json::from_value(serde_json::to_value(error).unwrap()).unwrap();
        assert_eq!(decoded.class(), ErrorType::DeadlineExceeded);
        assert_eq!(decoded.reason().as_str(), "router.queue_deadline_exceeded");
        assert!(dynamo_error::request_deadline_exceeded(&decoded));
    }

    #[test]
    fn worker_selection_receives_complete_session_context() {
        use dynamo_frontend_protocols::worker::preprocessor::{AgentContext, InputTrigger};
        use dynamo_router_protocol::session::WorkerSelectionInputTrigger;

        let context = AgentContext {
            session_id: "child-session".into(),
            parent_session_id: Some("root-session".into()),
            session_final: Some(true),
            agent_headers: std::collections::BTreeMap::from([(
                "x-claude-code-compaction".into(),
                vec!["future-trigger".into()],
            )])
            .into(),
            input_trigger: Some(InputTrigger::ToolResult),
        };

        let selection_context = to_worker_selection_session_context(&context);

        assert_eq!(selection_context.session_id(), "child-session");
        assert_eq!(selection_context.parent_session_id(), Some("root-session"));
        assert_eq!(selection_context.session_final(), Some(true));
        assert_eq!(
            selection_context.agent_headers(),
            context.agent_headers.as_ref()
        );
        assert_eq!(
            selection_context.input_trigger(),
            Some(WorkerSelectionInputTrigger::ToolResult)
        );
    }

    #[test]
    fn keyed_tracking_requires_nonempty_model_name() {
        assert!(resolve_tracking_model_name(TrackingHashAlgorithm::KeyedXxh3V1, None).is_err());
        assert!(resolve_tracking_model_name(TrackingHashAlgorithm::KeyedXxh3V1, Some("")).is_err());
        assert_eq!(
            resolve_tracking_model_name(TrackingHashAlgorithm::KeyedXxh3V1, Some("model-a"))
                .unwrap(),
            "model-a"
        );
    }

    #[test]
    fn public_tracking_preserves_optional_model_name() {
        assert_eq!(
            resolve_tracking_model_name(TrackingHashAlgorithm::PublicXxh3V1, None).unwrap(),
            ""
        );
        assert_eq!(
            resolve_tracking_model_name(TrackingHashAlgorithm::PublicXxh3V1, Some("")).unwrap(),
            ""
        );
    }

    #[test]
    fn kv_event_source_requirement_matrix() {
        for role in [
            None,
            Some(WorkerType::Aggregated),
            Some(WorkerType::Prefill),
            Some(WorkerType::Decode),
            Some(WorkerType::Encode),
        ] {
            for inputs in [
                WorkerInputs::LOAD,
                WorkerInputs::CACHE | WorkerInputs::LOAD,
                WorkerInputs::KV_COPY | WorkerInputs::LOAD,
            ] {
                for overlap_score_credit in [0.0, 1.0, 2.0] {
                    for use_kv_events in [false, true] {
                        for use_remote_indexer in [false, true] {
                            for conditional_disagg_enabled in [false, true] {
                                let config = KvRouterConfig {
                                    overlap_score_credit,
                                    use_kv_events,
                                    use_remote_indexer,
                                    conditional_disagg_enabled,
                                    ..Default::default()
                                };
                                let reads_index = inputs.contains(WorkerInputs::CACHE)
                                    || inputs.contains(WorkerInputs::KV_COPY);
                                let expected =
                                    if !reads_index || !use_kv_events || use_remote_indexer {
                                        KvEventSourceRequirement::NotRequired
                                    } else if role.is_none() {
                                        KvEventSourceRequirement::Unknown
                                    } else if role == Some(WorkerType::Decode)
                                        && conditional_disagg_enabled
                                    {
                                        KvEventSourceRequirement::ConditionalDisaggDecodeCache
                                    } else {
                                        KvEventSourceRequirement::CacheAwareRouting
                                    };
                                let actual =
                                    KvEventSourceRequirement::derive(role, &config, inputs);
                                assert_eq!(actual, expected);
                                assert_eq!(
                                    actual.should_subscribe(),
                                    reads_index && use_kv_events && !use_remote_indexer,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    struct FakeSharedCache {
        hits: Option<dynamo_worker_selection::host::SharedCacheHits>,
        should_error: bool,
    }

    #[async_trait]
    impl SharedKvCache for FakeSharedCache {
        async fn check_blocks(
            &self,
            _tokens: &[u32],
            _block_size: u32,
            _cache_namespace: Option<&str>,
        ) -> Result<dynamo_worker_selection::host::SharedCacheHits, KvRouterError> {
            if self.should_error {
                Err(KvRouterError::IndexerOffline)
            } else {
                Ok(self.hits.clone().unwrap_or_default())
            }
        }
    }

    /// Picks a fixed worker after checking the shared-cache hits the router
    /// projected into the candidate table.
    struct FixedPicker {
        expected_shared_blocks: Option<u32>,
        worker: WorkerWithDpRank,
    }

    impl WorkerPicker for FixedPicker {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::CACHE | WorkerInputs::LOAD
        }

        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            let row = input
                .candidates()
                .iter()
                .position(|candidate| candidate.worker() == self.worker)
                .ok_or_else(|| WorkerSelectionPolicyError::failed("fixed worker not eligible"))?;
            let cache = input.cache().unwrap().get(row).unwrap();
            let shared = cache
                .shared_hits()
                .map(|hits| hits.hits_beyond(cache.device_overlap_blocks().round().max(0.0) as u32))
                .filter(|blocks| *blocks > 0);
            assert_eq!(shared, self.expected_shared_blocks);
            Ok(row)
        }
    }

    struct RejectAll;

    impl WorkerFilter for RejectAll {
        fn keep(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            _candidate: WorkerCandidate<'_>,
        ) -> Result<bool, WorkerSelectionPolicyError> {
            Ok(false)
        }
    }

    struct LoadOnlyPicker;

    impl WorkerPicker for LoadOnlyPicker {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::LOAD
        }

        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            _input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            unreachable!("capability construction test does not select a worker")
        }
    }

    struct DeclaredInputsPicker(WorkerInputs);

    impl WorkerPicker for DeclaredInputsPicker {
        fn required_worker_inputs(&self) -> WorkerInputs {
            self.0
        }

        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            _input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            unreachable!("capability construction test does not select a worker")
        }
    }

    fn fixed_policy(
        expected_shared_blocks: Option<u32>,
        worker: WorkerWithDpRank,
    ) -> SelectionPolicySource {
        SelectionPolicySource::Factory(Arc::new(move |_context| {
            WorkerSelectionPolicy::new(
                "decode",
                Vec::new(),
                Box::new(FixedPicker {
                    expected_shared_blocks,
                    worker,
                }),
            )
        }))
    }

    fn picker_policy(
        picker: impl Fn() -> Box<dyn WorkerPicker> + Send + Sync + 'static,
    ) -> SelectionPolicySource {
        SelectionPolicySource::Factory(Arc::new(move |_context| {
            WorkerSelectionPolicy::new("decode", Vec::new(), picker())
        }))
    }

    async fn make_test_component(name: &str) -> dynamo_runtime::component::Component {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let namespace = drt.namespace(format!("test-ns-{name}")).unwrap();
        namespace
            .component(format!("test-component-{name}"))
            .unwrap()
    }

    async fn make_router_without_membership(worker_role: Option<WorkerType>) -> Result<KvRouter> {
        make_router(
            "role-aware-subscription",
            HashMap::from([(7, ModelRuntimeConfig::default())]),
            16,
            picker_policy(|| Box::new(LoadOnlyPicker)),
            None,
            worker_role,
            "decode",
            KvRouterConfig {
                skip_initial_worker_wait: true,
                router_event_threads: 1,
                ..Default::default()
            },
        )
        .await
    }

    #[tokio::test]
    async fn classifier_context_tracks_capacity_and_registered_ranks() {
        let mut router = make_router_without_membership(Some(WorkerType::Decode))
            .await
            .unwrap();
        let (tx, workers) = watch::channel(HashMap::from([
            (
                7,
                ModelRuntimeConfig {
                    total_kv_blocks: Some(100),
                    max_num_batched_tokens: Some(8192),
                    data_parallel_start_rank: 2,
                    data_parallel_size: 2,
                    ..Default::default()
                },
            ),
            (8, ModelRuntimeConfig::default()),
        ]));
        router.workers_with_configs = workers;
        let context = router.request_classifier_context();
        assert_eq!(context.block_size(), 16);
        let mut snapshot = context.workers();
        snapshot.sort_by_key(WorkerInfo::worker);
        let advertised = WorkerCapacity::new(Some(8192), Some(100));
        assert_eq!(
            snapshot,
            vec![
                WorkerInfo::new(WorkerWithDpRank::new(7, 2), advertised),
                WorkerInfo::new(WorkerWithDpRank::new(7, 3), advertised),
                WorkerInfo::new(WorkerWithDpRank::new(8, 0), WorkerCapacity::default()),
            ]
        );
        tx.send(HashMap::from([(
            8,
            ModelRuntimeConfig {
                total_kv_blocks: Some(200),
                ..Default::default()
            },
        )]))
        .unwrap();
        assert_eq!(
            context.workers(),
            vec![WorkerInfo::new(
                WorkerWithDpRank::new(8, 0),
                WorkerCapacity::new(None, Some(200)),
            )]
        );
        tx.send(HashMap::new()).unwrap();
        assert!(context.workers().is_empty());
    }

    #[tokio::test]
    async fn cache_inputs_control_indexer_and_subscription() {
        for role in [None, Some(WorkerType::Aggregated), Some(WorkerType::Decode)] {
            for use_kv_events in [false, true] {
                for overlap_score_credit in [0.0, 1.0] {
                    for wants_cache in [false, true] {
                        let policy = if wants_cache {
                            fixed_policy(None, WorkerWithDpRank::from_worker_id(7))
                        } else {
                            picker_policy(|| Box::new(LoadOnlyPicker))
                        };
                        let result = make_router(
                            "cache-input-gate",
                            HashMap::from([(7, ModelRuntimeConfig::default())]),
                            16,
                            policy,
                            None,
                            role,
                            "decode",
                            KvRouterConfig {
                                use_kv_events,
                                overlap_score_credit,
                                conditional_disagg_enabled: true,
                                skip_initial_worker_wait: true,
                                router_event_threads: 1,
                                ..Default::default()
                            },
                        )
                        .await;
                        if wants_cache && use_kv_events {
                            // No membership watch was provided: reaching subscription setup is
                            // required even for zero scoring credit and decode/unknown roles.
                            let error =
                                result.err().expect("CACHE needs a source membership watch");
                            assert!(
                                error
                                    .to_string()
                                    .contains("KV source membership watch is required")
                            );
                        } else {
                            let router = result.unwrap();
                            assert_eq!(matches!(router.indexer, Indexer::None), !wants_cache);
                            assert!(
                                !router
                                    .ingress
                                    .as_ref()
                                    .is_some_and(|ingress| ingress.has_subscription())
                            );
                            router.cancellation_token.cancel();
                        }
                    }
                }
            }
        }
    }

    /// A worker advertising what `RecurrentKvLayout.runtime_metadata()` in
    /// `components/src/dynamo/vllm/cache_info.py` publishes. The worker's unit
    /// tests pin the same JSON, and the Python binding parses it the same way.
    fn vllm_hybrid_worker(dp_size: u32) -> ModelRuntimeConfig {
        let layout: serde_json::Value =
            serde_json::from_str(r#"{"recurrent_groups": [0, 1]}"#).unwrap();
        let mut config = ModelRuntimeConfig {
            data_parallel_size: dp_size,
            ..Default::default()
        };
        config
            .set_engine_specific("kv_cache_group_layout_v1", layout)
            .unwrap();
        config
    }

    /// One reconciler pass with nothing declared before it, and applied: a
    /// declaration is queued on the worker's checkpoint lane, and a dump
    /// waits for the lanes.
    async fn reconcile_recurrent_layouts(
        indexer: &Indexer,
        workers: &HashMap<WorkerId, ModelRuntimeConfig>,
    ) {
        for worker in recurrent_rank_changes(workers, &mut HashMap::new()).undeclared {
            indexer.declare_recurrent_layout(worker);
        }
        indexer
            .dump_events()
            .await
            .expect("the dump waits for the checkpoint lanes");
    }

    /// A pass declares what earlier passes did not and names the ranks that
    /// are gone, and a worker that left and returned is declared again.
    #[test]
    fn a_reconciler_pass_declares_what_is_new_and_names_what_left() {
        let mut seen = RecurrentRanksSeen::new();
        let mut workers = HashMap::from([
            (7, vllm_hybrid_worker(2)),
            (8, ModelRuntimeConfig::default()),
        ]);
        // (undeclared, departed)
        let mut pass = |workers: &HashMap<WorkerId, ModelRuntimeConfig>| {
            let mut changes = recurrent_rank_changes(workers, &mut seen);
            changes.undeclared.sort();
            changes.departed.sort();
            (changes.undeclared, changes.departed)
        };
        let ranks = |worker_id, ranks: std::ops::Range<u32>| -> Vec<WorkerWithDpRank> {
            ranks
                .map(|rank| WorkerWithDpRank::new(worker_id, rank))
                .collect()
        };
        assert_eq!(pass(&workers), (ranks(7, 0..2), vec![]));
        assert_eq!(pass(&workers), (vec![], vec![]));

        workers.insert(9, vllm_hybrid_worker(1));
        assert_eq!(pass(&workers), (ranks(9, 0..1), vec![]));

        // A worker that left: its ranks are gone, once.
        workers.remove(&7);
        assert_eq!(pass(&workers), (vec![], ranks(7, 0..2)));
        assert_eq!(pass(&workers), (vec![], vec![]));
        workers.insert(7, vllm_hybrid_worker(2));
        assert_eq!(pass(&workers), (ranks(7, 0..2), vec![]));

        // A worker with fewer ranks: the one it dropped is gone.
        workers.insert(7, vllm_hybrid_worker(1));
        assert_eq!(pass(&workers), (ranks(7, 0..1), ranks(7, 1..2)));

        // A worker that comes back with other ranks and no recurrent group:
        // the rank it declared is gone.
        let dense = ModelRuntimeConfig {
            data_parallel_size: 3,
            ..Default::default()
        };
        workers.insert(7, dense);
        assert_eq!(pass(&workers), (vec![], ranks(7, 0..1)));
        assert_eq!(pass(&workers), (vec![], vec![]));

        // A dense worker that leaves was never declared.
        workers.remove(&8);
        assert_eq!(pass(&workers), (vec![], vec![]));
    }

    /// A dense worker is remembered, so a later pass does not read its
    /// layout again; it is forgotten when it leaves.
    #[test]
    fn a_reconciler_pass_reads_a_dense_worker_s_layout_once() {
        let mut seen = RecurrentRanksSeen::new();
        let mut workers = HashMap::from([(8, ModelRuntimeConfig::default())]);
        let changes = recurrent_rank_changes(&workers, &mut seen);
        assert!(changes.undeclared.is_empty() && changes.departed.is_empty());
        assert_eq!(seen.get(&8), Some(&None));

        // Under the same worker id the layout is not read a second time.
        workers.insert(8, vllm_hybrid_worker(1));
        let changes = recurrent_rank_changes(&workers, &mut seen);
        assert!(changes.undeclared.is_empty() && changes.departed.is_empty());

        workers.remove(&8);
        workers.insert(9, ModelRuntimeConfig::default());
        let changes = recurrent_rank_changes(&workers, &mut seen);
        assert!(changes.undeclared.is_empty() && changes.departed.is_empty());
        assert!(!seen.contains_key(&8));

        workers.insert(8, vllm_hybrid_worker(1));
        let changes = recurrent_rank_changes(&workers, &mut seen);
        assert_eq!(changes.undeclared, vec![WorkerWithDpRank::new(8, 0)]);
        assert!(changes.departed.is_empty());
    }

    /// The reconciler retires a departed rank on a remote primary's layout
    /// table, which no worker removal reaches.
    #[tokio::test]
    async fn the_reconciler_retires_a_departed_rank_on_a_remote_primary() {
        use dynamo_kv_hashing::LocalBlockHash;
        use dynamo_kv_indexer::host::{RemotePrimary, TieredMatchDetails};

        /// The reconciler asks the primary nothing.
        struct IdlePrimary;
        #[async_trait]
        impl RemotePrimary for IdlePrimary {
            async fn find_matches_by_tier(
                &self,
                _: Vec<LocalBlockHash>,
                _: bool,
            ) -> anyhow::Result<TieredMatchDetails> {
                Ok(TieredMatchDetails::default())
            }
            async fn record_routing_decision(
                &self,
                _: WorkerWithDpRank,
                _: RoutingDecisionHashes,
            ) -> anyhow::Result<()> {
                Ok(())
            }
            fn use_kv_events(&self) -> bool {
                true
            }
        }

        async fn until(what: &str, holds: impl Fn() -> bool) {
            tokio::time::timeout(std::time::Duration::from_secs(2), async {
                while !holds() {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("{what}"));
        }

        let stays = WorkerWithDpRank::new(7, 0);
        let leaves = WorkerWithDpRank::new(9, 0);
        let (sender, workers) = watch::channel(HashMap::from([
            (7, vllm_hybrid_worker(1)),
            (9, vllm_hybrid_worker(1)),
        ]));
        let layouts = Arc::new(dynamo_kv_indexer::KvCacheGroupResidency::new());
        let cancellation = CancellationToken::new();
        start_recurrent_layout_reconciler(
            Indexer::Remote {
                recurrent_layouts: layouts.clone(),
                primary: Arc::new(IdlePrimary),
                approx: None,
                primary_records_routing_decisions: false,
            },
            workers,
            cancellation.clone(),
        );
        until("the first pass declares both workers", || {
            layouts.is_hybrid(stays) && layouts.is_hybrid(leaves)
        })
        .await;

        sender.send_modify(|workers| {
            workers.remove(&leaves.worker_id);
        });
        until("the departed worker stops being hybrid", || {
            !layouts.is_hybrid(leaves)
        })
        .await;
        assert!(layouts.is_hybrid(stays));
        cancellation.cancel();
    }

    fn is_hybrid(indexer: &Indexer, worker: WorkerWithDpRank) -> bool {
        match indexer {
            Indexer::Single { lower_tier, .. } | Indexer::Concurrent { lower_tier, .. } => {
                lower_tier.group_residency().is_hybrid(worker)
            }
            _ => false,
        }
    }

    #[tokio::test]
    async fn advertised_recurrent_layout_declares_every_rank_of_the_worker_hybrid() {
        let indexer = dynamo_kv_indexer::create_indexer(16, 1);
        let workers = HashMap::from([
            (7, vllm_hybrid_worker(2)),
            (8, ModelRuntimeConfig::default()),
        ]);
        reconcile_recurrent_layouts(&indexer, &workers).await;
        for rank in 0..2 {
            assert!(is_hybrid(&indexer, WorkerWithDpRank::new(7, rank)));
        }
        assert!(!is_hybrid(&indexer, WorkerWithDpRank::new(8, 0)));
    }

    #[tokio::test]
    async fn approximate_router_leaves_an_advertised_hybrid_worker_dense() {
        let worker = WorkerWithDpRank::from_worker_id(7);
        let workers = HashMap::from([(7, vllm_hybrid_worker(1))]);
        let router = make_router(
            "recurrent-layout-approximate",
            workers.clone(),
            16,
            fixed_policy(None, worker),
            None,
            Some(WorkerType::Decode),
            "decode",
            KvRouterConfig {
                use_kv_events: false,
                skip_initial_worker_wait: true,
                router_event_threads: 1,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        // Time for a reconciler's first pass, had one been started. No
        // checkpoint event can arrive here, so a hybrid worker would lose the
        // credit of every prefix the router records for it.
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
        assert!(!is_hybrid(&router.indexer, worker));
        // The declaration would have applied to this index.
        reconcile_recurrent_layouts(&router.indexer, &workers).await;
        assert!(is_hybrid(&router.indexer, worker));
        router.cancellation_token.cancel();
    }

    #[tokio::test]
    async fn builtin_load_only_modes_skip_indexing_and_subscriptions() {
        for role in [WorkerType::Aggregated, WorkerType::Decode] {
            let router = make_router(
                "builtin-load-only",
                HashMap::from([(7, ModelRuntimeConfig::default())]),
                2,
                SelectionPolicySource::Registry,
                None,
                Some(role),
                role.default_selector_label(),
                KvRouterConfig {
                    overlap_score_credit: if role == WorkerType::Decode { 1.0 } else { 0.0 },
                    use_kv_events: role == WorkerType::Decode,
                    router_assume_kv_reuse: false,
                    skip_initial_worker_wait: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
            assert!(
                !router
                    .required_worker_inputs()
                    .contains(WorkerInputs::CACHE)
            );
            assert!(matches!(router.indexer, Indexer::None));
            assert!(
                !router
                    .ingress
                    .as_ref()
                    .is_some_and(|ingress| ingress.has_subscription())
            );
            let tokens = vec![11, 12, 13, 14];
            for _ in 0..2 {
                router
                    .record_routing_decision(
                        TokensWithHashes::new(tokens.clone(), 2),
                        WorkerWithDpRank::from_worker_id(7),
                    )
                    .await
                    .unwrap();
                let FindBestMatchOutcome::Routed { cached_tokens, .. } =
                    find_best_match(&router, &tokens, false).await.unwrap()
                else {
                    panic!("load-only request must route");
                };
                assert_eq!(cached_tokens, 0);
                assert_eq!(
                    router
                        .prefill_load_hint_for(tokens.len(), cached_tokens, true)
                        .unwrap()
                        .initial_effective_prefill_tokens,
                    tokens.len()
                );
            }
            router.cancellation_token.cancel();
        }
    }

    #[tokio::test]
    async fn indexer_features_require_declared_cache_inputs() {
        for feature in ["serve_indexer", "enable_session_prefix_index"] {
            let config = KvRouterConfig {
                serve_indexer: feature == "serve_indexer",
                enable_session_prefix_index: feature == "enable_session_prefix_index",
                overlap_score_credit: 0.0,
                ..Default::default()
            };
            config.validate().unwrap();
            let source = picker_policy(|| Box::new(LoadOnlyPicker));
            let error = source
                .prepare(&config, WorkerType::Aggregated, "decode", Some("model"))
                .err()
                .expect("host features must not enable undeclared cache input");
            assert!(error.to_string().contains(feature));
            assert!(error.to_string().contains("WorkerInputs::CACHE"));
            fixed_policy(None, WorkerWithDpRank::from_worker_id(7))
                .prepare(&config, WorkerType::Aggregated, "decode", Some("model"))
                .expect("CACHE allows indexer features even with zero scoring credit");
        }
    }

    #[tokio::test]
    async fn resident_blocks_require_declared_cache_input() {
        let config = KvRouterConfig::default();
        let error = picker_policy(|| Box::new(DeclaredInputsPicker(RESIDENT_BLOCKS)))
            .prepare(&config, WorkerType::Aggregated, "decode", Some("model"))
            .err()
            .expect("without CACHE there is no indexer to count blocks");
        assert!(error.to_string().contains("RESIDENT_BLOCKS"));
        assert!(error.to_string().contains("WorkerInputs::CACHE"));
        picker_policy(|| Box::new(DeclaredInputsPicker(RESIDENT_BLOCKS | WorkerInputs::CACHE)))
            .prepare(&config, WorkerType::Aggregated, "decode", Some("model"))
            .expect("CACHE starts the indexer the counts come from");
    }

    #[tokio::test]
    async fn load_only_selector_skips_cache_inputs() {
        let router = make_router(
            "load-only-capability",
            HashMap::from([(7, ModelRuntimeConfig::default())]),
            16,
            picker_policy(|| Box::new(LoadOnlyPicker)),
            Some(Arc::new(FakeSharedCache {
                hits: None,
                should_error: false,
            })),
            Some(WorkerType::Prefill),
            "prefill",
            KvRouterConfig {
                skip_initial_worker_wait: true,
                router_event_threads: 1,
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(router.required_worker_inputs(), WorkerInputs::LOAD);
        assert!(matches!(router.indexer, Indexer::None));
        assert!(
            !router
                .ingress
                .as_ref()
                .is_some_and(|ingress| ingress.has_subscription())
        );
        assert!(router.shared_cache.is_none());
        assert!(matches!(
            router.dump_events().await,
            Err(KvRouterError::Unsupported(message)) if message == "event dumping requires a KV indexer"
        ));
    }

    /// One router over `workers`, no KV event subscription; `role` is the
    /// worker role and its metric label.
    #[allow(clippy::too_many_arguments)]
    async fn make_router(
        name: &str,
        workers: HashMap<WorkerId, ModelRuntimeConfig>,
        block_size: u32,
        policy: SelectionPolicySource,
        shared_cache: Option<Arc<dyn SharedKvCache>>,
        worker_role: Option<WorkerType>,
        metric_label: &'static str,
        config: KvRouterConfig,
    ) -> Result<KvRouter> {
        make_router_with_watch(
            name,
            workers,
            block_size,
            policy,
            shared_cache,
            worker_role,
            metric_label,
            config,
        )
        .await
        .map(|(router, _tx)| router)
    }

    /// [`make_router`] that also hands back the worker-config watch sender.
    #[allow(clippy::too_many_arguments)]
    async fn make_router_with_watch(
        name: &str,
        workers: HashMap<WorkerId, ModelRuntimeConfig>,
        block_size: u32,
        policy: SelectionPolicySource,
        shared_cache: Option<Arc<dyn SharedKvCache>>,
        worker_role: Option<WorkerType>,
        metric_label: &'static str,
        config: KvRouterConfig,
    ) -> Result<(
        KvRouter,
        watch::Sender<HashMap<WorkerId, ModelRuntimeConfig>>,
    )> {
        let component = make_test_component(name).await;
        let endpoint = component.endpoint("backend");
        let client = endpoint.client().await?;
        let (tx, rx) = watch::channel(workers);
        let router = KvRouter::new_with_worker_role(
            endpoint,
            client,
            rx,
            None,
            block_size,
            policy,
            Some(config),
            None,
            worker_role,
            metric_label,
            None,
            0,
            shared_cache,
            None,
        )
        .await?;
        Ok((router, tx))
    }

    /// Workers that appear on the config watch after construction become
    /// routable even when the router did not wait for an initial worker.
    #[tokio::test]
    async fn skip_initial_worker_wait_still_monitors_worker_config_updates() {
        let (router, tx) = make_router_with_watch(
            "skip-initial-worker-watch",
            HashMap::from([(0, ModelRuntimeConfig::default())]),
            2,
            SelectionPolicySource::Registry,
            None,
            Some(WorkerType::Decode),
            "decode",
            KvRouterConfig {
                skip_initial_worker_wait: true,
                use_kv_events: false,
                router_track_active_blocks: false,
                ..Default::default()
            },
        )
        .await
        .unwrap();
        // Catalog upserts reach the scheduler's slots asynchronously.
        async fn wait_for_worker(router: &KvRouter, worker_id: WorkerId) -> Vec<PotentialLoad> {
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                loop {
                    let loads = router
                        .get_potential_loads(&[1, 2, 3, 4], None, None, None, None)
                        .await
                        .unwrap();
                    if loads.iter().any(|load| load.worker_id == worker_id) {
                        return loads;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("worker {worker_id} never became routable"))
        }
        assert_eq!(wait_for_worker(&router, 0).await.len(), 1);

        tx.send(HashMap::from([
            (0, ModelRuntimeConfig::default()),
            (1, ModelRuntimeConfig::default()),
        ]))
        .unwrap();
        assert_eq!(wait_for_worker(&router, 1).await.len(), 2);
    }

    /// Three default-config workers under the registry policy, with
    /// `router_track_active_blocks` on so bookings send tracking hashes.
    pub(super) async fn tracked_router(name: &str) -> KvRouter {
        // Prefill load decays with wall time and would let near-ties flip
        // between two runs microseconds apart.
        let config = KvRouterConfig {
            use_kv_events: false,
            router_track_prefill_tokens: false,
            skip_initial_worker_wait: true,
            ..Default::default()
        };
        let workers = (0..3)
            .map(|worker_id| (worker_id, ModelRuntimeConfig::default()))
            .collect();
        make_router(
            name,
            workers,
            2,
            SelectionPolicySource::Registry,
            None,
            None,
            "decode",
            config,
        )
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn lora_demand_follows_public_booking_ownership_without_replica_sync() {
        use crate::lora_demand::LoraDemand;
        use dynamo_lora::{LoadEstimator, LoraFilter, LoraRoutingTable, LoraStateTracker};

        let mut router = tracked_router("lora-demand-public-paths").await;
        assert!(!router.kv_router_config.router_replica_sync);
        let demand = LoraDemand::new(Arc::new(LoadEstimator::new()));
        let tracker = LoraStateTracker::new();
        tracker.handle_mdc_addition(
            WorkerWithDpRank::new(0, 0),
            &dynamo_model_card::model_card::LoraInfo {
                name: "dyn-lora-legacy-alias".into(),
                max_gpu_lora_count: Some(4),
            },
        );
        router.admission_policy = Some(crate::lora_routing::LoraKvPolicy::kv(
            Arc::new(LoraFilter::new(LoraRoutingTable::new(), tracker)),
            Some(demand.clone()),
        ));
        async fn select(
            router: &KvRouter,
            id: &str,
            tracked: bool,
        ) -> AdmittedFindBestMatchOutcome {
            router
                .find_best_match_details_with_policy_class_admitted(
                    Some(id),
                    &[1, 2],
                    None,
                    None,
                    tracked,
                    false,
                    Some("dyn-lora-legacy-alias".into()),
                    None,
                    0.0,
                    0,
                    None,
                    None,
                    None,
                    None,
                    None,
                    RoutingConstraints::default(),
                )
                .await
                .unwrap()
        }
        let query = select(&router, "query", false).await;
        assert!(query.booking.is_none());
        assert!(demand.estimator.get_raw_arrival_counts().is_empty());

        let abandoned = select(&router, "abandoned", true).await;
        assert_eq!(
            demand.estimator.get_inflight_counts()["dyn-lora-legacy-alias"],
            1
        );
        drop(abandoned);
        assert!(demand.estimator.get_inflight_counts().is_empty());

        let (_, booking) = select(&router, "enrolled", true).await.into_parts();
        router
            .enroll_public_request_attempt(booking.unwrap(), None)
            .await
            .unwrap();
        assert_eq!(
            demand.estimator.get_inflight_counts()["dyn-lora-legacy-alias"],
            1
        );
        router.free("enrolled").await.unwrap();
        assert!(demand.estimator.get_inflight_counts().is_empty());

        router
            .add_request(
                "explicit".into(),
                &[1, 2],
                None,
                0,
                None,
                WorkerWithDpRank::new(0, 0),
                Some("dyn-lora-legacy-alias".into()),
                None,
                None,
            )
            .await;
        assert_eq!(
            demand.estimator.get_inflight_counts()["dyn-lora-legacy-alias"],
            1
        );
        router.free("explicit").await.unwrap();
        assert!(demand.estimator.get_inflight_counts().is_empty());
        assert_eq!(
            demand.estimator.get_raw_arrival_counts()["dyn-lora-legacy-alias"],
            3
        );
        for name in ["unregistered", "dyn-lora-runtime-key"] {
            router
                .add_request(
                    name.into(),
                    &[1, 2],
                    None,
                    0,
                    None,
                    WorkerWithDpRank::new(0, 0),
                    Some(name.into()),
                    None,
                    None,
                )
                .await;
            router.free(name).await.unwrap();
            assert!(!demand.estimator.get_raw_arrival_counts().contains_key(name));
        }
        router.cancellation_token.cancel();
    }

    #[rstest::rstest]
    #[case::single(1)]
    #[case::concurrent(4)]
    #[tokio::test]
    async fn direct_kv_index_uses_the_configured_event_threads(#[case] threads: u32) {
        let component = make_test_component(&format!("direct-kv-threads-{threads}")).await;
        let endpoint = component.endpoint("backend");
        let client = endpoint.client().await.unwrap();
        let (_tx, workers) = watch::channel(HashMap::from([(7, ModelRuntimeConfig::default())]));
        let parent_token = component.drt().child_token();
        let router = KvRouter::new_with_worker_role_and_scheduler_load(
            endpoint,
            client,
            workers,
            None,
            2,
            SelectionPolicySource::Registry,
            Some(KvRouterConfig {
                router_event_threads: threads,
                skip_initial_worker_wait: true,
                ..Default::default()
            }),
            None,
            None,
            "decode",
            None,
            0,
            None,
            None,
            SchedulerLoadSender::disabled(parent_token.child_token()),
            parent_token,
            true,
        )
        .await
        .unwrap();
        assert!(router.ingress.is_none());
        // One thread is the single-threaded index, which the selection
        // service's default of four would not build.
        assert_eq!(
            matches!(router.indexer, Indexer::Concurrent { .. }),
            threads > 1
        );
        assert_eq!(
            matches!(router.indexer, Indexer::Single { .. }),
            threads == 1
        );
    }

    #[tokio::test]
    async fn direct_kv_events_reject_a_served_index() {
        let component = make_test_component("direct-kv-served").await;
        let endpoint = component.endpoint("backend");
        let client = endpoint.client().await.unwrap();
        let (_tx, workers) = watch::channel(HashMap::from([(7, ModelRuntimeConfig::default())]));
        let parent_token = component.drt().child_token();
        let rejected = KvRouter::new_with_worker_role_and_scheduler_load(
            endpoint,
            client,
            workers,
            None,
            2,
            fixed_policy(None, WorkerWithDpRank::from_worker_id(7)),
            Some(KvRouterConfig {
                serve_indexer: true,
                skip_initial_worker_wait: true,
                ..Default::default()
            }),
            None,
            Some(WorkerType::Decode),
            "decode",
            Some("served-model".to_string()),
            0,
            None,
            None,
            SchedulerLoadSender::disabled(parent_token.child_token()),
            parent_token,
            true,
        )
        .await
        .err()
        .expect("a served index nothing can reach must be rejected");
        assert!(rejected.to_string().contains("serve_indexer"), "{rejected}");
    }

    #[rstest::rstest]
    #[case::single(1)]
    #[case::concurrent(4)]
    #[tokio::test]
    async fn direct_kv_index_records_sessions_and_counts_events(#[case] threads: u32) {
        use dynamo_kv_events::residency::StorageTier;
        use dynamo_kv_indexer::host::{KvIndexerMetrics, METRIC_EVENT_STORED};
        use indexer::KvIndexerMetricsExt as _;

        let component = make_test_component(&format!("direct-kv-index-{threads}")).await;
        let endpoint = component.endpoint("backend");
        let client = endpoint.client().await.unwrap();
        let (_tx, workers) = watch::channel(HashMap::from([(7, ModelRuntimeConfig::default())]));
        let parent_token = component.drt().child_token();
        // The counters every frontend index in this process reports to.
        let stored = KvIndexerMetrics::from_component(&component)
            .kv_cache_events_applied
            .with_label_values(&[METRIC_EVENT_STORED, dynamo_kv_indexer::METRIC_STATUS_OK]);
        let router = KvRouter::new_with_worker_role_and_scheduler_load(
            endpoint,
            client,
            workers,
            None,
            2,
            fixed_policy(None, WorkerWithDpRank::from_worker_id(7)),
            Some(KvRouterConfig {
                enable_session_prefix_index: true,
                router_event_threads: threads,
                skip_initial_worker_wait: true,
                ..Default::default()
            }),
            None,
            Some(WorkerType::Decode),
            "decode",
            None,
            0,
            None,
            None,
            SchedulerLoadSender::disabled(parent_token.child_token()),
            parent_token,
            true,
        )
        .await
        .unwrap();
        assert!(router.ingress.is_none());

        // A store for a session, as a listener applies it to the index.
        let session_index = router.session_prefix_index.as_ref().unwrap();
        let worker = WorkerWithDpRank::new(7, 0);
        let hashes = compute_block_hash_for_seq(&[11, 12, 13, 14], 2, BlockHashOptions::default());
        let stored_before = stored.get();
        router
            .indexer
            .try_apply_event(
                indexer::test_util::store_event(
                    7,
                    0,
                    1,
                    &[],
                    &hashes.iter().map(|hash| hash.0).collect::<Vec<_>>(),
                    StorageTier::Device,
                )
                .with_session_id("seed"),
            )
            .await
            .unwrap();

        // The index records the session, which the selection core's own
        // index does not.
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while session_index
                .get_session_block_lineage("seed", worker, None)
                .unwrap()
                .is_empty()
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the direct index must record the session's blocks");
        // And it counts the store on the component's counters. Other tests in
        // this process share them, so only a lower bound can be checked.
        assert!(stored.get() > stored_before);
    }

    #[rstest::rstest]
    #[case::single(1)]
    #[case::concurrent(2)]
    #[tokio::test]
    async fn session_prefix_tracking_survives_shared_core_selection(#[case] threads: u32) {
        use dynamo_kv_events::residency::StorageTier;
        use dynamo_kv_hashing::ExternalSequenceBlockHash;

        let component = make_test_component("session-prefix-core").await;
        let endpoint = component.endpoint("backend");
        let client = endpoint.client().await.unwrap();
        let (_tx, workers) = watch::channel(HashMap::from([(7, ModelRuntimeConfig::default())]));
        let membership = dynamo_state_sync::membership::KvSourceMembershipCoordinator::start(
            endpoint.id(),
            workers.clone(),
            component.drt().discovery(),
        )
        .subscribe();
        let router = KvRouter::new_with_worker_role(
            endpoint,
            client,
            workers,
            Some(membership),
            2,
            fixed_policy(None, WorkerWithDpRank::from_worker_id(7)),
            Some(KvRouterConfig {
                enable_session_prefix_index: true,
                router_event_threads: threads,
                router_temperature: 0.0,
                overlap_score_credit: 0.0,
                skip_initial_worker_wait: true,
                ..Default::default()
            }),
            None,
            Some(WorkerType::Decode),
            "decode",
            None,
            0,
            None,
            None,
        )
        .await
        .unwrap();
        assert!(
            router
                .ingress
                .as_ref()
                .is_some_and(|ingress| ingress.has_subscription())
        );
        let session_index = router.session_prefix_index.as_ref().unwrap();
        let worker = WorkerWithDpRank::new(7, 0);
        let tokens = [11, 12, 13, 14];
        let hashes = compute_block_hash_for_seq(&tokens, 2, BlockHashOptions::default());
        let expected = RoutingDecisionHashes::from_local_hashes(hashes.clone())
            .sequence_hashes
            .into_iter()
            .map(ExternalSequenceBlockHash)
            .collect::<Vec<_>>();
        router
            .indexer
            .try_apply_event(
                indexer::test_util::store_event(
                    7,
                    0,
                    1,
                    &[],
                    &hashes.iter().map(|hash| hash.0).collect::<Vec<_>>(),
                    StorageTier::Device,
                )
                .with_session_id("seed"),
            )
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while session_index
                .get_session_block_lineage("seed", worker, None)
                .unwrap()
                .is_empty()
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        for (session, admission, update_states, return_hashes) in [
            (
                "advisory",
                FindBestMatchAdmission::WithoutAdmission,
                false,
                false,
            ),
            ("query", FindBestMatchAdmission::WithAdmission, false, false),
            ("booked", FindBestMatchAdmission::WithAdmission, true, true),
        ] {
            let selected = router
                .find_best_match_details_with_policy_class_inner(
                    Some(session),
                    &tokens,
                    None,
                    None,
                    update_states,
                    return_hashes,
                    None,
                    None,
                    0.0,
                    0,
                    None,
                    Some(dynamo_router_protocol::session::SessionContext::new(
                        session.into(),
                        None,
                        None,
                        None,
                    )),
                    None,
                    None,
                    None,
                    None,
                    RoutingConstraints::default(),
                    admission,
                    Default::default(),
                    false,
                )
                .await
                .unwrap();
            let FindBestMatchOutcome::Routed { routing_hashes, .. } = selected.outcome else {
                panic!("session request should route");
            };
            assert_eq!(routing_hashes.is_some(), return_hashes);
        }
        // The last match observes all earlier queued session updates.
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while session_index
                .get_session_block_lineage("booked", worker, None)
                .unwrap()
                .is_empty()
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        for session in ["seed", "query", "booked"] {
            assert_eq!(
                session_index
                    .get_session_block_lineage(session, worker, None)
                    .unwrap(),
                vec![expected.clone()],
            );
        }
        assert!(
            session_index
                .get_session_block_lineage("advisory", worker, None)
                .unwrap()
                .is_empty()
        );
        assert_eq!(session_index.session_count(), 3);
    }

    /// Advisory best-match query with default routing arguments.
    async fn find_best_match(
        router: &KvRouter,
        tokens: &[u32],
        return_routing_hashes: bool,
    ) -> anyhow::Result<FindBestMatchOutcome> {
        router
            .find_best_match_details_with_policy_class(
                None,
                tokens,
                None,
                None,
                false,
                return_routing_hashes,
                None,
                None,
                0.0,
                0,
                None,
                None,
                None,
                None,
                None,
                RoutingConstraints::default(),
            )
            .await
    }

    /// Worker 1 has served prefix A and worker 2 prefix B, so every corpus
    /// prompt has one unambiguous best worker.
    async fn seed_golden_prefixes(router: &KvRouter) {
        for (worker_id, tokens) in [(1u64, golden_prefix(1)), (2, golden_prefix(2))] {
            router
                .record_routing_decision(
                    TokensWithHashes::new(tokens.clone(), 2),
                    WorkerWithDpRank::from_worker_id(worker_id),
                )
                .await
                .unwrap();
            // The approximate index applies recordings asynchronously; wait
            // until a query sees the whole prefix.
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                loop {
                    let FindBestMatchOutcome::Routed {
                        worker,
                        overlap_blocks,
                        ..
                    } = find_best_match(router, &tokens, false).await.unwrap()
                    else {
                        panic!("seeding query must route");
                    };
                    if worker.worker_id == worker_id && overlap_blocks == 8 {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("seeded prefix became visible");
        }
    }

    fn golden_prefix(seed: u32) -> Vec<u32> {
        (0..16).map(|i| seed * 100 + i).collect()
    }

    /// Prompts sharing 4, 2, 8 (then continuing past it), 8, and 8 blocks
    /// with a seeded prefix. Partial matches come first so they are scored
    /// against the seeded index alone, before bookings add decode load.
    fn golden_corpus() -> Vec<Vec<u32>> {
        let a = golden_prefix(1);
        let b = golden_prefix(2);
        vec![
            a[..8].to_vec(),
            b[..4].iter().copied().chain(900..912).collect(),
            a.iter().copied().chain(1_000..1_008).collect(),
            a,
            b,
        ]
    }

    #[derive(Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    struct GoldenDecision {
        worker_id: WorkerId,
        dp_rank: u32,
        overlap_blocks: u32,
        cached_tokens: usize,
        potential_decode_blocks: u64,
    }

    impl GoldenDecision {
        fn from_outcome(outcome: &FindBestMatchOutcome) -> Self {
            match outcome {
                FindBestMatchOutcome::Routed {
                    worker,
                    overlap_blocks,
                    cached_tokens,
                    potential_decode_blocks,
                    ..
                } => Self {
                    worker_id: worker.worker_id,
                    dp_rank: worker.dp_rank,
                    overlap_blocks: *overlap_blocks,
                    cached_tokens: *cached_tokens,
                    potential_decode_blocks: *potential_decode_blocks,
                },
                FindBestMatchOutcome::QueueRejected { rejection } => {
                    panic!("golden corpus must not be queue rejected: {rejection:?}")
                }
            }
        }
    }

    const GOLDEN_PATH: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/selection_golden/aggregated_tracked.json"
    );

    /// The selection procedure, run over the corpus with tracked bookings, must
    /// match the frozen trace. Regenerate it with `SELECTION_GOLDEN_UPDATE=1`
    /// only for an intended behavior change.
    #[tokio::test]
    async fn selection_matches_frozen_frontend_trace() {
        let router = tracked_router("golden").await;
        seed_golden_prefixes(&router).await;
        let mut trace = Vec::new();
        for (index, tokens) in golden_corpus().iter().enumerate() {
            let context_id = format!("golden-{index}");
            let admitted = router
                .find_best_match_details_with_policy_class_inner(
                    Some(&context_id),
                    tokens,
                    None,
                    None,
                    true,
                    true,
                    None,
                    None,
                    0.0,
                    0,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    RoutingConstraints::default(),
                    FindBestMatchAdmission::WithAdmission,
                    Default::default(),
                    false,
                )
                .await
                .unwrap();
            let FindBestMatchOutcome::Routed { routing_hashes, .. } = &admitted.outcome else {
                panic!("golden corpus must route");
            };
            assert!(routing_hashes.is_some(), "routing hashes were requested");
            trace.push(GoldenDecision::from_outcome(&admitted.outcome));
            // Keep the booking: later rows are scored against its load.
            let booking = admitted
                .booking
                .map(|booking| booking.commit().0)
                .expect("tracked selection carries its booking handle");
            assert_eq!(booking.request_id, context_id);
        }

        if std::env::var_os("SELECTION_GOLDEN_UPDATE").is_some() {
            std::fs::write(
                GOLDEN_PATH,
                serde_json::to_string_pretty(&trace).unwrap() + "\n",
            )
            .unwrap();
        }
        let golden: Vec<GoldenDecision> =
            serde_json::from_str(&std::fs::read_to_string(GOLDEN_PATH).unwrap()).unwrap();
        assert_eq!(
            trace, golden,
            "selection drifted from the frozen frontend trace"
        );
    }

    /// A lease released before `set_scheduler` is a wiring bug: it logs and
    /// leaves the booking alone. After `set_scheduler`, the release reaches
    /// the scheduler's booking cleanup.
    #[tokio::test]
    async fn request_lease_manager_releases_bookings_only_once_scheduler_is_set() {
        use dynamo_slot_tracker::host::SchedulerBookingDescriptor;

        let router = tracked_router("lease-manager").await;
        let worker = WorkerWithDpRank::from_worker_id(1);
        let scheduler = router.selection.scheduler();
        let book = |request_id: &'static str| async move {
            let attempt_id = scheduler
                .add_request_admitted(SequenceRequest {
                    request_id: request_id.to_string(),
                    token_sequence: None,
                    track_prefill_tokens: false,
                    expected_output_tokens: None,
                    prefill_load_hint: None,
                    worker,
                })
                .await
                .expect("booking");
            SchedulerBookingDescriptor {
                request_id: request_id.to_string(),
                worker,
                attempt_id,
            }
        };
        let cancel = CancellationToken::new();
        let manager = request_lease::RequestLeaseManager::new(cancel.child_token());

        let before = manager.register_local(book("before").await, None);
        drop(before);
        assert!(
            router.selection.scheduler().has_request("before"),
            "no scheduler to release through yet"
        );

        manager.set_scheduler(router.selection.scheduler().booking_cleanup());
        let after = manager.register_local(book("after").await, None);
        after.finish().await;
        assert!(!router.selection.scheduler().has_request("after"));
        assert!(router.selection.scheduler().has_request("before"));
        cancel.cancel();
    }

    /// A public enrollment cancelled while its routing update is in flight
    /// frees the booking through the detached enrollment's drop.
    #[tokio::test]
    async fn enroll_public_request_attempt_cancelled_during_routing_update_frees_booking() {
        use std::sync::atomic::{AtomicBool, Ordering};

        use dynamo_kv_hashing::LocalBlockHash;
        use dynamo_kv_indexer::host::{RemotePrimary, TieredMatchDetails};

        /// Records park until `release` is notified.
        struct PausedRecord {
            entered: AtomicBool,
            release: tokio::sync::Notify,
        }
        #[async_trait]
        impl RemotePrimary for PausedRecord {
            async fn find_matches_by_tier(
                &self,
                _: Vec<LocalBlockHash>,
                _: bool,
            ) -> anyhow::Result<TieredMatchDetails> {
                Ok(TieredMatchDetails::default())
            }
            async fn record_routing_decision(
                &self,
                _: WorkerWithDpRank,
                _: RoutingDecisionHashes,
            ) -> anyhow::Result<()> {
                self.entered.store(true, Ordering::Release);
                self.release.notified().await;
                Ok(())
            }
            fn use_kv_events(&self) -> bool {
                false
            }
        }

        let mut router = tracked_router("enroll").await;
        let record = Arc::new(PausedRecord {
            entered: AtomicBool::new(false),
            release: tokio::sync::Notify::new(),
        });
        router.indexer = Indexer::Remote {
            recurrent_layouts: Arc::new(dynamo_kv_indexer::KvCacheGroupResidency::new()),
            primary: record.clone(),
            approx: None,
            primary_records_routing_decisions: true,
        };
        let router = router;
        let prompt = golden_prefix(1);
        let outcome = router
            .find_best_match_details_with_policy_class_inner(
                Some("cancelled"),
                &prompt,
                None,
                None,
                true,
                false,
                None,
                None,
                0.0,
                0,
                None,
                None,
                None,
                None,
                None,
                None,
                RoutingConstraints::default(),
                FindBestMatchAdmission::WithAdmission,
                Default::default(),
                false,
            )
            .await
            .unwrap();
        let admitted = outcome;
        let booking = admitted
            .booking
            .expect("tracked selection carries its booking handle");

        // Park the routing update after `register_detached` has run.
        let mut enroll = Box::pin(
            router.enroll_public_request_attempt(booking, Some(TokensWithHashes::new(prompt, 2))),
        );
        assert!(futures::poll!(&mut enroll).is_pending());
        assert!(
            record.entered.load(Ordering::Acquire),
            "routing update is in flight"
        );
        assert!(router.selection.scheduler().has_request("cancelled"));
        drop(enroll);
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while router.selection.scheduler().has_request("cancelled") {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("cancelled enrollment released its booking");
    }

    /// Two default-config workers, deterministic scoring, untracked bookings.
    async fn make_test_router(
        policy: SelectionPolicySource,
        shared_cache: Option<Arc<dyn SharedKvCache>>,
    ) -> KvRouter {
        let config = KvRouterConfig {
            overlap_score_credit: 0.0,
            router_temperature: 0.0,
            use_kv_events: false,
            router_track_active_blocks: false,
            shared_cache_multiplier: Some(0.5),
            skip_initial_worker_wait: true,
            ..Default::default()
        };
        let workers = HashMap::from([
            (0, ModelRuntimeConfig::default()),
            (1, ModelRuntimeConfig::default()),
        ]);
        make_router(
            "shared-cache-router",
            workers,
            2,
            policy,
            shared_cache,
            None,
            "decode",
            config,
        )
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn queued_lora_requests_refresh_registration_without_widening_constraints() {
        use dynamo_lora::state_tracker::LoraWorkerProjection;
        use dynamo_lora::{LoraFilter, LoraReplicaConfig, LoraRoutingTable, LoraStateTracker};
        use dynamo_model_card::model_card::LoraInfo;

        let tracker = LoraStateTracker::new();
        let publish = |loaded: &[u64]| {
            tracker.replace_endpoint_projection(
                [1, 2]
                    .into_iter()
                    .map(|id| {
                        (
                            WorkerWithDpRank::new(id, 0),
                            LoraWorkerProjection {
                                capacity: 4,
                                loras: loaded
                                    .contains(&id)
                                    .then(|| LoraInfo {
                                        name: "adapter".into(),
                                        max_gpu_lora_count: Some(4),
                                    })
                                    .into_iter()
                                    .collect(),
                                is_registration_required: true,
                            },
                        )
                    })
                    .collect(),
            );
        };
        let routing = LoraRoutingTable::new();
        routing.update_allocation(
            "adapter".into(),
            LoraReplicaConfig {
                lora_name: "adapter".into(),
                replica_factor: 1,
                replica_set: vec![WorkerWithDpRank::new(1, 0)],
                updated_at: Instant::now(),
                is_active: false,
            },
        );
        let component = make_test_component("queued-lora-router").await;
        let endpoint = component.endpoint("backend");
        let client = endpoint.client().await.unwrap();
        let (_tx, workers) = watch::channel(
            [1, 2]
                .into_iter()
                .map(|id| (id, ModelRuntimeConfig::default()))
                .collect(),
        );
        let router = KvRouter::new(
            endpoint,
            client,
            workers,
            None,
            2,
            SelectionPolicySource::Registry,
            Some(KvRouterConfig {
                overlap_score_credit: 0.0,
                router_temperature: 0.0,
                use_kv_events: false,
                router_track_active_blocks: false,
                skip_initial_worker_wait: true,
                router_queue_threshold: Some(0.0),
                ..Default::default()
            }),
            None,
            "decode",
            None,
            0,
            None,
            Some(Arc::new(LoraFilter::new(routing, tracker.clone()))),
        )
        .await
        .unwrap();
        let route = |id, lora_name, pinned_worker, allowed_worker_ids| {
            router.find_best_match_details_with_policy_class(
                Some(id),
                &[1, 2],
                None,
                None,
                true,
                false,
                lora_name,
                None,
                0.0,
                0,
                None,
                None,
                None,
                pinned_worker,
                allowed_worker_ids,
                RoutingConstraints::default(),
            )
        };

        for (pin, allowed, retained, expected) in [
            (None, Some(HashSet::from([1, 2])), vec![2], Some(2)),
            (Some(WorkerWithDpRank::new(1, 0)), None, vec![2], None),
            (None, Some(HashSet::from([1])), vec![2], None),
            (None, None, vec![], None),
        ] {
            publish(&[1, 2]);
            for (id, worker) in [("busy-a", 1), ("busy-b", 2)] {
                route(id, None, Some(WorkerWithDpRank::new(worker, 0)), None)
                    .await
                    .unwrap();
            }
            let queued = route("queued", Some("adapter".into()), pin, allowed);
            tokio::pin!(queued);
            tokio::time::timeout(std::time::Duration::from_secs(2), async {
                tokio::select! {
                    _ = &mut queued => panic!("request bypassed queue"),
                    _ = async {
                        while router.pending_count() != 1 {
                            tokio::task::yield_now().await;
                        }
                    } => {}
                }
            })
            .await
            .unwrap();

            publish(&retained);
            router.mark_prefill_completed("busy-a").await.unwrap();
            if expected.is_some() {
                assert_eq!(router.pending_count(), 1, "remaining replica is still busy");
            }
            router.mark_prefill_completed("busy-b").await.unwrap();
            let result = tokio::time::timeout(std::time::Duration::from_secs(2), queued)
                .await
                .unwrap();
            match expected {
                Some(id) => {
                    assert!(
                        matches!(result.unwrap(), FindBestMatchOutcome::Routed { worker, .. } if worker.worker_id == id)
                    );
                    router.free("queued").await.unwrap();
                }
                None => assert_eq!(
                    result
                        .err()
                        .expect("no eligible worker")
                        .downcast_ref::<DynamoError>()
                        .map(|error| (error.error_type(), error.message())),
                    Some((
                        ErrorType::Unavailable,
                        "no endpoints available to route work"
                    ))
                ),
            }
            assert_eq!(router.pending_count(), 0);
            for id in ["busy-a", "busy-b"] {
                router.free(id).await.unwrap();
            }
        }
    }

    /// Picks worker 0 and records which construction it belongs to. Its
    /// required inputs differ by tag so the router's probed inputs identify
    /// the instance they were read from.
    struct TaggedPicker {
        tag: usize,
        picked_tag: Arc<parking_lot::Mutex<Option<usize>>>,
    }

    impl WorkerPicker for TaggedPicker {
        fn required_worker_inputs(&self) -> WorkerInputs {
            if self.tag == 1 {
                WorkerInputs::LOAD
            } else {
                WorkerInputs::CACHE | WorkerInputs::LOAD
            }
        }

        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            *self.picked_tag.lock() = Some(self.tag);
            input
                .candidates()
                .iter()
                .position(|candidate| candidate.worker() == WorkerWithDpRank::from_worker_id(0))
                .ok_or_else(|| WorkerSelectionPolicyError::failed("worker 0 not eligible"))
        }
    }

    /// The prepared wrapper hands its parked instance to the embedded
    /// partition key for a named model too, and a `Prepared` source is not
    /// probed again.
    #[test]
    fn prepared_policy_matches_the_named_model_partition_and_is_not_reprepared() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let constructions = Arc::new(AtomicUsize::new(0));
        let counting: WorkerSelectionPolicyFactory = {
            let constructions = Arc::clone(&constructions);
            Arc::new(move |context| {
                constructions.fetch_add(1, Ordering::SeqCst);
                dynamo_router_policies::default_policy(context.selection_config().clone(), "decode")
            })
        };
        let config = KvRouterConfig::default();
        let prepared = PreparedSelectionPolicy::prepare(
            counting,
            &config,
            WorkerType::Decode,
            Some("named-model"),
        )
        .expect("prepare");
        assert_eq!(constructions.load(Ordering::SeqCst), 1);
        let inputs = prepared.inputs();

        // The first call for the embedded key takes the parked instance.
        let key = embedded::embedded_partition_key(Some("named-model"));
        let _served = (prepared.factory)(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&config),
            WorkerType::Decode,
            key.as_ref(),
        ));
        assert_eq!(
            constructions.load(Ordering::SeqCst),
            1,
            "parked instance served"
        );
        // Another partition constructs its own.
        let other = dynamo_router_protocol::identity::RoutingPartitionId::new(
            "other-model",
            DEFAULT_ROUTING_GROUP,
        );
        let _other = (prepared.factory)(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&config),
            WorkerType::Decode,
            other.as_ref(),
        ));
        assert_eq!(constructions.load(Ordering::SeqCst), 2);

        // Preparing an already prepared source is a passthrough.
        let again = SelectionPolicySource::Prepared(prepared)
            .prepare(&config, WorkerType::Decode, "decode", Some("named-model"))
            .expect("prepare");
        assert_eq!(again.inputs(), inputs, "inputs carried through unchanged");
        assert_eq!(constructions.load(Ordering::SeqCst), 2, "no second probe");
    }

    /// The factory runs once for the router's partition, and the instance
    /// whose inputs the router read is the instance that serves selections.
    #[tokio::test]
    async fn policy_factory_runs_once_and_the_probed_instance_serves() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let constructions = Arc::new(AtomicUsize::new(0));
        let picked_tag = Arc::new(parking_lot::Mutex::new(None));
        let counting = {
            let constructions = Arc::clone(&constructions);
            let picked_tag = Arc::clone(&picked_tag);
            SelectionPolicySource::Factory(Arc::new(move |_context| {
                let tag = constructions.fetch_add(1, Ordering::SeqCst) + 1;
                WorkerSelectionPolicy::new(
                    "decode",
                    Vec::new(),
                    Box::new(TaggedPicker {
                        tag,
                        picked_tag: Arc::clone(&picked_tag),
                    }),
                )
            }))
        };

        let router = make_test_router(counting, None).await;
        assert_eq!(
            constructions.load(Ordering::SeqCst),
            1,
            "factory must run once for the router's partition"
        );
        assert_eq!(router.required_worker_inputs(), WorkerInputs::LOAD);

        let FindBestMatchOutcome::Routed { worker, .. } =
            find_best_match(&router, &[11, 12], false).await.unwrap()
        else {
            panic!("expected routed outcome");
        };
        assert_eq!(worker, WorkerWithDpRank::from_worker_id(0));
        assert_eq!(
            *picked_tag.lock(),
            Some(1),
            "the probed instance must serve the partition"
        );
        assert_eq!(constructions.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_find_best_match_passes_shared_cache_hits_to_scheduler() {
        let router = make_test_router(
            fixed_policy(Some(2), WorkerWithDpRank::from_worker_id(1)),
            Some(Arc::new(FakeSharedCache {
                #[allow(clippy::single_range_in_vec_init)]
                hits: Some(dynamo_worker_selection::host::SharedCacheHits::from_ranges(
                    vec![0..2],
                )),
                should_error: false,
            })),
        )
        .await;

        let FindBestMatchOutcome::Routed {
            worker,
            overlap_blocks,
            ..
        } = find_best_match(&router, &[11, 12, 21, 22], false)
            .await
            .unwrap()
        else {
            panic!("expected routed outcome");
        };

        assert_eq!(worker, WorkerWithDpRank::from_worker_id(1));
        assert_eq!(overlap_blocks, 0);
    }

    #[tokio::test]
    async fn test_find_best_match_ignores_shared_cache_errors() {
        let router = make_test_router(
            fixed_policy(None, WorkerWithDpRank::from_worker_id(0)),
            Some(Arc::new(FakeSharedCache {
                hits: None,
                should_error: true,
            })),
        )
        .await;

        let FindBestMatchOutcome::Routed {
            worker,
            overlap_blocks,
            ..
        } = find_best_match(&router, &[11, 12, 21, 22], false)
            .await
            .unwrap()
        else {
            panic!("expected routed outcome");
        };

        assert_eq!(worker, WorkerWithDpRank::from_worker_id(0));
        assert_eq!(overlap_blocks, 0);
    }

    #[tokio::test]
    async fn test_find_best_match_maps_overload_to_resource_exhausted() {
        let router = make_test_router(SelectionPolicySource::Registry, None).await;
        router.client.set_overloaded_instances(&[0, 1]);

        let Err(error) = find_best_match(&router, &[11, 12], false).await else {
            panic!("overloaded pool must not route");
        };
        assert!(dynamo_runtime::error::match_error_chain(
            error.as_ref(),
            &[ErrorType::ResourceExhausted],
            &[]
        ));
        assert!(
            error
                .to_string()
                .contains("all eligible workers are overloaded")
        );

        router.client.set_overloaded_instances(&[]);
        assert!(find_best_match(&router, &[11, 12], false).await.is_ok());
    }

    #[tokio::test]
    async fn test_find_best_match_maps_filtered_workers_to_unavailable() {
        let policy = SelectionPolicySource::Factory(Arc::new(|_context| {
            WorkerSelectionPolicy::new_with_filters(
                "decode",
                vec![Box::new(RejectAll)],
                Vec::new(),
                Box::new(LoadOnlyPicker),
            )
        }));
        let router = make_test_router(policy, None).await;

        let Err(err) = find_best_match(&router, &[11, 12], false).await else {
            panic!("filtered workers must not route");
        };

        assert!(dynamo_runtime::error::match_error_chain(
            err.as_ref(),
            &[dynamo_runtime::error::ErrorType::Unavailable],
            &[]
        ));
    }

    #[tokio::test]
    async fn test_find_best_match_details_returns_routing_hashes_when_requested() {
        let router = make_test_router(
            fixed_policy(None, WorkerWithDpRank::from_worker_id(0)),
            None,
        )
        .await;
        let tokens = [11, 12, 21, 22];

        let outcome = find_best_match(&router, &tokens, true).await.unwrap();

        let FindBestMatchOutcome::Routed {
            routing_hashes: Some(hashes),
            ..
        } = outcome
        else {
            panic!("expected routed outcome with routing hashes");
        };
        let expected_local = compute_block_hash_for_seq(
            &tokens,
            2,
            BlockHashOptions {
                block_mm_infos: None,
                lora_name: None,
                cache_namespace: None,
                lookahead_tokens: Some(0),
            },
        );
        let expected_sequence = compute_seq_hash_for_block(&expected_local);

        assert_eq!(hashes.local_hashes, expected_local);
        assert_eq!(hashes.sequence_hashes, expected_sequence);
    }

    #[tokio::test]
    async fn test_get_overlap_scores_returns_tiered_rows_and_shared_hits() {
        let router = make_test_router(
            fixed_policy(None, WorkerWithDpRank::from_worker_id(0)),
            Some(Arc::new(FakeSharedCache {
                #[allow(clippy::single_range_in_vec_init)]
                hits: Some(dynamo_worker_selection::host::SharedCacheHits::from_ranges(
                    vec![0..2],
                )),
                should_error: false,
            })),
        )
        .await;

        let scores = router
            .get_overlap_scores(&[11, 12, 21, 22], None, None, None, true)
            .await
            .unwrap();

        assert_eq!(scores.block_size, 2);
        assert_eq!(scores.num_blocks, 2);
        assert!(scores.shared_cache.enabled);
        assert_eq!(scores.shared_cache.total_hit_blocks, 2);
        assert_eq!(scores.shared_cache.ranges, vec![(0, 2)]);
        assert_eq!(scores.shared_cache.error, None);
        assert_eq!(scores.workers.len(), 2);

        for worker in scores.workers {
            assert_eq!(worker.device_blocks, 0);
            assert_eq!(worker.host_pinned_blocks, 0);
            assert_eq!(worker.disk_blocks, 0);
            assert_eq!(worker.host_pinned_extension_blocks, 0);
            assert_eq!(worker.disk_extension_blocks, 0);
            assert_eq!(worker.shared_beyond_device_blocks, Some(2));
        }

        // Shared-cache keys carry no adapter, so a LoRA request reports no shared hits.
        let scores = router
            .get_overlap_scores(&[11, 12, 21, 22], None, Some("adapter-a"), None, true)
            .await
            .unwrap();
        assert!(scores.shared_cache.enabled);
        assert_eq!(scores.shared_cache.total_hit_blocks, 0);
        assert!(
            scores
                .workers
                .iter()
                .all(|worker| worker.shared_beyond_device_blocks.is_none())
        );
    }

    #[tokio::test]
    async fn client_availability_distinguishes_startup_from_last_worker_removal() {
        use dynamo_scheduler::host::{RoutingEligibility, WorkerEligibilityError, WorkerIdSet};

        const DECODE_WORKER: u64 = 1;
        const PREFILL_WORKER: u64 = 2;
        const PREFILL_PEER: u64 = 3;

        let component = make_test_component("availability-lifecycle").await;
        let decode = component.endpoint("decode").client().await.unwrap();
        let prefill = component.endpoint("prefill").client().await.unwrap();

        assert!(
            prefill.available_instance_ids().is_none(),
            "startup without a discovered worker is uninitialized"
        );

        decode.override_discovered_instances(vec![DECODE_WORKER]);
        prefill.override_discovered_instances(vec![PREFILL_WORKER, PREFILL_PEER]);

        // Keep scheduler candidates stale so every transition below is decided
        // by the Client's hard-availability snapshot alone.
        let workers = HashMap::from([
            (DECODE_WORKER, ModelRuntimeConfig::default()),
            (PREFILL_WORKER, ModelRuntimeConfig::default()),
            (PREFILL_PEER, ModelRuntimeConfig::default()),
        ]);
        let constraints = RoutingConstraints::default();
        let validate = |available: &HashSet<u64>, worker: u64| {
            let available: WorkerIdSet = available.iter().copied().collect();
            let pinned = WorkerWithDpRank::from_worker_id(worker);
            RoutingEligibility::new(None, None, Some(pinned), &constraints)
                .with_available_workers(Some(&available))
                .validate_worker_rank(&workers, pinned)
                .map(|_| ())
        };

        let available = prefill.available_instance_ids().unwrap();
        assert!(validate(available.as_ref(), PREFILL_WORKER).is_ok());

        prefill.override_discovered_instances(vec![PREFILL_PEER]);
        let available = prefill.available_instance_ids().unwrap();
        assert_eq!(
            validate(available.as_ref(), PREFILL_WORKER).unwrap_err(),
            WorkerEligibilityError::WorkerNotRoutable {
                worker_id: PREFILL_WORKER
            }
        );
        assert!(
            decode
                .available_instance_ids()
                .unwrap()
                .contains(&DECODE_WORKER),
            "prefill removal must not alter decode availability"
        );

        prefill.override_discovered_instances(Vec::new());
        let available = prefill
            .available_instance_ids()
            .expect("last-worker removal is authoritative after discovery initialized");
        assert!(available.is_empty());
        assert_eq!(
            validate(available.as_ref(), PREFILL_PEER).unwrap_err(),
            WorkerEligibilityError::WorkerNotRoutable {
                worker_id: PREFILL_PEER
            }
        );

        prefill.override_discovered_instances(vec![PREFILL_WORKER, PREFILL_PEER]);
        let available = prefill.available_instance_ids().unwrap();
        assert!(validate(available.as_ref(), PREFILL_WORKER).is_ok());
    }

    #[tokio::test(start_paused = true)]
    async fn wait_for_present_worker_configs_handles_empty_configs_and_departures() {
        let cancel = CancellationToken::new();

        // Scenario (b): two live admitted workers while runtime_configs is still empty.
        // Must wait until both configs arrive rather than settling early on an empty map.
        let (_avail_tx, avail_rx) = tokio::sync::watch::channel(vec![1_u64, 2_u64]);
        let (cfg_tx, cfg_rx) = tokio::sync::watch::channel(HashMap::new());
        let wait = wait_for_present_worker_configs_with_timeout(
            avail_rx,
            cfg_rx,
            &cancel,
            std::time::Duration::from_secs(30),
        );
        tokio::pin!(wait);
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(50), &mut wait)
                .await
                .is_err(),
            "must not complete on empty runtime configs while workers 1 and 2 are live"
        );

        cfg_tx.send_replace(HashMap::from([(1_u64, ModelRuntimeConfig::default())]));
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(50), &mut wait)
                .await
                .is_err(),
            "must keep waiting while worker 2 is still live without a runtime config"
        );

        cfg_tx.send_replace(HashMap::from([
            (1_u64, ModelRuntimeConfig::default()),
            (2_u64, ModelRuntimeConfig::default()),
        ]));
        tokio::time::timeout(std::time::Duration::from_millis(50), wait)
            .await
            .expect("must complete once all live workers have runtime configs")
            .unwrap();

        // Scenario (a): worker 2 departs while waiting; only survivor 1 ever gets a config.
        let (avail_tx, avail_rx) = tokio::sync::watch::channel(vec![1_u64, 2_u64]);
        let (cfg_tx, cfg_rx) = tokio::sync::watch::channel(HashMap::new());
        let wait = wait_for_present_worker_configs_with_timeout(
            avail_rx,
            cfg_rx,
            &cancel,
            std::time::Duration::from_secs(30),
        );
        tokio::pin!(wait);
        cfg_tx.send_replace(HashMap::from([(1_u64, ModelRuntimeConfig::default())]));
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(50), &mut wait)
                .await
                .is_err(),
            "must still wait while worker 2 is present"
        );
        avail_tx.send_replace(vec![1_u64]);
        tokio::time::timeout(std::time::Duration::from_millis(50), wait)
            .await
            .expect("must complete immediately once worker 2 departs and survivor 1 has a config")
            .unwrap();

        // Bounded catch-up: a permanently missing config times out instead of hanging forever.
        let (_avail_tx, avail_rx) = tokio::sync::watch::channel(vec![1_u64]);
        let (_cfg_tx, cfg_rx) = tokio::sync::watch::channel(HashMap::new());
        let wait = wait_for_present_worker_configs_with_timeout(
            avail_rx,
            cfg_rx,
            &cancel,
            std::time::Duration::from_secs(5),
        );
        tokio::time::timeout(std::time::Duration::from_secs(6), wait)
            .await
            .expect("catch-up wait must be bounded")
            .unwrap();
    }

    #[tokio::test]
    async fn kv_router_carried_min_initial_workers_catches_up_on_present_survivor() {
        const TEST: &str = concat!(
            module_path!(),
            "::kv_router_carried_min_initial_workers_catches_up_on_present_survivor"
        );
        let test_name = TEST.split_once("::").unwrap().1;
        if std::env::var("DYNAMO_KV_ROUTER_CARRIED_MIN_WORKERS_TEST").as_deref() != Ok(test_name) {
            let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", test_name, "--nocapture"])
                .env("DYNAMO_KV_ROUTER_CARRIED_MIN_WORKERS_TEST", test_name)
                .env("DYN_ROUTER_MIN_INITIAL_WORKERS", "2")
                .kill_on_drop(true);
            let output = tokio::time::timeout(std::time::Duration::from_secs(30), child.output())
                .await
                .expect("carried min_initial_workers router test must finish within its deadline")
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("test result: ok. 1 passed;"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        let component = make_test_component("carried-min-workers-router").await;
        let endpoint = component.endpoint("generate");
        let client = endpoint.client().await.unwrap();
        let parent_token = component.drt().child_token();
        // Let the client's initial discovery reconciliation settle before overriding availability.
        tokio::task::yield_now().await;

        // Two workers were admitted earlier, then worker 2 left before runtime_configs caught up.
        client.override_instance_avail(vec![1]);
        let (cfg_tx, cfg_rx) = tokio::sync::watch::channel(HashMap::new());
        let config = KvRouterConfig {
            skip_initial_worker_wait: false,
            use_kv_events: false,
            wait_for_recovery: true,
            ..Default::default()
        };

        let construct = KvRouter::new_with_worker_role_and_scheduler_load_and_initial_workers(
            endpoint.clone(),
            client.clone(),
            cfg_rx.clone(),
            None,
            16,
            SelectionPolicySource::default(),
            Some(config.clone()),
            None,
            None,
            "decode",
            Some("test-model".to_string()),
            0,
            None,
            None,
            SchedulerLoadSender::disabled(parent_token.child_token()),
            parent_token.child_token(),
            false,
            true,
        );
        tokio::pin!(construct);

        // Must not settle while runtime_configs is still empty and survivor 1 is live.
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(80), &mut construct)
                .await
                .is_err(),
            "chooser must wait for present survivor's runtime config before continuing"
        );

        // Once survivor 1's config arrives (count = 1 < min_initial_workers = 2),
        // chooser construction proceeds instead of hanging indefinitely waiting for 2.
        cfg_tx.send_replace(HashMap::from([(1_u64, ModelRuntimeConfig::default())]));
        let _router = tokio::time::timeout(std::time::Duration::from_secs(5), construct)
            .await
            .expect("chooser with carried minimum must proceed once survivor config arrives")
            .unwrap();

        // Without the carried minimum, chooser construction still waits for 2 workers.
        let uncarried = KvRouter::new_with_worker_role_and_scheduler_load_and_initial_workers(
            endpoint,
            client,
            cfg_rx,
            None,
            16,
            SelectionPolicySource::default(),
            Some(config),
            None,
            None,
            "decode",
            Some("test-model".to_string()),
            0,
            None,
            None,
            SchedulerLoadSender::disabled(parent_token.child_token()),
            parent_token.child_token(),
            false,
            false,
        );
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(100), uncarried)
                .await
                .is_err(),
            "without carried minimum, chooser must still enforce min_initial_workers = 2"
        );
    }
}
