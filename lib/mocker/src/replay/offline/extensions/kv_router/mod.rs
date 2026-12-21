// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::replay::default_selector::{DefaultWorkerSelector, DefaultWorkerSelectorControl};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use dynamo_admission::host::{
    BlockReason, LaneCheck, LaneKey, PolicyClassConfig, PolicyProfile, PolicyQueue, QueueLane,
    QueueMetadata, QueueSnapshot, RecheckScope,
};
use dynamo_kv_events::event::{KvCacheEventData, RouterEvent};
use dynamo_kv_hashing::LocalBlockHash;
use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
use dynamo_kv_hints::KvTransferSourceChoice;
use dynamo_kv_indexer::host::RadixTree;
use dynamo_kv_indexer::host::{
    ApproximateCachePolicyKind, BlockEntry, InlineLowerTierIndexers, LowerTierQueryOptions,
    PruneConfig, PruneManager, ResidencyProjection, ResidencyRoutingSnapshot,
    RoutingDecisionHashes, SessionPrefixIndexer, TieredMatchDetails, apply_prune_removes,
    apply_routing_decision,
};
use dynamo_kv_indexer::host::{KvTransferCandidateSource, KvTransferCandidates};
pub(in crate::replay) use dynamo_kv_router::config::KvRouterConfig as ReplayKvRouterConfig;
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::RouterPluginRegistry;
use dynamo_kv_router::plugins::worker_selection::WorkerCapacity;
use dynamo_kv_router::scheduling::BusyThresholdsExt;
use dynamo_kv_router::tracking_hash::tracking_hash_context;
use dynamo_router_protocol::WorkerType;
use dynamo_router_protocol::identity::RoutingPartitionRef;
use dynamo_router_protocol::session::SessionContext;
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use dynamo_scheduler::host::{
    CacheHitWeights, OverlapAnalysis, OverlapSignals, RoutingConstraints, ScheduleMode,
    SchedulingContext, SchedulingRequest, TrackingHashAlgorithm, TrackingHashContext,
    TrackingHashScope, WorkerCapacityExt, WorkerSelectionInput, WorkerSelector,
};
use dynamo_session_affinity::host::{
    AcquireStep, AffinityError, AffinityLease, AffinityTarget, Hold, SessionAffinity,
    SessionAffinityConfig, subagent_group_affinity_id,
};
use dynamo_slot_tracker::host::{
    ActiveSequencesMultiWorker, BusyRanksExt, PrefillLoadHint, SequenceRequest, WorkerDpRange,
    WorkerLoadProjection,
};
use dynamo_tokens::SequenceHash;
use dynamo_worker_selection::host::CallerHints;
use rustc_hash::FxHashMap;
use tokio::time::Instant;
use uuid::Uuid;

use crate::common::protocols::DirectRequest;
use crate::common::protocols::MockerConfig;
use crate::replay::offline::extensions::kv_events::RouterEventBatch;
use crate::replay::router_shared::{
    ReplayNoopPublisher, ReplayWorkerConfig, replay_cache_owner, replay_cache_owner_hint_source,
    replay_role, replay_router_config, replay_selector_with_seed, replay_slots,
    replay_worker_config, request_cache_salt, salted_request_hashes,
};
use crate::replay::{
    ConversationAffinityConfig, ConversationAffinityMode, ReplayPrefillLoadEstimator,
};
use aisim_core::replay::loadgen::{ReplayRequestHashes, ReplayRequestPayload};
use aisim_core::replay::{
    KvFetchAction, KvHints, Placement, PlacementCacheSample, PlacementDecision, PlacementEffects,
    PlacementPolicy, ProviderSpec, ReplayAdmissionMetadata, WorkerTopology,
};

mod composition;
pub(in crate::replay) use composition::{KvReplayComposition, RoundRobinReplayComposition};

#[derive(Clone, Copy)]
enum KvEventSummary {
    Stored {
        parent_hash: Option<dynamo_kv_hashing::ExternalSequenceBlockHash>,
        start_position: Option<u32>,
        count: usize,
        first: Option<dynamo_kv_hashing::ExternalSequenceBlockHash>,
        last: Option<dynamo_kv_hashing::ExternalSequenceBlockHash>,
    },
    Removed {
        count: usize,
        first: Option<dynamo_kv_hashing::ExternalSequenceBlockHash>,
        last: Option<dynamo_kv_hashing::ExternalSequenceBlockHash>,
    },
    Cleared,
}

impl KvEventSummary {
    fn from_data(data: &dynamo_kv_events::event::KvCacheEventData) -> Self {
        match data {
            dynamo_kv_events::event::KvCacheEventData::Stored(stored) => Self::Stored {
                parent_hash: stored.parent_hash,
                start_position: stored.start_position,
                count: stored.blocks.len(),
                first: stored.blocks.first().map(|block| block.block_hash),
                last: stored.blocks.last().map(|block| block.block_hash),
            },
            dynamo_kv_events::event::KvCacheEventData::Removed(removed) => Self::Removed {
                count: removed.block_hashes.len(),
                first: removed.block_hashes.first().copied(),
                last: removed.block_hashes.last().copied(),
            },
            dynamo_kv_events::event::KvCacheEventData::Cleared => Self::Cleared,
        }
    }
}

struct KvEventLabel {
    worker_id: WorkerId,
    dp_rank: u32,
    event_id: u64,
    summary: KvEventSummary,
}

impl KvEventLabel {
    fn new(event: &RouterEvent) -> Self {
        Self {
            worker_id: event.worker_id,
            dp_rank: event.event.dp_rank,
            event_id: event.event.event_id,
            summary: KvEventSummary::from_data(&event.event.data),
        }
    }
}

impl fmt::Display for KvEventLabel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "worker={} dp_rank={} event_id={} data={}",
            self.worker_id, self.dp_rank, self.event_id, self.summary
        )
    }
}

impl fmt::Display for KvEventSummary {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stored {
                parent_hash,
                start_position,
                count,
                first,
                last,
            } => write!(
                formatter,
                "stored parent={parent_hash:?} start={start_position:?} count={count} first={first:?} last={last:?}"
            ),
            Self::Removed { count, first, last } => write!(
                formatter,
                "removed count={count} first={first:?} last={last:?}"
            ),
            Self::Cleared => formatter.write_str("cleared"),
        }
    }
}

/// Serializable descriptor for the Dynamo-owned KV-router replay provider.
///
/// Keeping this value with the adapter prevents the neutral offline entrypoint
/// from naming or depending on the concrete Router crate.
pub(in crate::replay) fn provider_spec() -> ProviderSpec {
    ProviderSpec {
        provider: "dynamo_kv_router".to_string(),
        config: serde_json::Value::Null,
    }
}

/// Dynamo-owned metadata used by KV-aware placement. AISimulate only defines
/// the neutral admission-metadata contract and never imports Router types.
#[derive(Debug, Default)]
pub(in crate::replay) struct KvReplayMetadata {
    hashes: Option<ReplayRequestHashes>,
    max_output_tokens_override: Option<usize>,
}

impl ReplayAdmissionMetadata for KvReplayMetadata {
    fn from_hashes(hashes: Option<ReplayRequestHashes>) -> Self {
        Self {
            hashes,
            max_output_tokens_override: None,
        }
    }

    fn for_prefill(mut self) -> Self {
        self.max_output_tokens_override = Some(1);
        self
    }

    fn max_output_tokens_override(&self) -> Option<usize> {
        self.max_output_tokens_override
    }

    fn into_hashes(self) -> Option<ReplayRequestHashes> {
        self.hashes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WorkerAdmission {
    uuid: Uuid,
    worker_idx: usize,
    overlap_blocks: u32,
    best_available_overlap_blocks: u32,
    isl_blocks: u32,
    /// Scheduler id of the peer to fetch the prompt prefix from.
    kv_fetch_source: Option<usize>,
}

#[derive(Debug, Default)]
pub(crate) struct RouterEffects {
    admissions: Vec<WorkerAdmission>,
}

/// Internal result of a successful ``admit_request`` call: the chosen
/// worker plus the router's view of prefix-cache overlap, so callers can
/// forward the overlap stats to the traffic accumulator.
#[derive(Debug, Clone, Copy)]
struct AdmitOutcome {
    worker_idx: usize,
    overlap_blocks: u32,
    best_available_overlap_blocks: u32,
    isl_blocks: u32,
    kv_fetch_source: Option<usize>,
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OfflinePendingRequestSnapshot {
    pub(crate) uuid: Uuid,
    pub(crate) expected_output_tokens: Option<u32>,
    pub(crate) overlap_blocks_by_worker: Vec<(usize, u32)>,
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OfflineIndexerSnapshot {
    pub(crate) total_cached_blocks: usize,
    pub(crate) cached_blocks_by_worker: Vec<(usize, usize)>,
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OfflineRouterSnapshot {
    pub(crate) pending: Vec<OfflinePendingRequestSnapshot>,
    pub(crate) active_blocks_by_worker: Vec<(usize, usize)>,
    pub(crate) active_tokens_by_worker: Vec<(usize, usize)>,
    pub(crate) indexer: OfflineIndexerSnapshot,
}

struct SyncReplayIndexer {
    block_size: u32,
    tree: RadixTree,
    /// Non-device (for example cluster-shared G2 `HostPinned`) residency,
    /// allocated on the first lower-tier event so G1-only replays pay nothing.
    /// Events are applied on the replay's thread.
    lower_tier: Option<InlineLowerTierIndexers>,
    /// Disaggregated decode placement never observes KV events, so its tree
    /// stays empty and hashing a prompt to query it would be wasted work.
    has_indexed_events: bool,
    /// Logical lineage uses the production index, while residency remains in `tree`.
    session_prefix_index: Option<SessionPrefixIndexer>,
    /// Whether lookups keep the matched chain that KV fetch hints need.
    retain_kv_transfer_chain: bool,
    /// Set for production's approximate primary index (`use_kv_events=false`).
    approximate: Option<ApproximateRetention>,
    /// Ranks whose KVCR-owned residency has been seen. Each has one cache owner
    /// ([`replay_cache_owner`]) that lasts until the worker's removal is finalized.
    cache_owned_ranks: BTreeSet<WorkerWithDpRank>,
    routing_snapshot: Option<Arc<ResidencyRoutingSnapshot>>,
}

/// TTL retention of production's approximate primary index: the router indexes
/// its own routing decisions instead of engine KV events, and each block expires
/// `router_ttl_secs` after the latest decision that stored it.
struct ApproximateRetention {
    config: PruneConfig,
    /// One set of timers per worker, created at its first decision and dropped
    /// with the worker, as production's `WorkerPruneManager` keeps them.
    timers: BTreeMap<WorkerWithDpRank, PruneManager<BlockEntry>>,
    next_event_id: u64,
}

impl SyncReplayIndexer {
    fn new(block_size: u32) -> Self {
        Self {
            block_size,
            tree: RadixTree::new(),
            lower_tier: None,
            has_indexed_events: false,
            session_prefix_index: None,
            retain_kv_transfer_chain: false,
            approximate: None,
            cache_owned_ranks: BTreeSet::new(),
            routing_snapshot: None,
        }
    }

    /// Project every cache owner to its rank, and let those of `routable` workers
    /// serve KV fetch hints, as the live router's snapshot of a KV state agent does.
    fn refresh_cache_owner_routing(&mut self, routable: impl Fn(WorkerId) -> bool) {
        if self.cache_owned_ranks.is_empty() && self.lower_tier.is_none() {
            return;
        }
        let owners = || {
            self.cache_owned_ranks
                .iter()
                .map(|&worker| (replay_cache_owner(worker), worker))
        };
        let projection =
            ResidencyProjection::new(owners()).expect("each replay rank has its own cache owner");
        let sources = owners()
            .filter(|(_, worker)| routable(worker.worker_id))
            .map(|(owner, worker)| (owner, replay_cache_owner_hint_source(), Some(worker)));
        let snapshot = ResidencyRoutingSnapshot::new(projection, sources);
        self.routing_snapshot = Some(Arc::new(snapshot.clone()));
        self.lower_tier().set_residency_routing_snapshot(snapshot);
    }

    fn lower_tier(&mut self) -> &mut InlineLowerTierIndexers {
        self.lower_tier.get_or_insert_default()
    }

    /// Store a routing decision's prompt blocks on `worker` and restart their
    /// TTL at `now`, as production's approximate index does.
    fn record_routing_decision(
        &mut self,
        worker: WorkerWithDpRank,
        local_hashes: Vec<LocalBlockHash>,
        now: Instant,
    ) -> Result<()> {
        let Some(approximate) = &mut self.approximate else {
            return Ok(());
        };
        if local_hashes.is_empty() {
            return Ok(());
        }
        let hashes = RoutingDecisionHashes::from_local_hashes(local_hashes);
        let entries = apply_routing_decision(
            &mut self.tree,
            worker,
            &hashes.local_hashes,
            &hashes.sequence_hashes,
            &mut approximate.next_event_id,
        )
        .context("failed to record a replay routing decision")?;
        approximate
            .timers
            .entry(worker)
            .or_insert_with(|| PruneManager::with_bucket_origin(approximate.config.clone(), now))
            .insert_at(entries, now);
        self.has_indexed_events = true;
        Ok(())
    }

    /// Remove every approximate block whose TTL bucket ended by `now`, as
    /// production's prune task does.
    fn expire_routing_decisions(&mut self, now: Instant) {
        let Some(approximate) = &mut self.approximate else {
            return;
        };
        let expired = approximate
            .timers
            .values_mut()
            .flat_map(|timers| timers.pop_expired(now))
            .collect();
        apply_prune_removes(&mut self.tree, expired, &mut approximate.next_event_id);
    }

    fn find_matches_for_request(
        &self,
        tokens: &[u32],
        lora_name: Option<&str>,
    ) -> TieredMatchDetails {
        if !self.has_indexed_events {
            return TieredMatchDetails::default();
        }
        let sequence = compute_block_hash_for_seq(
            tokens,
            self.block_size,
            BlockHashOptions {
                lora_name,
                ..Default::default()
            },
        );
        self.find_matches_for_hashes(sequence)
    }

    fn find_matches_for_hashes(&self, sequence: Vec<LocalBlockHash>) -> TieredMatchDetails {
        let retain = self.retain_kv_transfer_chain;
        // Routing refresh allocates the registry before any lower-tier event arrives.
        let Some(lower_tier) = self
            .lower_tier
            .as_ref()
            .filter(|lower_tier| !lower_tier.is_empty())
        else {
            return TieredMatchDetails {
                device: self
                    .tree
                    .find_match_details_with_options(sequence, false, retain),
                lower_tier: Default::default(),
            };
        };
        let device = self
            .tree
            .find_match_details_with_options(sequence.clone(), false, retain);
        let lower_tier = lower_tier.query(
            &sequence,
            &device,
            LowerTierQueryOptions {
                retain_kv_transfer_chain: retain,
            },
        );
        TieredMatchDetails { device, lower_tier }
    }

    /// Applies a batch in order, so later placements observe the whole batch.
    fn apply_events(&mut self, events: Vec<RouterEvent>) -> Result<()> {
        for event in events {
            let label = KvEventLabel::new(&event);
            self.has_indexed_events = true;
            if event.storage_tier.is_gpu() {
                // The synchronous physical update must succeed before logical lineage advances.
                // Clone only when opted in; events may already be delayed by the replay clock.
                let session_event = self.session_prefix_index.as_ref().map(|_| event.clone());
                self.tree
                    .apply_event(event)
                    .with_context(|| format!("failed to apply replay KV event {label}"))?;
                if let Some(event) = session_event {
                    self.apply_session_event(&event);
                }
                continue;
            }
            self.lower_tier()
                .apply_event(event)
                .with_context(|| format!("failed to apply replay KV event {label}"))?;
        }
        Ok(())
    }

    #[cfg(test)]
    fn apply_event(&mut self, event: RouterEvent) -> Result<()> {
        self.apply_events(vec![event])
    }

    fn remove_worker(&mut self, worker_id: WorkerId) -> Result<()> {
        self.tree.remove_worker(worker_id);
        if let Some(approximate) = &mut self.approximate {
            approximate
                .timers
                .retain(|worker, _| worker.worker_id != worker_id);
        }
        if let Some(index) = &self.session_prefix_index {
            index.clear_worker_id_frontiers(worker_id);
        }
        let owned: Vec<_> = self
            .cache_owned_ranks
            .extract_if(.., |worker| worker.worker_id == worker_id)
            .collect();
        if let Some(lower_tier) = &mut self.lower_tier {
            lower_tier.remove_worker(worker_id);
            // `remove_worker` drops only worker-owned residency.
            for &worker in &owned {
                lower_tier
                    .clear_cache_owner(worker, replay_cache_owner(worker))
                    .with_context(|| {
                        format!("failed to clear the replay cache owner of {worker:?}")
                    })?;
            }
        }
        Ok(())
    }

    fn apply_session_event(&self, event: &RouterEvent) {
        let Some(index) = &self.session_prefix_index else {
            return;
        };
        let worker = WorkerWithDpRank::new(event.worker_id, event.event.dp_rank);
        match &event.event.data {
            KvCacheEventData::Stored(stored) => {
                if let Some(session_id) = &event.session_id {
                    let hashes = stored
                        .blocks
                        .iter()
                        .map(|block| block.block_hash)
                        .collect::<Vec<_>>();
                    if let Err(error) = index.update_session_from_stored_blocks(
                        session_id,
                        worker,
                        stored.parent_hash,
                        &hashes,
                    ) {
                        // As in the live router, incomplete attribution must not fail routing.
                        tracing::warn!(%error, %session_id, ?worker, "failed to record stored session blocks");
                    }
                }
            }
            KvCacheEventData::Removed(removed) => {
                index.update_session_from_removed_blocks(worker, &removed.block_hashes);
            }
            KvCacheEventData::Cleared => {
                index.clear_worker_frontiers(worker);
            }
        }
    }

    #[cfg(test)]
    fn debug_snapshot(&self) -> OfflineIndexerSnapshot {
        let mut blocks_by_worker = HashMap::<usize, usize>::new();
        for event in self.tree.dump_tree_as_events() {
            *blocks_by_worker
                .entry(event.worker_id as usize)
                .or_default() += 1;
        }
        let mut cached_blocks_by_worker = blocks_by_worker.into_iter().collect::<Vec<_>>();
        cached_blocks_by_worker.sort_unstable_by_key(|(worker_id, _)| *worker_id);

        OfflineIndexerSnapshot {
            total_cached_blocks: self.tree.current_size(),
            cached_blocks_by_worker,
        }
    }
}

struct PendingRequest {
    uuid: Uuid,
    token_seq: Option<Vec<SequenceHash>>,
    isl_tokens: usize,
    /// Tiered overlap scored by the configured router (G1 plus weighted G2 hits).
    overlap: OverlapSignals,
    track_prefill_tokens: bool,
    expected_output_tokens: Option<u32>,
    priority_jump: f64,
    strict_priority: u32,
    policy_class: Option<String>,
    session_id: Option<String>,
    /// Authored local hashes for affinity refresh, session-prefix lookup and the
    /// approximate index's routing decision.
    /// Active-load hashes can be keyed/randomized, so cannot substitute for these.
    block_hashes: Option<Vec<LocalBlockHash>>,
    affinity_id: Option<String>,
    affinity_hold: Option<Hold>,
    /// From arrival: unlike production, replay never refreshes a queued request's candidates.
    kv_transfer_candidates: Option<KvTransferCandidates>,
}

impl PendingRequest {
    fn request_id(&self) -> String {
        self.uuid.to_string()
    }

    /// Build the selector input, moving `token_seq` and the KV fetch candidates
    /// into it; callers that still need them take them back from the result.
    fn scheduling_request(
        &mut self,
        worker_loads: FxHashMap<WorkerWithDpRank, WorkerLoadProjection>,
    ) -> SchedulingRequest {
        SchedulingRequest {
            mode: ScheduleMode::Tracked {
                request_id: self.request_id(),
            },
            token_seq: self.token_seq.take(),
            isl_tokens: self.isl_tokens,
            overlap: std::mem::take(&mut self.overlap),
            kv_transfer_candidates: self.kv_transfer_candidates.take(),
            retain_kv_transfer_chain: false,
            worker_loads,
            track_prefill_tokens: self.track_prefill_tokens,
            router_config_override: None,
            caller_hints: CallerHints {
                expected_output_tokens: self.expected_output_tokens,
                priority_jump: self.priority_jump,
                strict_priority: self.strict_priority,
            },
            policy_class: self.policy_class.clone(),
            session_context: self
                .session_id
                .clone()
                .map(|session_id| SessionContext::new(session_id, None, None, None)),
            affinity_target: self.affinity_hold.as_ref().and_then(Hold::target),
            pinned_worker: self
                .affinity_hold
                .as_ref()
                .and_then(Hold::target)
                .and_then(|target| {
                    target
                        .dp_rank
                        .map(|rank| WorkerWithDpRank::new(target.worker_id, rank))
                }),
            allowed_worker_ids: None,
            routing_constraints: RoutingConstraints::default(),
            shared_cache_hits: None,
            resp_tx: None,
        }
    }
}

pub(crate) struct OfflineReplayRouter {
    config: KvRouterConfig,
    block_size: u32,
    dp_size: u32,
    profile: PolicyProfile,
    worker_config_template: ReplayWorkerConfig,
    workers_with_configs: HashMap<WorkerId, ReplayWorkerConfig>,
    slots: Arc<ActiveSequencesMultiWorker<ReplayNoopPublisher>>,
    selector: DefaultWorkerSelector,
    pending: PolicyQueue<PendingRequest>,
    indexer: SyncReplayIndexer,
    prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
    decay_time_epoch: Instant,
    tracking_hash: TrackingHashContext,
    /// Simulated delay before KV events reach the indexer; `0.0` applies them synchronously.
    /// Completions never lag: a live router learns them in-band on the response path.
    kv_event_lag_ms: f64,
    /// Lagged KV event batches in arrival order, keyed by the replay time they become visible.
    lagged_kv_events: VecDeque<(f64, Vec<RouterEvent>)>,
    affinity: Option<(ConversationAffinityConfig, SessionAffinity)>,
    affinity_waiting: VecDeque<PendingRequest>,
    affinity_staged: HashMap<Uuid, (Hold, AffinityTarget)>,
    affinity_active: HashMap<Uuid, AffinityLease>,
    needs_drain: bool,
    /// Fixed at startup, like production's index; see `new_with_selector_seed`.
    kv_transfer_chain_supported: bool,
    /// The role computes KV copy sources, as resolved for the live router.
    sends_kv_fetch_hints: bool,
    kv_transfer_gate_warned: bool,
}

pub(in crate::replay) struct KvRouterPlacement {
    router: OfflineReplayRouter,
}

impl KvRouterPlacement {
    pub(in crate::replay) fn new_with_selector_seed(
        args: &MockerConfig,
        router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
        topology: &[WorkerTopology],
        selector_seed: Option<u64>,
        worker_type: WorkerType,
        router_plugins: Option<&RouterPluginRegistry>,
    ) -> Result<Self> {
        // Composition checks that `topology[i]` is worker `i`.
        let router_hints: Vec<bool> = topology.iter().map(|worker| worker.router_hint).collect();
        let router = OfflineReplayRouter::new_with_selector_seed(
            args,
            router_config,
            prefill_load_estimator,
            &router_hints,
            selector_seed,
            worker_type,
            router_plugins,
        )?;
        Ok(Self { router })
    }

    pub(in crate::replay) fn with_kv_event_lag_ms(mut self, lag_ms: f64) -> Result<Self> {
        self.router.set_kv_event_lag_ms(lag_ms)?;
        Ok(self)
    }

    fn with_conversation_affinity(
        mut self,
        config: Option<ConversationAffinityConfig>,
    ) -> Result<Self> {
        if let Some(config) = config {
            config.validate()?;
            self.router.affinity = Some((
                config,
                SessionAffinity::with_manual_clock(
                    SessionAffinityConfig::new(Duration::from_secs_f64(config.ttl_seconds)),
                    self.router.decay_time_epoch,
                )?,
            ));
        }
        Ok(self)
    }

    /// Runtime parameter handle for this placement's worker selector.
    pub(in crate::replay) fn selector_control(&self) -> DefaultWorkerSelectorControl {
        self.router.selector.runtime_control()
    }

    fn placement(&self, admission: WorkerAdmission) -> Placement {
        Placement {
            request_id: admission.uuid,
            scheduler_id: admission.worker_idx,
            placement_replica_id: None,
            kv_hints: admission
                .kv_fetch_source
                .map(|source_scheduler_id| KvHints {
                    fetch: KvFetchAction {
                        source_scheduler_id,
                    },
                }),
            reported_overlap_tokens: admission.overlap_blocks as usize
                * self.router.block_size as usize,
            cache_sample: Some(PlacementCacheSample {
                overlap_blocks: admission.overlap_blocks,
                best_available_overlap_blocks: admission.best_available_overlap_blocks,
                isl_blocks: admission.isl_blocks,
            }),
        }
    }

    fn placements(&self, admissions: Vec<WorkerAdmission>) -> Vec<Placement> {
        admissions
            .into_iter()
            .map(|admission| self.placement(admission))
            .collect()
    }
}

trait PlacementRequestView {
    fn metadata(&self) -> &DirectRequest;
    fn input_length(&self) -> usize;
    fn prompt_tokens_for_placement(&self) -> Result<Cow<'_, [u32]>>;
}

impl PlacementRequestView for DirectRequest {
    fn metadata(&self) -> &DirectRequest {
        self
    }

    fn input_length(&self) -> usize {
        self.tokens.len()
    }

    fn prompt_tokens_for_placement(&self) -> Result<Cow<'_, [u32]>> {
        if !self.prompt_tokens_are_placement_safe() {
            return Err(anyhow!(
                "Dynamo KV Router placement requires authored prompt token IDs or replay hashes; length-only execution tokens are not valid KV identities"
            ));
        }
        Ok(Cow::Borrowed(&self.tokens))
    }
}

impl PlacementRequestView for ReplayRequestPayload {
    fn metadata(&self) -> &DirectRequest {
        self.metadata()
    }

    fn input_length(&self) -> usize {
        self.input_length()
    }

    fn prompt_tokens_for_placement(&self) -> Result<Cow<'_, [u32]>> {
        if !self.metadata().prompt_tokens_are_placement_safe() {
            return Err(anyhow!(
                "Dynamo KV Router placement requires authored prompt token IDs or replay hashes; length-only execution tokens are not valid KV identities"
            ));
        }
        match self.materialized_tokens() {
            Some(tokens) => Ok(Cow::Borrowed(tokens)),
            None => Ok(Cow::Owned(ReplayRequestPayload::prompt_tokens(self))),
        }
    }
}

impl<Request: PlacementRequestView> PlacementPolicy<Request> for KvRouterPlacement {
    type Metadata = KvReplayMetadata;
    type Observation = RouterEventBatch;

    fn place(
        &mut self,
        request: &Request,
        metadata: Self::Metadata,
        session_id: Option<String>,
        now_ms: f64,
    ) -> Result<PlacementEffects> {
        let request_metadata = request.metadata();
        let effective_max_output_tokens = request_metadata.effective_max_output_tokens();
        let max_output_tokens = metadata
            .max_output_tokens_override()
            .map_or(effective_max_output_tokens, |override_tokens| {
                effective_max_output_tokens.min(override_tokens)
            });
        let request_id = request_metadata
            .uuid
            .ok_or_else(|| anyhow!("KV placement requires a request UUID"))?;
        let admissions = self
            .router
            .on_compact_request_arrival_for_session(
                request,
                max_output_tokens,
                metadata.into_hashes(),
                session_id,
                now_ms,
            )?
            .admissions;
        let mut decision = PlacementDecision::Queued;
        let mut released = Vec::with_capacity(admissions.len().saturating_sub(1));
        for admission in admissions {
            let placement = self.placement(admission);
            if placement.request_id == request_id {
                decision = PlacementDecision::Immediate(placement);
            } else {
                released.push(placement);
            }
        }
        Ok(PlacementEffects { decision, released })
    }

    fn observe(&mut self, observation: RouterEventBatch, now_ms: f64) -> Result<Vec<Placement>> {
        let effects = self.router.on_kv_events_at(observation.0, now_ms)?;
        Ok(self.placements(effects.admissions))
    }

    fn dispatch_committed(&mut self, request_id: Uuid, now_ms: f64) -> Result<()> {
        self.router.advance_affinity_clock(now_ms)?;
        let Some((_, table)) = &self.router.affinity else {
            return Ok(());
        };
        if let Some((hold, target)) = self.router.affinity_staged.remove(&request_id) {
            self.router
                .affinity_active
                .insert(request_id, table.commit(hold, target)?);
        }
        Ok(())
    }

    fn dispatch_aborted(&mut self, request_id: Uuid, now_ms: f64) -> Result<()> {
        self.router.advance_affinity_clock(now_ms)?;
        self.router.affinity_staged.remove(&request_id);
        self.router.affinity_active.remove(&request_id);
        self.router.needs_drain |= self
            .router
            .slots
            .free(&request_id.to_string(), self.router.decay_now(now_ms))?
            .is_applied();
        Ok(())
    }

    fn advance_clock(&mut self, now_ms: f64) -> Result<Vec<Placement>> {
        if self.router.affinity.is_none() && !self.router.needs_drain {
            return Ok(Vec::new());
        }
        self.router.apply_due_kv_events(now_ms)?;
        self.router.advance_affinity_clock(now_ms)?;
        let waiting = std::mem::take(&mut self.router.affinity_waiting);
        let mut admissions = Vec::new();
        for mut request in waiting {
            if self.router.acquire_affinity(&mut request)? {
                if let Some(hashes) = &request.block_hashes {
                    let tiered = self.router.indexer.find_matches_for_hashes(hashes.clone());
                    request.overlap = OverlapAnalysis::new(
                        &CacheHitWeights::from(&self.router.config),
                        self.router.block_size,
                        &tiered,
                    )
                    .signals();
                    request.kv_transfer_candidates = tiered.into_kv_transfer_candidates();
                }
                let effects = self.router.enqueue_or_admit(request, now_ms)?;
                admissions.extend(effects.admissions);
            } else {
                self.router.affinity_waiting.push_back(request);
            }
        }
        if self.router.needs_drain {
            admissions.extend(self.router.drain_pending(self.router.decay_now(now_ms))?);
        }
        Ok(self.placements(admissions))
    }

    fn cancel_pending(&mut self, request_id: Uuid) -> bool {
        self.router.cancel_pending(request_id)
    }

    fn request_terminal(&mut self, request_id: Uuid, now_ms: f64) -> Result<Vec<Placement>> {
        let effects = self.router.on_request_completed(request_id, now_ms)?;
        Ok(self.placements(effects.admissions))
    }

    fn prefill_completed(&mut self, request_id: Uuid, now_ms: f64) -> Result<Vec<Placement>> {
        let effects = self.router.on_prefill_completed(request_id, now_ms)?;
        Ok(self.placements(effects.admissions))
    }

    fn pending_count(&self) -> usize {
        self.router.pending_count()
    }

    fn worker_ready(&mut self, worker: WorkerTopology, _now_ms: f64) -> Result<Vec<Placement>> {
        self.router
            .add_worker(worker.worker_id, worker.router_hint)?;
        Ok(Vec::new())
    }

    fn worker_draining(&mut self, worker: WorkerTopology, _now_ms: f64) -> Result<Vec<Placement>> {
        self.router.remove_worker(worker.worker_id)?;
        Ok(Vec::new())
    }

    fn worker_removed(&mut self, worker: WorkerTopology, _now_ms: f64) -> Result<Vec<Placement>> {
        self.router.finalize_worker_removal(worker.worker_id)?;
        Ok(Vec::new())
    }

    fn topology_settled(&mut self, now_ms: f64) -> Result<Vec<Placement>> {
        let effects = self.router.on_topology_changed(now_ms)?;
        Ok(self.placements(effects.admissions))
    }
}

impl OfflineReplayRouter {
    #[cfg(test)]
    pub(crate) fn new(
        args: &MockerConfig,
        router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
        num_workers: usize,
    ) -> Result<Self> {
        Self::new_with_selector_seed(
            args,
            router_config,
            prefill_load_estimator,
            &vec![false; num_workers],
            None,
            WorkerType::Aggregated,
            None,
        )
    }

    /// Worker `i` takes KV fetch hints when `router_hints[i]` is set and the role's policies
    /// send them. It is then also their source, unless its ranks have cache owners. A worker-selection policy the router config selects for
    /// `worker_type` resolves from `router_plugins`.
    pub(crate) fn new_with_selector_seed(
        args: &MockerConfig,
        router_config: Option<KvRouterConfig>,
        prefill_load_estimator: Option<ReplayPrefillLoadEstimator>,
        router_hints: &[bool],
        selector_seed: Option<u64>,
        worker_type: WorkerType,
        router_plugins: Option<&RouterPluginRegistry>,
    ) -> Result<Self> {
        let config = replay_router_config(args, router_config);
        let mut indexer = SyncReplayIndexer::new(args.block_size as u32);
        if config.enable_session_prefix_index {
            config.validate().map_err(anyhow::Error::msg)?;
            indexer.session_prefix_index = Some(SessionPrefixIndexer::new());
        }
        let tracking_hash = tracking_hash_context(&config)?;
        let worker_config_template = replay_worker_config(args);
        let workers_with_configs = router_hints
            .iter()
            .enumerate()
            .map(|(worker_id, &router_hint)| {
                (
                    worker_id as WorkerId,
                    worker_config_template.with_router_hint(router_hint),
                )
            })
            .collect();
        let slots = replay_slots(args, &workers_with_configs);
        let selector =
            replay_selector_with_seed(&config, worker_type, router_plugins, selector_seed)?;
        // As in production: the KV index exists only when the startup policy or one of
        // the role's configured hint policies reads it (a later retune keeps the index
        // it started with), and the role sends KV fetch hints when one of them reads
        // copy sources.
        let role = replay_role(&config, worker_type, router_plugins, &selector)?;
        let reads_kv_index = role.inputs.reads_kv_index();
        // A default hint policy starts no index, so its copy sources need the index the
        // selection reads to retain the chain.
        let kv_transfer_chain_supported =
            reads_kv_index && config.supports_kv_transfer_chain_retention();
        // Replay feeds no decode-pool KV events to the router (see `RouterEventObservation`),
        // so a decode role has no copy sources to compute.
        let sends_kv_fetch_hints = role.computes_copy_sources && worker_type != WorkerType::Decode;
        if !config.use_kv_events {
            config.validate().map_err(anyhow::Error::msg)?;
            anyhow::ensure!(
                config.router_approximate_cache_policy == ApproximateCachePolicyKind::Ttl,
                "offline replay models the approximate index's ttl retention, not {}",
                config.router_approximate_cache_policy
            );
            if reads_kv_index {
                indexer.approximate = Some(ApproximateRetention {
                    config: PruneConfig {
                        ttl: Duration::from_secs_f64(config.router_ttl_secs),
                    },
                    timers: BTreeMap::new(),
                    next_event_id: 0,
                });
            }
        }
        let profile = config
            .configured_policy_profile()
            .map_err(anyhow::Error::from)?;

        let mut router = Self {
            config,
            block_size: args.block_size as u32,
            dp_size: args.dp_size.max(1),
            profile: profile.clone(),
            worker_config_template,
            workers_with_configs,
            slots,
            selector,
            pending: PolicyQueue::new(&profile),
            indexer,
            prefill_load_estimator,
            // This is only a base Instant for converting replay `now_ms` values into
            // synthetic `Instant`s. All subsequent decay/accounting uses virtual replay
            // time derived from this epoch, not wall-clock progression.
            decay_time_epoch: Instant::now(),
            tracking_hash,
            kv_event_lag_ms: 0.0,
            lagged_kv_events: VecDeque::new(),
            affinity: None,
            affinity_waiting: VecDeque::new(),
            affinity_staged: HashMap::new(),
            affinity_active: HashMap::new(),
            needs_drain: false,
            kv_transfer_chain_supported,
            sends_kv_fetch_hints,
            kv_transfer_gate_warned: false,
        };
        router.refresh_kv_transfer_chain();
        router.refresh_cache_owners();
        Ok(router)
    }

    fn advance_affinity_clock(&self, now_ms: f64) -> Result<()> {
        if let Some((_, table)) = &self.affinity {
            table.advance_clock(self.decay_now(now_ms))?;
        }
        Ok(())
    }

    fn affinity_id(
        &self,
        request: &DirectRequest,
        session: Option<&str>,
    ) -> Result<Option<String>> {
        let Some((config, _)) = &self.affinity else {
            return Ok(None);
        };
        let agentic = request
            .replay_context
            .as_ref()
            .and_then(|context| context.agentic.as_ref());
        let session = agentic
            .map(|identity| identity.conversation_id.as_str())
            .or(session)
            .filter(|id| !id.trim().is_empty())
            .context("conversation affinity requires a session identity")?;
        let play = agentic.map(|identity| identity.play_id.as_str());
        let key = match config.mode {
            ConversationAffinityMode::Session => {
                serde_json::to_string(&("session", play, session))?
            }
            ConversationAffinityMode::SiblingGroup => {
                let lineage = agentic
                    .and_then(|identity| identity.lineage.as_ref())
                    .context("sibling affinity requires unambiguous conversation lineage")?;
                anyhow::ensure!(
                    lineage.schema == aisim_core::replay::AGENTIC_CONVERSATION_LINEAGE_SCHEMA_V1
                        && !lineage.root_conversation_id.is_empty(),
                    "unsupported conversation lineage"
                );
                serde_json::to_string(&(
                    if lineage.parent_conversation_id.is_some() {
                        "siblings"
                    } else {
                        "root"
                    },
                    play,
                    &lineage.root_conversation_id,
                    lineage.parent_conversation_id.as_deref().unwrap_or(session),
                ))?
            }
        };
        Ok(Some(subagent_group_affinity_id(&key)))
    }

    fn acquire_affinity(&self, request: &mut PendingRequest) -> Result<bool> {
        if let (Some((_, table)), Some(id)) = (&self.affinity, &request.affinity_id) {
            match table.try_acquire(id, None) {
                Ok(AcquireStep::Held(hold)) => request.affinity_hold = Some(hold),
                Ok(AcquireStep::Wait(_)) => return Ok(false),
                Err(AffinityError::ResourceExhausted(_)) => {
                    tracing::debug!(
                        session_id = id,
                        "Affinity table full; routing without session affinity"
                    );
                }
                Err(error) => return Err(error.into()),
            }
        }
        Ok(true)
    }

    pub(crate) fn set_kv_event_lag_ms(&mut self, lag_ms: f64) -> Result<()> {
        if !lag_ms.is_finite() || lag_ms < 0.0 {
            return Err(anyhow!(
                "kv_event_lag_ms must be finite and non-negative, got {lag_ms}"
            ));
        }
        self.kv_event_lag_ms = lag_ms;
        Ok(())
    }

    /// Apply, in arrival order, every lagged KV event batch visible at `now_ms`, then expire the
    /// approximate index's routing decisions whose TTL has passed. Neither changes load, so this
    /// never admits queued requests on its own.
    fn apply_due_kv_events(&mut self, now_ms: f64) -> Result<()> {
        while let Some((_, events)) = self
            .lagged_kv_events
            .pop_front_if(|(visible_ms, _)| *visible_ms <= now_ms)
        {
            self.on_kv_events(events)?;
        }
        self.indexer
            .expire_routing_decisions(self.decay_now(now_ms));
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn on_request_arrival(
        &mut self,
        request: &DirectRequest,
        replay_hashes: Option<ReplayRequestHashes>,
        now_ms: f64,
    ) -> Result<RouterEffects> {
        self.on_request_arrival_for_session(request, replay_hashes, None, now_ms)
    }

    #[cfg(test)]
    pub(crate) fn on_request_arrival_for_session(
        &mut self,
        request: &DirectRequest,
        replay_hashes: Option<ReplayRequestHashes>,
        session_id: Option<String>,
        now_ms: f64,
    ) -> Result<RouterEffects> {
        self.on_compact_request_arrival_for_session(
            request,
            request.effective_max_output_tokens(),
            replay_hashes,
            session_id,
            now_ms,
        )
    }

    fn on_compact_request_arrival_for_session<Request: PlacementRequestView>(
        &mut self,
        request: &Request,
        max_output_tokens: usize,
        replay_hashes: Option<ReplayRequestHashes>,
        session_id: Option<String>,
        now_ms: f64,
    ) -> Result<RouterEffects> {
        self.apply_due_kv_events(now_ms)?;
        self.advance_affinity_clock(now_ms)?;
        let mut pending =
            self.build_pending_request(request, max_output_tokens, replay_hashes, session_id)?;
        if !self.acquire_affinity(&mut pending)? {
            self.affinity_waiting.push_back(pending);
            return Ok(RouterEffects::default());
        }
        self.enqueue_or_admit(pending, now_ms)
    }

    fn enqueue_or_admit(
        &mut self,
        mut pending: PendingRequest,
        now_ms: f64,
    ) -> Result<RouterEffects> {
        let decay_now = self.decay_now(now_ms);
        let class_index = self
            .profile
            .resolve_class_index(pending.policy_class.as_deref())
            .map_err(dynamo_scheduler::host::KvSchedulerError::from)?;
        let class = self.profile.class(class_index);
        let should_queue = class.queueing_enabled()
            && (self.pending.has_backlog(class_index)
                || Self::request_workers_busy(
                    &self.slots.project_worker_loads(None, decay_now),
                    &self.workers_with_configs,
                    class,
                    &pending,
                ));

        if should_queue {
            let snapshot = self.snapshot_for(&mut pending);
            let metadata = QueueMetadata {
                class_index,
                snapshot,
                due_at: None,
                // Replay requests carry no explicit deadline. A class budget counts from the
                // virtual time the request reaches the scheduler, as the live router counts it
                // from scheduler ingress, after any affinity wait.
                class_due_at: class.slo_ttft_due_at(decay_now),
                arrival_offset_secs: now_ms.max(0.0) / 1000.0,
                lane_key: None,
            };
            let priority_jump = pending.priority_jump;
            let strict_priority = pending.strict_priority;
            // As in the live router, a session's requests wait in their own lane, so a
            // session bound to a busy rank holds only itself; a sessionless request bound to a
            // rank by its affinity hold waits in that rank's lane.
            let lane = match pending.session_id.as_deref() {
                Some(session) => QueueLane::Keyed(LaneKey::new(session)),
                None => pending
                    .affinity_hold
                    .as_ref()
                    .and_then(Hold::target)
                    .and_then(|target| {
                        target
                            .dp_rank
                            .map(|rank| WorkerWithDpRank::new(target.worker_id, rank))
                    })
                    .map_or(QueueLane::Shared, QueueLane::Exact),
            };
            self.pending
                .enqueue_with_due_at(
                    metadata,
                    self.workers_with_configs
                        .len()
                        .saturating_mul(self.dp_size as usize),
                    priority_jump,
                    strict_priority,
                    lane,
                    pending,
                )
                .map_err(|(rejection, _)| anyhow::Error::new(rejection))?;
            self.needs_drain |= self.affinity.is_some();
            return Ok(RouterEffects::default());
        }

        let uuid = pending.uuid;
        let outcome = self.admit_request(pending, decay_now)?;
        Ok(RouterEffects {
            admissions: vec![WorkerAdmission {
                uuid,
                worker_idx: outcome.worker_idx,
                overlap_blocks: outcome.overlap_blocks,
                best_available_overlap_blocks: outcome.best_available_overlap_blocks,
                isl_blocks: outcome.isl_blocks,
                kv_fetch_source: outcome.kv_fetch_source,
            }],
        })
    }

    pub(crate) fn on_kv_events_at(
        &mut self,
        events: Vec<RouterEvent>,
        now_ms: f64,
    ) -> Result<RouterEffects> {
        if !self.config.use_kv_events {
            // Production's router does not subscribe to engine KV events.
            return Ok(RouterEffects::default());
        }
        if self.kv_event_lag_ms == 0.0 {
            return self.on_kv_events(events);
        }
        self.apply_due_kv_events(now_ms)?;
        self.lagged_kv_events
            .push_back((now_ms + self.kv_event_lag_ms, events));
        Ok(RouterEffects::default())
    }

    pub(crate) fn on_kv_events(&mut self, events: Vec<RouterEvent>) -> Result<RouterEffects> {
        self.indexer.apply_events(events)?;
        Ok(RouterEffects::default())
    }

    /// With `kvcr.local_g2`, each rank has a cache owner from the time its worker joins until
    /// the worker's state is dropped. The owners of routable workers are the KV fetch sources,
    /// as behind a live KV state agent.
    fn refresh_cache_owners(&mut self) {
        if !self.worker_config_template.is_cache_owned() {
            return;
        }
        let dp_size = self.dp_size;
        let ranks = self.workers_with_configs.keys().flat_map(|&worker_id| {
            (0..dp_size).map(move |dp_rank| WorkerWithDpRank::new(worker_id, dp_rank))
        });
        self.indexer.cache_owned_ranks.extend(ranks);
        let workers = &self.workers_with_configs;
        self.indexer
            .refresh_cache_owner_routing(|worker_id| workers.contains_key(&worker_id));
    }

    pub(crate) fn on_prefill_completed(
        &mut self,
        uuid: Uuid,
        now_ms: f64,
    ) -> Result<RouterEffects> {
        self.apply_due_kv_events(now_ms)?;
        let decay_now = self.decay_now(now_ms);
        self.slots
            .mark_prefill_completed(&uuid.to_string(), decay_now)
            .map_err(anyhow::Error::from)?;
        Ok(RouterEffects {
            admissions: self.drain_pending(decay_now)?,
        })
    }

    pub(crate) fn on_request_completed(
        &mut self,
        uuid: Uuid,
        now_ms: f64,
    ) -> Result<RouterEffects> {
        self.apply_due_kv_events(now_ms)?;
        let decay_now = self.decay_now(now_ms);
        self.advance_affinity_clock(now_ms)?;
        self.affinity_staged.remove(&uuid);
        self.affinity_active.remove(&uuid);
        self.slots
            .free(&uuid.to_string(), decay_now)
            .map_err(anyhow::Error::from)?;
        Ok(RouterEffects {
            admissions: self.drain_pending(decay_now)?,
        })
    }

    /// Cancel a request that has not yet been assigned to a worker.
    pub(crate) fn cancel_pending(&mut self, uuid: Uuid) -> bool {
        let before = self.pending_count();
        self.affinity_waiting.retain(|request| request.uuid != uuid);
        self.pending.retain(|request| request.uuid != uuid);
        self.pending_count() != before
    }

    pub(crate) fn pending_count(&self) -> usize {
        self.pending.pending_count() + self.affinity_waiting.len()
    }

    /// Register a new worker with the router without disturbing existing slot state.
    /// `router_hint` is as in [`Self::new_with_selector_seed`].
    pub(crate) fn add_worker(&mut self, worker_id: usize, router_hint: bool) -> Result<()> {
        let wid = worker_id as WorkerId;
        if self
            .workers_with_configs
            .insert(
                wid,
                self.worker_config_template.with_router_hint(router_hint),
            )
            .is_some()
        {
            return Err(anyhow!("router worker {worker_id} already exists"));
        }
        if let Err(error) = self
            .slots
            .upsert_worker(WorkerDpRange::new(wid, 0, self.dp_size))
        {
            self.workers_with_configs.remove(&wid);
            return Err(error.into());
        }
        self.refresh_kv_transfer_chain();
        self.refresh_cache_owners();
        Ok(())
    }

    /// Lookups retain the transfer chain that KV fetch hints need while the role
    /// computes copy sources, the index supports it and a routable worker takes hints.
    /// The role check has rejected a selection or a configured hint policy over an index
    /// that cannot; a default hint policy over one sends nothing, with one warning.
    fn refresh_kv_transfer_chain(&mut self) {
        let hinted = self.sends_kv_fetch_hints
            && self
                .workers_with_configs
                .values()
                .any(ReplayWorkerConfig::is_hint_capable);
        self.indexer.retain_kv_transfer_chain = hinted && self.kv_transfer_chain_supported;
        if hinted && !self.kv_transfer_chain_supported && !self.kv_transfer_gate_warned {
            self.kv_transfer_gate_warned = true;
            tracing::warn!(
                "KV copy sources need a local, event-driven KV index with no approximate side index; workers advertise router hints, but the router computes no copy sources for them"
            );
        }
    }

    /// Remove a worker from routing eligibility.
    ///
    /// Only removes the worker from the config map so the selector won't
    /// pick it for new requests.  The radix tree and active-sequence slots
    /// are left intact so that in-flight requests on this worker can still
    /// complete (free / mark_prefill_completed) and KV events can still
    /// reference existing blocks without "parent block not found" errors.
    /// Stale slot and indexer state is harmless — the selector and
    /// `all_workers_busy` both skip workers absent from `workers_with_configs`.
    pub(crate) fn remove_worker(&mut self, worker_id: usize) -> Result<()> {
        let wid = worker_id as WorkerId;
        self.workers_with_configs.remove(&wid);
        self.refresh_kv_transfer_chain();
        self.refresh_cache_owners();
        Ok(())
    }

    /// Drop the retained topology/cache state after the engine confirms that
    /// the draining worker no longer owns any request lifecycle state.
    pub(crate) fn finalize_worker_removal(&mut self, worker_id: usize) -> Result<()> {
        let wid = worker_id as WorkerId;
        self.slots
            .unregister_worker(wid)
            .map_err(anyhow::Error::from)?;
        self.indexer.remove_worker(wid)?;
        self.refresh_cache_owners();
        // Lagged events from the removed worker would re-add blocks it no longer owns.
        self.lagged_kv_events.retain_mut(|(_, events)| {
            events.retain(|event| event.worker_id != wid);
            !events.is_empty()
        });
        Ok(())
    }

    pub(crate) fn on_topology_changed(&mut self, now_ms: f64) -> Result<RouterEffects> {
        self.apply_due_kv_events(now_ms)?;
        if self.workers_with_configs.is_empty() {
            return Ok(RouterEffects::default());
        }
        let decay_now = self.decay_now(now_ms);
        Ok(RouterEffects {
            admissions: self.drain_pending(decay_now)?,
        })
    }

    #[cfg(test)]
    pub(crate) fn debug_snapshot(&self, now_ms: f64) -> OfflineRouterSnapshot {
        let decay_now = self.decay_now(now_ms);
        let mut pending = self
            .pending
            .entries()
            .map(|entry| {
                let mut overlap_blocks_by_worker = entry
                    .payload()
                    .overlap
                    .tier_overlap_blocks
                    .device
                    .iter()
                    .map(|(worker, overlap)| (worker.worker_id as usize, *overlap as u32))
                    .collect::<Vec<_>>();
                overlap_blocks_by_worker.sort_unstable_by_key(|(worker_id, _)| *worker_id);

                (
                    entry,
                    OfflinePendingRequestSnapshot {
                        uuid: entry.payload().uuid,
                        expected_output_tokens: entry.payload().expected_output_tokens,
                        overlap_blocks_by_worker,
                    },
                )
            })
            .collect::<Vec<_>>();
        pending.sort_unstable_by(|(left_entry, _), (right_entry, _)| {
            left_entry.cmp(right_entry).reverse()
        });

        let mut active_blocks_by_worker = self
            .slots
            .active_blocks()
            .into_iter()
            .map(|(worker, blocks)| (worker.worker_id as usize, blocks))
            .collect::<Vec<_>>();
        active_blocks_by_worker.sort_unstable_by_key(|(worker_id, _)| *worker_id);

        let mut active_tokens_by_worker = self
            .slots
            .active_tokens(decay_now)
            .into_iter()
            .map(|(worker, tokens)| (worker.worker_id as usize, tokens))
            .collect::<Vec<_>>();
        active_tokens_by_worker.sort_unstable_by_key(|(worker_id, _)| *worker_id);

        OfflineRouterSnapshot {
            pending: pending.into_iter().map(|(_, snapshot)| snapshot).collect(),
            active_blocks_by_worker,
            active_tokens_by_worker,
            indexer: self.indexer.debug_snapshot(),
        }
    }

    fn decay_now(&self, now_ms: f64) -> Instant {
        self.decay_time_epoch + Duration::from_secs_f64(now_ms.max(0.0) / 1000.0)
    }

    fn build_pending_request<Request: PlacementRequestView>(
        &self,
        request_view: &Request,
        max_output_tokens: usize,
        replay_hashes: Option<ReplayRequestHashes>,
        session_id: Option<String>,
    ) -> Result<PendingRequest> {
        let request = request_view.metadata();
        anyhow::ensure!(
            request.kv_hints.is_none(),
            "Dynamo KV router replay does not support authored KV fetch hints"
        );
        anyhow::ensure!(
            request.images.is_empty(),
            "Dynamo KV router replay does not support image requests"
        );
        let input_length = request_view.input_length();
        let uuid = request
            .uuid
            .ok_or_else(|| anyhow!("offline replay requires requests to have stable UUIDs"))?;
        let (priority_jump, strict_priority) = request.router_priorities();
        let retain_hashes = self.affinity.is_some()
            || self.indexer.approximate.is_some()
            || (self.indexer.session_prefix_index.is_some() && session_id.is_some());
        let mut block_hashes = None;
        // A request list arrives without replay hashes; a salted request
        // needs the engine's.
        let cache_salt = request_cache_salt(request);
        let replay_hashes = match (replay_hashes, cache_salt) {
            (None, Some(cache_salt)) => Some(salted_request_hashes(
                &request_view.prompt_tokens_for_placement()?,
                self.block_size,
                cache_salt,
            )),
            (replay_hashes, _) => replay_hashes,
        };
        let (tiered, token_seq) = match replay_hashes {
            Some(replay_hashes) => {
                let local_hashes =
                    crate::loadgen::local_block_hashes(replay_hashes.local_block_hashes);
                if retain_hashes {
                    block_hashes = Some(local_hashes.clone());
                }
                let tiered = self.indexer.find_matches_for_hashes(local_hashes);
                let token_seq = if !self.config.router_track_active_blocks {
                    None
                } else if self.config.router_assume_kv_reuse
                    && self.tracking_hash.algorithm() == TrackingHashAlgorithm::PublicXxh3V1
                {
                    Some(replay_hashes.sequence_hashes)
                } else if !self.config.router_assume_kv_reuse {
                    self.config
                        .random_seq_hashes_for_tracking(input_length / self.block_size as usize)
                } else {
                    let tokens = request_view.prompt_tokens_for_placement()?;
                    // Keyed identities never meet engine hashes; the namespace
                    // only keeps one salt's active blocks apart from another's.
                    self.config.compute_seq_hashes_for_tracking_with_context(
                        &self.tracking_hash,
                        self.tracking_hash_scope(),
                        &tokens,
                        None,
                        BlockHashOptions {
                            cache_namespace: cache_salt,
                            ..Default::default()
                        },
                        None,
                    )
                };
                (tiered, token_seq)
            }
            None => {
                let tokens = request_view.prompt_tokens_for_placement()?;
                let tiered = if retain_hashes {
                    let hashes = compute_block_hash_for_seq(
                        &tokens,
                        self.block_size,
                        BlockHashOptions::default(),
                    );
                    block_hashes = Some(hashes.clone());
                    self.indexer.find_matches_for_hashes(hashes)
                } else {
                    self.indexer.find_matches_for_request(&tokens, None)
                };
                let token_seq = self.config.compute_seq_hashes_for_tracking_with_context(
                    &self.tracking_hash,
                    self.tracking_hash_scope(),
                    &tokens,
                    None,
                    BlockHashOptions::default(),
                    None,
                );
                (tiered, token_seq)
            }
        };
        let overlap = OverlapAnalysis::new(
            &CacheHitWeights::from(&self.config),
            self.block_size,
            &tiered,
        )
        .signals();
        // Lookups retain candidates only while hints are on.
        let kv_transfer_candidates = tiered.into_kv_transfer_candidates();

        Ok(PendingRequest {
            uuid,
            token_seq,
            isl_tokens: input_length,
            overlap,
            track_prefill_tokens: self.config.router_track_prefill_tokens,
            expected_output_tokens: Some(
                u32::try_from(max_output_tokens)
                    .context("max_output_tokens does not fit into u32")?,
            ),
            priority_jump,
            strict_priority,
            policy_class: request.policy_class.clone(),
            affinity_id: self.affinity_id(request, session_id.as_deref())?,
            affinity_hold: None,
            session_id,
            block_hashes,
            kv_transfer_candidates,
        })
    }

    fn tracking_hash_scope(&self) -> TrackingHashScope<'_> {
        TrackingHashScope {
            partition: RoutingPartitionRef::new("replay", "default"),
            block_size: self.block_size,
        }
    }

    fn admit_request(
        &mut self,
        mut request: PendingRequest,
        decay_now: Instant,
    ) -> Result<AdmitOutcome> {
        let worker_loads = self
            .slots
            .project_worker_loads(request.token_seq.as_deref(), decay_now);
        // A request that waited in the queue names cache owners from its arrival. Resolve
        // them against the owners that serve hints now: one whose worker has drained
        // since must not earn the target a copy the engine cannot run.
        if let Some(candidates) = request.kv_transfer_candidates.as_mut()
            && candidates.routing_snapshot.is_some()
        {
            candidates.routing_snapshot = self.indexer.routing_snapshot.clone();
        }
        let mut scheduling_request = request.scheduling_request(worker_loads);
        let eligibility = scheduling_request.eligibility();
        // Best and selected overlap use the same weighted, rounded blocks as
        // the production router's overlap metric.
        let best_available_overlap_blocks = scheduling_request
            .overlap
            .effective_overlap_blocks
            .iter()
            .filter(|(worker, _)| {
                self.workers_with_configs
                    .get(&worker.worker_id)
                    .is_some_and(|config| eligibility.allows_worker(worker.worker_id, config))
                    && worker.dp_rank < self.dp_size
            })
            .map(|(_, overlap)| overlap.round() as u32)
            .max()
            .unwrap_or(0);
        let selection = self
            .selector
            .select_worker(WorkerSelectionInput::configured(
                &self.workers_with_configs,
                &scheduling_request,
                eligibility,
                self.block_size,
            ))?;
        let worker_idx = self.scheduler_id(selection.worker)?;
        let kv_fetch_source = self.kv_fetch_source(
            selection.kv_transfer_source,
            scheduling_request.kv_transfer_candidates.as_ref(),
        )?;
        let request_id = request.request_id();
        let prefill_load_hint = self.prefill_load_hint_for(
            request.isl_tokens,
            selection.cached_tokens,
            request.track_prefill_tokens,
        );

        let isl_blocks = u32::try_from(request.isl_tokens.div_ceil(self.block_size as usize))
            .unwrap_or(u32::MAX);
        let overlap_blocks = selection.effective_overlap_blocks.round() as u32;

        self.slots
            .add_request(
                SequenceRequest {
                    request_id,
                    token_sequence: scheduling_request.token_seq.take(),
                    track_prefill_tokens: request.track_prefill_tokens,
                    expected_output_tokens: request.expected_output_tokens,
                    prefill_load_hint,
                    worker: selection.worker,
                },
                decay_now,
            )
            .map_err(anyhow::Error::from)?;

        if let Some(index) = &self.indexer.session_prefix_index
            && let Some(session_id) = request.session_id.as_deref()
            && let Some(hashes) = request.block_hashes.take()
            && let Some(&matched_hash) = self
                .indexer
                .tree
                .find_match_details(hashes, false)
                .last_matched_hashes
                .get(&selection.worker)
        {
            index.update_session_from_match(session_id, selection.worker, matched_hash)?;
        }

        if self.indexer.approximate.is_some()
            && let Some(hashes) = request.block_hashes.take()
        {
            self.indexer
                .record_routing_decision(selection.worker, hashes, decay_now)?;
        }

        if let Some(hold) = request.affinity_hold.take() {
            self.affinity_staged
                .insert(request.uuid, (hold, selection.worker.into()));
        }
        Ok(AdmitOutcome {
            worker_idx,
            overlap_blocks,
            best_available_overlap_blocks,
            isl_blocks,
            kv_fetch_source,
        })
    }

    fn scheduler_id(&self, worker: WorkerWithDpRank) -> Result<usize> {
        usize::try_from(worker.worker_id)
            .ok()
            .and_then(|worker_id| worker_id.checked_mul(self.dp_size as usize))
            .and_then(|base| base.checked_add(worker.dp_rank as usize))
            .ok_or_else(|| anyhow!("scheduler id of {worker:?} does not fit into usize"))
    }

    /// The engine pulls from a rank: the source rank itself, or the rank a cache-owner
    /// source is attached to in the lookup's routing snapshot.
    fn kv_fetch_source(
        &self,
        source: Option<KvTransferSourceChoice>,
        candidates: Option<&KvTransferCandidates>,
    ) -> Result<Option<usize>> {
        let rank = match source.map(|choice| choice.source) {
            Some(KvTransferCandidateSource::Worker(worker)) => Some(worker),
            Some(KvTransferCandidateSource::CacheOwner(owner)) => candidates
                .and_then(|candidates| candidates.routing_snapshot.as_ref())
                .and_then(|snapshot| snapshot.router_hint_source(owner))
                .and_then(|source| source.attached_worker),
            None => None,
        };
        rank.map(|worker| self.scheduler_id(worker)).transpose()
    }

    fn drain_pending(&mut self, decay_now: Instant) -> Result<Vec<WorkerAdmission>> {
        self.needs_drain = false;
        let mut admissions = Vec::new();
        // Replay has no dispatch gate: capacity is the only reason a lane blocks.
        self.pending.recheck_blocked_lanes(RecheckScope::Capacity);
        let mut class_room: Vec<Option<bool>> = vec![None; self.pending.class_count()];
        loop {
            // Most completions find an empty queue, which never consults the
            // predicate, so only snapshot worker loads once one is needed.
            let mut worker_loads = None;
            let slots = &self.slots;
            let workers = &self.workers_with_configs;
            // Every head without an affinity target asks the same question of the same loads,
            // so each class answers it once per pass rather than once per session lane.
            class_room.fill(None);
            let Some(popped) = self.pending.pop_next(|class_index, class, request| {
                let unconstrained = request
                    .affinity_hold
                    .as_ref()
                    .and_then(Hold::target)
                    .is_none();
                let shared = |room: bool| {
                    if room {
                        LaneCheck::Dispatch
                    } else {
                        LaneCheck::Blocked(BlockReason::SharedCapacity)
                    }
                };
                if unconstrained && let Some(room) = class_room[class_index] {
                    return shared(room);
                }
                let worker_loads =
                    worker_loads.get_or_insert_with(|| slots.project_worker_loads(None, decay_now));
                let room = !Self::request_workers_busy(worker_loads, workers, class, request);
                if unconstrained {
                    class_room[class_index] = Some(room);
                    return shared(room);
                }
                LaneCheck::from(room)
            }) else {
                break;
            };
            let request = popped.into_payload();
            let uuid = request.uuid;
            let outcome = self.admit_request(request, decay_now)?;
            admissions.push(WorkerAdmission {
                uuid,
                worker_idx: outcome.worker_idx,
                overlap_blocks: outcome.overlap_blocks,
                best_available_overlap_blocks: outcome.best_available_overlap_blocks,
                isl_blocks: outcome.isl_blocks,
                kv_fetch_source: outcome.kv_fetch_source,
            });
        }

        Ok(admissions)
    }

    fn request_workers_busy(
        worker_loads: &FxHashMap<WorkerWithDpRank, WorkerLoadProjection>,
        workers: &HashMap<WorkerId, ReplayWorkerConfig>,
        class: &PolicyClassConfig,
        request: &PendingRequest,
    ) -> bool {
        match request.affinity_hold.as_ref().and_then(Hold::target) {
            Some(target) => {
                workers
                    .get(&target.worker_id)
                    .is_none_or(|config| match target.dp_rank {
                        Some(rank) => class.busy_thresholds.rank_is_full(
                            WorkerWithDpRank::new(target.worker_id, rank),
                            WorkerCapacity::of(config),
                            worker_loads,
                        ),
                        None => class.busy_thresholds.worker_is_full(
                            target.worker_id,
                            config,
                            worker_loads,
                        ),
                    })
            }
            None => Self::all_workers_busy_with(worker_loads, workers, class),
        }
    }

    fn all_workers_busy_with(
        worker_loads: &FxHashMap<WorkerWithDpRank, WorkerLoadProjection>,
        workers_with_configs: &HashMap<WorkerId, ReplayWorkerConfig>,
        class: &PolicyClassConfig,
    ) -> bool {
        let limits = class.busy_thresholds;
        workers_with_configs
            .iter()
            .all(|(&worker_id, config)| limits.worker_is_full(worker_id, config, worker_loads))
    }

    fn snapshot_for(&self, request: &mut PendingRequest) -> QueueSnapshot {
        let scheduling_request = request.scheduling_request(FxHashMap::default());
        let cached_tokens = SchedulingContext::new(&scheduling_request, &self.workers_with_configs)
            .best_cached_tokens();
        request.token_seq = scheduling_request.token_seq;
        request.overlap = scheduling_request.overlap;
        request.kv_transfer_candidates = scheduling_request.kv_transfer_candidates;
        QueueSnapshot::new(request.isl_tokens, cached_tokens)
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

        let prefix = cached_tokens.min(isl_tokens);
        let effective_isl = isl_tokens.saturating_sub(prefix);
        if effective_isl == 0 {
            return None;
        }

        let expected_prefill_duration = match &self.prefill_load_estimator {
            Some(estimator) => match estimator.predict_prefill_duration(1, effective_isl, prefix) {
                Ok(expected_prefill_duration) => Some(expected_prefill_duration),
                Err(error) => {
                    tracing::warn!(
                        effective_isl,
                        prefix,
                        "failed to predict replay prefill duration for active load tracking: {error}"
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
}

#[cfg(test)]
mod tests;
