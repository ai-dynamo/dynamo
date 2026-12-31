// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::replay::default_selector::{DefaultWorkerSelector, DefaultWorkerSelectorControl};
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use dynamo_admission::host::ClassifyRequestHostExt;
use dynamo_admission::host::{
    BlockReason, LaneCheck, LaneKey, PolicyClassConfig, PolicyProfile, PolicyQueue, QueueLane,
    QueueMetadata, QueueSnapshot, RecheckScope, dispatch_head,
};
use dynamo_admission::{
    AbortReason, ClassificationOverrides, DispatchDecision, DispatchGate, DispatchHead,
    RequestInputs,
};
use dynamo_kv_events::event::{KvCacheEventData, RouterEvent};
use dynamo_kv_events::residency::StorageTier;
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
use dynamo_router_protocol::columns::{WorkerInfo, WorkerInputs};
use dynamo_router_protocol::identity::RoutingPartitionRef;
use dynamo_router_protocol::session::SessionContext;
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use dynamo_scheduler::host::{
    CacheHitWeights, OverlapAnalysis, OverlapSignals, RoutingConstraints, ScheduleMode,
    SchedulingContext, SchedulingRequest, TrackingHashAlgorithm, TrackingHashContext,
    TrackingHashScope, WorkerCapacityExt, WorkerInfoExt, WorkerSelectionInput, WorkerSelector,
    classify_inputs,
};
use dynamo_session_affinity::WorkerAffinityTarget;
use dynamo_session_affinity::host::{
    AcquireStep, AffinityError, AffinityLease, AffinityTarget, Hold, SessionAffinity,
    SessionAffinityConfig, subagent_group_affinity_id,
};
use dynamo_slot_tracker::BusyThresholds;
use dynamo_slot_tracker::host::{
    ActiveSequencesMultiWorker, BusyRanksExt, PrefillLoadHint, SequenceRequest, WorkerDpRange,
    WorkerLoadProjection,
};
use dynamo_tokens::SequenceHash;
use dynamo_worker_selection::SharedCacheHits;
use dynamo_worker_selection::host::{CallerHints, SharedCacheType, request_info};
use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use tokio::time::Instant;
use uuid::Uuid;

use crate::common::protocols::DirectRequest;
use crate::common::protocols::{G2Scope, MockerConfig};
use crate::replay::offline::extensions::kv_events::RouterEventBatch;
use crate::replay::router_shared::{
    ReplayNoopPublisher, ReplayWorkerConfig, replay_cache_owner, replay_cache_owner_hint_source,
    replay_request_classifier, replay_role, replay_router_config, replay_selector_with_seed,
    replay_slots, replay_worker_config, request_cache_salt, salted_request_hashes,
};
use crate::replay::{
    ConversationAffinityConfig, ConversationAffinityMode, ReplayPrefillLoadEstimator,
};
use aisim_core::replay::loadgen::{ReplayRequestHashes, ReplayRequestPayload};
use aisim_core::replay::{
    DECODE_POOL_WORKER_BASE, ForwardPassSnapshot, KvFetchAction, KvHints, Placement,
    PlacementCacheSample, PlacementDecision, PlacementEffects, PlacementPolicy, ProviderSpec,
    ReplayAdmissionMetadata, ReplaySchedulerMetricsSnapshot, WorkerTopology,
};

mod classifier;
mod client;
mod composition;
use classifier::{ReplayClassifier, ReplayGate, SharedReplayClassifier};
use client::{ClientRequest, Refusal, ReplayClients};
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
    /// `uuid` as text. The dispatch gate is asked about a held head again and again.
    request_id: String,
    token_seq: Option<Vec<SequenceHash>>,
    isl_tokens: usize,
    /// Tiered overlap scored by the configured router (G1 plus weighted G2 hits).
    overlap: OverlapSignals,
    /// What the engines' shared pool holds of the prompt, if they have one.
    shared_cache_hits: Option<SharedCacheHits>,
    track_prefill_tokens: bool,
    expected_output_tokens: Option<u32>,
    priority_jump: f64,
    strict_priority: u32,
    policy_class: Option<String>,
    session_id: Option<String>,
    session_context: Option<SessionContext>,
    /// The request's metadata. A request without client headers has none.
    metadata: BTreeMap<String, String>,
    /// The prompt's token ids, for a classifier that reads them.
    prompt_tokens: Option<Arc<Vec<u32>>>,
    /// Authored local hashes for affinity refresh, session-prefix lookup, a client's retry and
    /// the approximate index's routing decision.
    /// Active-load hashes can be keyed/randomized, so cannot substitute for these.
    block_hashes: Option<Vec<LocalBlockHash>>,
    affinity_id: Option<String>,
    affinity_hold: Option<Hold>,
    /// From arrival, or from the last [`OfflineReplayRouter::read_overlap_again`].
    kv_transfer_candidates: Option<KvTransferCandidates>,
    /// Prompt and reply: the context the request leaves when it completes.
    context_tokens: usize,
    /// What the request classifier set.
    classified: ClassificationOverrides,
    /// When the request entered the queue.
    queued_at: Instant,
    /// The dispatch gate's last `Go` target, taken when the request leaves the queue.
    gate_target: Cell<Option<WorkerWithDpRank>>,
}

impl PendingRequest {
    fn request_id(&self) -> &str {
        &self.request_id
    }

    fn policy_class(&self) -> Option<&str> {
        self.classified
            .policy_class
            .as_deref()
            .or(self.policy_class.as_deref())
    }

    fn caller_hints(&self) -> CallerHints {
        CallerHints {
            expected_output_tokens: self.expected_output_tokens,
            priority_jump: self.priority_jump,
            strict_priority: self.strict_priority,
        }
    }

    /// The worker that the classifier or its gate chose, which a selector may leave.
    fn classified_target(&self) -> Option<WorkerAffinityTarget> {
        self.gate_target
            .get()
            .map(Into::into)
            .or(self.classified.worker_selection_target.flatten())
    }

    /// Whether the classifier's deadline has passed.
    fn is_overdue(&self, now: Instant) -> bool {
        let ClassificationOverrides {
            due_at, expiry_at, ..
        } = self.classified;
        expiry_at.or(due_at).is_some_and(|at| at <= now)
    }

    /// Shows the request to `ask` as the dispatch gate sees the head of the `class` queue.
    fn as_head<R>(&self, class: &str, ask: impl FnOnce(&DispatchHead<'_>) -> R) -> R {
        let caller_hints = self.caller_hints();
        let info = request_info(
            Some(&self.request_id),
            self.isl_tokens,
            self.session_context.as_ref(),
            None,
            &caller_hints,
        );
        ask(&dispatch_head(info, class, self.queued_at))
    }

    /// Take back what [`Self::scheduling_request`] moved into `scheduling`.
    fn take_back(&mut self, scheduling: &mut SchedulingRequest) {
        self.token_seq = scheduling.token_seq.take();
        self.overlap = std::mem::take(&mut scheduling.overlap);
        self.kv_transfer_candidates = scheduling.kv_transfer_candidates.take();
    }

    /// Build the selector input, moving `token_seq` and the KV fetch candidates
    /// into it; callers that still need them take them back from the result.
    fn scheduling_request(
        &mut self,
        worker_loads: FxHashMap<WorkerWithDpRank, WorkerLoadProjection>,
    ) -> SchedulingRequest {
        SchedulingRequest {
            mode: ScheduleMode::Tracked {
                request_id: self.request_id.clone(),
            },
            token_seq: self.token_seq.take(),
            isl_tokens: self.isl_tokens,
            overlap: std::mem::take(&mut self.overlap),
            kv_transfer_candidates: self.kv_transfer_candidates.take(),
            retain_kv_transfer_chain: false,
            worker_loads,
            track_prefill_tokens: self.track_prefill_tokens,
            router_config_override: None,
            caller_hints: self.caller_hints(),
            policy_class: self.policy_class().map(str::to_owned),
            session_context: self.session_context.clone(),
            affinity_target: self
                .affinity_hold
                .as_ref()
                .and_then(Hold::target)
                .or_else(|| self.classified_target()),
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
            shared_cache_hits: self.shared_cache_hits.clone(),
            resp_tx: None,
        }
    }
}

/// Whether the router reads the engines' host tier as one shared cache: `shared_cache_type`
/// names the pool, and the engines have one `cluster_shared` host tier.
fn reads_shared_pool(
    config: &KvRouterConfig,
    args: &MockerConfig,
    worker_type: WorkerType,
) -> bool {
    if config.shared_cache_type != SharedCacheType::VllmMooncake
        || worker_type == WorkerType::Decode
    {
        return false;
    }
    let is_shared = args
        .native_host_offload
        .as_ref()
        .is_some_and(|host| host.scope == G2Scope::ClusterShared);
    if !is_shared {
        tracing::warn!(
            "shared_cache_type is vllm_mooncake, but the simulated engines have no cluster_shared \
             host tier: the router sees no shared pool"
        );
    }
    is_shared
}

/// The worker or rank whose room decides whether `request` can go: its affinity hold's, or under
/// an exclusive selector the classifier's choice while that is registered. `None` is any worker.
fn capacity_target(
    request: &PendingRequest,
    exclusive: bool,
    workers: &HashMap<WorkerId, ReplayWorkerConfig>,
    dp_size: u32,
) -> Option<WorkerAffinityTarget> {
    let hold = request.affinity_hold.as_ref().and_then(Hold::target);
    hold.or_else(|| {
        request.classified_target().filter(|target| {
            exclusive
                && workers.contains_key(&target.worker_id)
                && target.dp_rank.is_none_or(|rank| rank < dp_size)
        })
    })
}

/// One pick from the queue: which lane heads may go now, as the live queue's dispatch pass
/// answers it. The gate is asked first, then capacity on the target that the gate named.
struct DrainPass<'a> {
    gate: Option<&'a dyn DispatchGate>,
    gate_recheck_at: &'a Cell<Option<Instant>>,
    slots: &'a ActiveSequencesMultiWorker<ReplayNoopPublisher>,
    workers: &'a HashMap<WorkerId, ReplayWorkerConfig>,
    dp_size: u32,
    exclusive: bool,
    decay_now: Instant,
    /// Most completions find an empty queue, which asks nothing, so the loads are read at the
    /// first question.
    worker_loads: Option<FxHashMap<WorkerWithDpRank, WorkerLoadProjection>>,
    /// Per class, the answer that its heads without a target share.
    class_room: &'a mut [Option<bool>],
}

impl DrainPass<'_> {
    /// Lets the gate choose the keyed lane that runs next.
    fn prepare(&mut self, pending: &PolicyQueue<PendingRequest>) -> Option<(usize, LaneKey)> {
        let gate = self.gate?;
        let head_of = |key: LaneKey, request_id: &str| {
            (0..pending.class_count()).find_map(|class_index| {
                pending
                    .keyed_head(class_index, key)
                    .filter(|(_, request)| request.request_id == request_id)
                    .map(|(class, request)| (class_index, class, request))
            })
        };
        let mut chosen = None;
        gate.prepare(
            &|key, request_id| head_of(key, request_id).is_some(),
            &mut |key, request_id, target| {
                let Some((class_index, class, request)) = head_of(key, request_id) else {
                    return false;
                };
                let previous = request.gate_target.replace(target);
                let fits = self.room(class_index, class, request) == LaneCheck::Dispatch;
                request.gate_target.set(previous);
                if fits {
                    chosen = Some((class_index, key));
                }
                fits
            },
        );
        chosen
    }

    fn check(
        &mut self,
        class_index: usize,
        class: &PolicyClassConfig,
        request: &PendingRequest,
    ) -> LaneCheck {
        if let Some(gate) = self.gate {
            match request.as_head(&class.name, |head| gate.check(head)) {
                DispatchDecision::Go { target, .. } => request.gate_target.set(target),
                DispatchDecision::Hold { until } => {
                    // A deadline that has passed would ask again at once, without end.
                    let recheck_at = [self.gate_recheck_at.get(), until]
                        .into_iter()
                        .flatten()
                        .filter(|at| *at > self.decay_now)
                        .min();
                    self.gate_recheck_at.set(recheck_at);
                    return LaneCheck::Blocked(BlockReason::Gate);
                }
            }
        }
        self.room(class_index, class, request)
    }

    fn room(
        &mut self,
        class_index: usize,
        class: &PolicyClassConfig,
        request: &PendingRequest,
    ) -> LaneCheck {
        if !class.queueing_enabled() {
            return LaneCheck::Dispatch;
        }
        let target = capacity_target(request, self.exclusive, self.workers, self.dp_size);
        let shared = |room: bool| {
            if room {
                LaneCheck::Dispatch
            } else {
                LaneCheck::Blocked(BlockReason::SharedCapacity)
            }
        };
        if target.is_none()
            && let Some(room) = self.class_room[class_index]
        {
            return shared(room);
        }
        let worker_loads = self
            .worker_loads
            .get_or_insert_with(|| self.slots.project_worker_loads(None, self.decay_now));
        let room =
            !OfflineReplayRouter::target_workers_busy(worker_loads, self.workers, class, target);
        if target.is_none() {
            self.class_room[class_index] = Some(room);
            return shared(room);
        }
        LaneCheck::from(room)
    }
}

pub(crate) struct OfflineReplayRouter {
    config: KvRouterConfig,
    block_size: u32,
    dp_size: u32,
    profile: PolicyProfile,
    worker_config_template: ReplayWorkerConfig,
    workers_with_configs: HashMap<WorkerId, ReplayWorkerConfig>,
    /// What this placement adds to a simulated worker's number to get its id. Prefill and decode
    /// workers are both numbered from 0. A plugin that classifies requests and picks their decode
    /// worker has to tell them apart, as it can in a live router.
    worker_id_base: WorkerId,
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
    /// The engines share one host pool that the router reads as a shared cache.
    shared_pool: bool,
    /// The worker inputs whose resources a live router of this role starts, fixed at startup:
    /// the selection's and its hint policies', and not the request classifier's.
    prepare_inputs: WorkerInputs,
    /// The cached prefix of a request that waited this long is read again as it leaves the
    /// queue. `None` keeps what it was at arrival.
    overlap_refresh_after: Option<Duration>,
    worker_type: WorkerType,
    /// The request classifier, in an aggregated or a prefill placement that has one. A decode
    /// placement shares it to report what happens to the requests there.
    classifier: Option<SharedReplayClassifier>,
    gate: Option<ReplayGate>,
    /// The earliest hold deadline that a held head asked for.
    gate_recheck_at: Option<Instant>,
    /// The worker set changed, so the gate is asked about every held head again.
    gate_recheck_all: bool,
    clients: ReplayClients,
    /// Requests that the replay cancels in prefill. A prefill route ends the same way at the KV
    /// hand-off, but only a cancel asks `cancel_pending` first.
    cancelled_in_prefill: FxHashSet<Uuid>,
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
            anyhow::ensure!(
                self.router.classifier.is_none(),
                "offline replay supports conversation affinity or a request classifier, not both"
            );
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

    /// Reports the requests of this prefill placement's classifier from `decode` too.
    fn share_classifier_with(&self, decode: &mut Self) -> Result<()> {
        if self.router.classifier.is_none() {
            return Ok(());
        }
        decode.router.classifier = self.router.classifier.clone();
        // The classifier has one clock, so both routers count replay time from one instant.
        decode.router.decay_time_epoch = self.router.decay_time_epoch;
        decode
            .router
            .offset_worker_ids(DECODE_POOL_WORKER_BASE as WorkerId)?;
        decode.router.publish_workers();
        Ok(())
    }

    fn with_clients(mut self, clients: ReplayClients) -> Self {
        self.router.clients = clients;
        self
    }

    fn with_overlap_refresh_after(mut self, after: Option<Duration>) -> Self {
        self.router.overlap_refresh_after = after;
        self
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
        self.router.set_classifier_time(now_ms);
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
        self.router.set_classifier_time(now_ms);
        let effects = self.router.on_kv_events_at(observation.0, now_ms)?;
        Ok(self.placements(effects.admissions))
    }

    fn dispatch_committed(&mut self, request_id: Uuid, now_ms: f64) -> Result<()> {
        self.router.advance_affinity_clock(now_ms)?;
        self.router.set_classifier_time(now_ms);
        if let Some(classifier) = &self.router.classifier {
            let mut classifier = classifier.lock();
            if self.router.worker_type == WorkerType::Decode {
                classifier.decode_sent(request_id);
            } else {
                classifier.sent(request_id);
            }
        }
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
        self.router.set_classifier_time(now_ms);
        self.router.cancelled_in_prefill.remove(&request_id);
        if let Some(classifier) = &self.router.classifier {
            classifier.lock().aborted(request_id, AbortReason::Error);
        }
        self.router.needs_drain |= self
            .router
            .slots
            .free(&request_id.to_string(), self.router.decay_now(now_ms))?
            .is_applied();
        Ok(())
    }

    fn advance_clock(&mut self, now_ms: f64) -> Result<Vec<Placement>> {
        if self.router.classifies() {
            let admissions = self.router.advance_classifier(now_ms)?;
            return Ok(self.placements(admissions));
        }
        if self.router.affinity.is_none() && !self.router.needs_drain {
            return Ok(Vec::new());
        }
        self.router.apply_due_kv_events(now_ms)?;
        self.router.advance_affinity_clock(now_ms)?;
        let waiting = std::mem::take(&mut self.router.affinity_waiting);
        let mut admissions = Vec::new();
        for mut request in waiting {
            if self.router.acquire_affinity(&mut request)? {
                self.router.read_overlap_again(&mut request);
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

    fn prefill_started(
        &mut self,
        request_id: Uuid,
        reused_input_tokens: usize,
        _now_ms: f64,
    ) -> Result<Vec<Placement>> {
        if let Some(classifier) = &self.router.classifier {
            classifier
                .lock()
                .prefill_started(request_id, reused_input_tokens);
        }
        Ok(Vec::new())
    }

    fn prefill_completed(&mut self, request_id: Uuid, now_ms: f64) -> Result<Vec<Placement>> {
        let effects = self.router.on_prefill_completed(request_id, now_ms)?;
        Ok(self.placements(effects.admissions))
    }

    fn decode_first_token(&mut self, request_id: Uuid, now_ms: f64) -> Result<()> {
        self.router.set_classifier_time(now_ms);
        if let Some(classifier) = &self.router.classifier {
            classifier.lock().responding(request_id);
        }
        Ok(())
    }

    fn pending_count(&self) -> usize {
        self.router.pending_count()
    }

    fn next_wakeup_ms(&self) -> Option<f64> {
        self.router.next_wakeup_ms()
    }

    fn take_abandoned(&mut self) -> Vec<Uuid> {
        self.router.clients.take_given_up()
    }

    fn wants_pass_metrics(&self) -> bool {
        self.router.classifies()
    }

    fn pass_metrics(
        &mut self,
        worker_id: usize,
        dp_rank: u32,
        pass: &ForwardPassSnapshot,
        now_ms: f64,
    ) {
        self.router.set_classifier_time(now_ms);
        if let Some(classifier) = &self.router.classifier {
            // AISim offsets the id of a decode worker as the classifier's view does.
            let worker = WorkerWithDpRank::new(worker_id as WorkerId, dp_rank);
            classifier.lock().record_pass(worker, pass);
        }
    }

    fn wants_engine_gauges(&self) -> bool {
        self.router.classifies()
    }

    fn engine_gauges(&mut self, gauges: &[ReplaySchedulerMetricsSnapshot], _now_ms: f64) {
        if let Some(classifier) = &self.router.classifier {
            classifier.lock().record_kv_use(gauges);
        }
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
        if let Some(seed) = selector_seed {
            // For a plugin that draws from the thread's generator: a replay runs it here. The
            // order in which the queue visits its lanes follows their keys.
            fastrand::seed(seed);
            LaneKey::use_fixed_keys();
        }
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
        // A shared pool has no peer to fetch from: each engine loads from the pool itself.
        let shared_pool = reads_shared_pool(&config, args, worker_type);
        let sends_kv_fetch_hints =
            role.computes_copy_sources && worker_type != WorkerType::Decode && !shared_pool;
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
            worker_id_base: 0,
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
            shared_pool,
            prepare_inputs: role.inputs,
            overlap_refresh_after: None,
            worker_type,
            classifier: None,
            gate: None,
            gate_recheck_at: None,
            gate_recheck_all: false,
            clients: ReplayClients::default(),
            cancelled_in_prefill: FxHashSet::default(),
        };
        router.refresh_kv_transfer_chain();
        router.refresh_cache_owners();
        // As in the live router, the pool that a request enters first classifies it.
        if worker_type != WorkerType::Decode
            && let Some(factory) = replay_request_classifier(&router.config, router_plugins)?
        {
            let (classifier, gate) = ReplayClassifier::new(
                &factory,
                router.decay_time_epoch,
                worker_type,
                router.block_size,
                router.worker_infos(),
            )?;
            router.classifier = Some(Arc::new(Mutex::new(classifier)));
            router.gate = gate;
        }
        Ok(router)
    }

    /// Whether requests are classified here, and not in the prefill placement before.
    fn classifies(&self) -> bool {
        self.classifier.is_some() && self.worker_type != WorkerType::Decode
    }

    fn set_classifier_time(&self, now_ms: f64) {
        if let Some(classifier) = &self.classifier {
            classifier.lock().advance_clock(self.decay_now(now_ms));
        }
    }

    /// The registered ranks as the classifier sees them, in id order.
    fn worker_infos(&self) -> Vec<WorkerInfo> {
        let mut ranks: Vec<_> = self
            .workers_with_configs
            .iter()
            .flat_map(|(&id, config)| {
                (0..self.dp_size).map(move |rank| (WorkerWithDpRank::new(id, rank), config))
            })
            .collect();
        ranks.sort_unstable_by_key(|(worker, _)| *worker);
        ranks
            .into_iter()
            .map(|(worker, config)| WorkerInfo::of(worker, config))
            .collect()
    }

    /// The id under which this placement knows simulated worker `worker_id`.
    fn placement_worker_id(&self, worker_id: usize) -> WorkerId {
        worker_id as WorkerId + self.worker_id_base
    }

    /// Adds `base` to the id of every worker, before the first request.
    fn offset_worker_ids(&mut self, base: WorkerId) -> Result<()> {
        self.worker_id_base = base;
        for (id, config) in std::mem::take(&mut self.workers_with_configs) {
            self.slots
                .unregister_worker(id)
                .map_err(anyhow::Error::from)?;
            self.slots
                .upsert_worker(WorkerDpRange::new(id + base, 0, self.dp_size))?;
            self.workers_with_configs.insert(id + base, config);
        }
        self.refresh_cache_owners();
        Ok(())
    }

    /// Shows the classifier a changed worker set.
    fn publish_workers(&mut self) {
        let Some(classifier) = &self.classifier else {
            return;
        };
        classifier
            .lock()
            .set_workers(self.worker_type, self.block_size, self.worker_infos());
        self.gate_recheck_all = true;
        self.needs_drain |= self.classifies();
    }

    /// Reads the request's cached prefix again.
    fn read_overlap_again(&self, request: &mut PendingRequest) {
        let Some(hashes) = &request.block_hashes else {
            return;
        };
        let mut tiered = self.indexer.find_matches_for_hashes(hashes.clone());
        request.shared_cache_hits = self.take_pool_hits(&mut tiered);
        request.overlap = OverlapAnalysis::new(
            &CacheHitWeights::from(&self.config),
            self.block_size,
            &tiered,
        )
        .signals();
        request.kv_transfer_candidates = tiered.into_kv_transfer_candidates();
    }

    /// Reads the cached prefix of a request that leaves the queue again if it waited long, as
    /// the live queue does for its head. Its place in the queue does not change.
    fn refresh_overlap(&self, request: &mut PendingRequest, now: Instant) {
        let waited = now.saturating_duration_since(request.queued_at);
        if self
            .overlap_refresh_after
            .is_some_and(|after| waited >= after)
        {
            self.read_overlap_again(request);
        }
    }

    /// Moves the host tier of a lookup under [`Self::shared_pool`] to what the shared pool
    /// holds, as the live router's shared cache client reports it: block positions that every
    /// rank can load. The simulated pool reports a block to each rank as the run beyond that
    /// rank's device prefix, so a pool block that every rank has on device counts as held.
    fn take_pool_hits(&self, tiered: &mut TieredMatchDetails) -> Option<SharedCacheHits> {
        if !self.shared_pool {
            return None;
        }
        let host = tiered.lower_tier.remove(&StorageTier::HostPinned);
        // As in production, a selection that does not read the cache has no shared cache client.
        if !self.prepare_inputs.contains(WorkerInputs::CACHE) {
            return None;
        }
        let device = &tiered.device.overlap_scores.scores;
        let hits = host.map(|host| host.hits).unwrap_or_default();
        let ranks = self.workers_with_configs.keys().flat_map(|&worker_id| {
            (0..self.dp_size).map(move |rank| WorkerWithDpRank::new(worker_id, rank))
        });
        let mut runs: Vec<Range<u32>> = ranks
            .map(|rank| {
                let start = device.get(&rank).copied().unwrap_or(0);
                let held = hits.get(&rank).copied().unwrap_or(0);
                start..start.saturating_add(u32::try_from(held).unwrap_or(u32::MAX))
            })
            .collect();
        let everywhere = runs.iter().map(|run| run.start).min().unwrap_or(0);
        runs.retain(|run| !run.is_empty());
        if !runs.is_empty() && everywhere > 0 {
            runs.push(0..everywhere);
        }
        runs.sort_unstable_by_key(|run| run.start);
        let mut merged: Vec<Range<u32>> = Vec::with_capacity(runs.len());
        for run in runs {
            match merged.last_mut() {
                Some(last) if run.start <= last.end => last.end = last.end.max(run.end),
                _ => merged.push(run),
            }
        }
        Some(SharedCacheHits::from_ranges(merged))
    }

    /// Runs the request classifier on `pending`, which the router receives at `now_ms`. `None`
    /// when it refuses the request.
    fn classify(
        &mut self,
        mut pending: PendingRequest,
        now_ms: f64,
    ) -> Result<Option<PendingRequest>> {
        self.clients.sends(&pending, now_ms)?;
        let Some(shared) = self.classifier.clone().filter(|_| self.classifies()) else {
            return Ok(Some(pending));
        };
        let mut classifier = shared.lock();
        let decay_now = self.decay_now(now_ms);
        let inputs = classifier.worker_inputs();
        let loads = if inputs == WorkerInputs::NONE {
            FxHashMap::default()
        } else {
            self.slots
                .project_worker_loads(pending.token_seq.as_deref(), decay_now)
        };
        let mut scheduling = pending.scheduling_request(loads);
        let (request, rows) = {
            let eligibility = scheduling.eligibility();
            classify_inputs(
                &self.workers_with_configs,
                &scheduling,
                eligibility,
                eligibility,
                decay_now,
                BusyThresholds::default(),
                inputs,
            )
        };
        pending.take_back(&mut scheduling);
        let (request, progress) = request.with_progress(classifier.request_inputs());
        progress.observe_metadata(&pending.metadata);
        if let Some(prompt) = &pending.prompt_tokens {
            progress.observe_prompt_tokens(prompt);
        }
        let classified = classifier.classify(
            pending.uuid,
            pending.context_tokens,
            progress,
            request,
            &rows,
        );
        drop(classifier);
        let Some(classified) = classified else {
            self.clients.refused(pending, Refusal::Classify, now_ms)?;
            return Ok(None);
        };
        let classified = classified.into_queue_inputs();
        // The live queue refuses these. They are errors in the plugin, so the replay stops.
        anyhow::ensure!(
            classified.scheduling_cost_tokens != Some(0),
            "the request classifier set a scheduling cost of zero"
        );
        if let Some(class) = &classified.policy_class {
            anyhow::ensure!(
                self.profile.resolve_class_index_strict(class).is_some(),
                "the request classifier set unknown policy class {class:?}"
            );
        }
        pending.classified = classified;
        Ok(Some(pending))
    }

    /// What the classifier and the clients do at `now_ms` without an engine event: a due tick,
    /// a retry, an expiry, or a head that the gate now lets go.
    fn advance_classifier(&mut self, now_ms: f64) -> Result<Vec<WorkerAdmission>> {
        self.set_classifier_time(now_ms);
        if let Some(classifier) = &self.classifier {
            classifier.lock().tick_if_due(self.pending_count() > 0);
        }
        let mut admissions = Vec::new();
        let due = self.clients.take_due(now_ms);
        if !due.is_empty() {
            self.apply_due_kv_events(now_ms)?;
        }
        for mut request in due {
            // The same turn, sent again: the router knows nothing of the attempt before.
            request.classified = ClassificationOverrides::default();
            request.gate_target.set(None);
            self.read_overlap_again(&mut request);
            if let Some(request) = self.classify(request, now_ms)? {
                admissions.extend(self.enqueue_or_admit(request, now_ms)?.admissions);
            }
        }
        let decay_now = self.decay_now(now_ms);
        let is_due = |at: Option<Instant>| at.is_some_and(|at| at <= decay_now);
        if self.needs_drain
            || is_due(self.pending.next_expiry())
            || is_due(self.gate_recheck_at)
            || self.gate.as_ref().is_some_and(ReplayGate::wants_recheck)
        {
            self.apply_due_kv_events(now_ms)?;
            admissions.extend(self.drain_pending(decay_now)?);
        }
        Ok(admissions)
    }

    /// When [`Self::advance_classifier`] next has something to do.
    fn next_wakeup_ms(&self) -> Option<f64> {
        if !self.classifies() {
            return None;
        }
        let tick = self
            .classifier
            .as_ref()
            .and_then(|classifier| classifier.lock().next_tick(self.pending_count() > 0));
        [tick, self.pending.next_expiry(), self.gate_recheck_at]
            .into_iter()
            .flatten()
            .min()
            .map(|at| self.replay_ms(at))
            .into_iter()
            .chain(self.clients.next_send_ms())
            .reduce(f64::min)
    }

    /// Refuses the queued requests whose deadline has passed.
    fn refuse_overdue(&mut self, decay_now: Instant) -> Result<()> {
        if self.pending.next_expiry().is_none_or(|at| at > decay_now) {
            return Ok(());
        }
        for class_index in 0..self.pending.class_count() {
            let mut overdue = self.pending.take_expired(class_index, decay_now);
            // The queue returns them by lane, in no fixed order.
            overdue.sort_unstable_by_key(|entry| entry.payload().uuid);
            for entry in overdue {
                self.refuse_expired(entry.into_payload(), decay_now)?;
            }
        }
        Ok(())
    }

    fn refuse_expired(&mut self, request: PendingRequest, decay_now: Instant) -> Result<()> {
        if let Some(classifier) = &self.classifier {
            classifier
                .lock()
                .aborted(request.uuid, AbortReason::QueueDeadline);
        }
        self.clients
            .refused(request, Refusal::Expired, self.replay_ms(decay_now))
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
        let pending =
            self.build_pending_request(request, max_output_tokens, replay_hashes, session_id)?;
        let Some(mut pending) = self.classify(pending, now_ms)? else {
            return Ok(RouterEffects::default());
        };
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
        if pending.is_overdue(decay_now) {
            self.refuse_expired(pending, decay_now)?;
            return Ok(RouterEffects::default());
        }
        let class_index = self
            .profile
            .resolve_class_index(pending.policy_class())
            .map_err(dynamo_scheduler::host::KvSchedulerError::from)?;
        let class = self.profile.class(class_index);
        let target = self.capacity_target(&pending);
        // A dispatch gate sees every request of a class that can queue.
        let should_queue = (self.gate.is_some() && !class.never_queues())
            || class.queueing_enabled()
                && (self.pending.has_backlog(class_index)
                    || Self::target_workers_busy(
                        &self.slots.project_worker_loads(None, decay_now),
                        &self.workers_with_configs,
                        class,
                        target,
                    ));

        if should_queue {
            let mut snapshot = self.snapshot_for(&mut pending);
            if let Some(cost) = pending.classified.scheduling_cost_tokens {
                snapshot.scheduling_cost_tokens = cost;
            }
            let metadata = QueueMetadata {
                class_index,
                snapshot,
                // Only a request classifier sets an explicit deadline.
                due_at: pending.classified.due_at,
                expiry_at: pending.classified.expiry_at,
                // A class budget counts from the virtual time the request reaches the scheduler,
                // as the live router counts it from scheduler ingress, after any affinity wait.
                class_due_at: class.slo_ttft_due_at(decay_now),
                arrival_offset_secs: now_ms.max(0.0) / 1000.0,
                lane_key: pending.classified.lane_key,
            };
            pending.queued_at = decay_now;
            let priority_jump = pending.priority_jump;
            let strict_priority = pending.strict_priority;
            // As in the live router, a session's requests wait in their own lane, so a
            // session bound to a busy rank holds only itself; a sessionless request bound to a
            // rank by its affinity hold waits in that rank's lane.
            let lane = match pending.session_id.as_deref() {
                // With a classifier only the lane it chose keeps a request apart.
                _ if self.classifies() => match (pending.classified.lane_key, target) {
                    (Some(key), _) => QueueLane::Keyed(key),
                    (None, Some(target)) => QueueLane::Affinity(target),
                    (None, None) => QueueLane::Shared,
                },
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
            if self.gate.is_some() {
                return Ok(RouterEffects {
                    admissions: self.drain_pending(decay_now)?,
                });
            }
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
        // As in production, a role whose policies do not read the KV index has none.
        if self.prepare_inputs.reads_kv_index() {
            self.indexer.apply_events(events)?;
        }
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
        self.set_classifier_time(now_ms);
        if let Some(classifier) = &self.classifier
            && self.classifies()
        {
            classifier.lock().prefill_completed(uuid);
        }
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
        self.clients.forget(uuid);
        self.set_classifier_time(now_ms);
        if let Some(classifier) = &self.classifier {
            let mut classifier = classifier.lock();
            if self.cancelled_in_prefill.remove(&uuid) {
                classifier.aborted(uuid, AbortReason::Cancelled);
            } else if self.worker_type == WorkerType::Prefill {
                // The KV hand-off. The decode placement reports the rest.
                classifier.prefill_completed(uuid);
            } else {
                classifier.completed(uuid);
            }
        }
        Ok(RouterEffects {
            admissions: self.drain_pending(decay_now)?,
        })
    }

    /// Cancel a request that has not yet been assigned to a worker.
    pub(crate) fn cancel_pending(&mut self, uuid: Uuid) -> bool {
        let before = self.pending_count();
        self.affinity_waiting.retain(|request| request.uuid != uuid);
        self.pending.retain(|request| request.uuid != uuid);
        self.clients.forget(uuid);
        let was_pending = self.pending_count() != before;
        if let Some(classifier) = &self.classifier {
            if was_pending || !self.classifies() {
                classifier.lock().aborted(uuid, AbortReason::Cancelled);
            } else if self.worker_type == WorkerType::Prefill {
                // The end of its prefill route comes next.
                self.cancelled_in_prefill.insert(uuid);
            }
        }
        was_pending
    }

    pub(crate) fn pending_count(&self) -> usize {
        self.pending.pending_count() + self.affinity_waiting.len() + self.clients.waiting_count()
    }

    /// Register a new worker with the router without disturbing existing slot state.
    /// `router_hint` is as in [`Self::new_with_selector_seed`].
    pub(crate) fn add_worker(&mut self, worker_id: usize, router_hint: bool) -> Result<()> {
        let wid = self.placement_worker_id(worker_id);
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
        self.publish_workers();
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
        let wid = self.placement_worker_id(worker_id);
        self.workers_with_configs.remove(&wid);
        self.refresh_kv_transfer_chain();
        self.refresh_cache_owners();
        self.publish_workers();
        Ok(())
    }

    /// Drop the retained topology/cache state after the engine confirms that
    /// the draining worker no longer owns any request lifecycle state.
    pub(crate) fn finalize_worker_removal(&mut self, worker_id: usize) -> Result<()> {
        let wid = self.placement_worker_id(worker_id);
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

    /// The replay time of `at`, the inverse of [`Self::decay_now`].
    fn replay_ms(&self, at: Instant) -> f64 {
        at.saturating_duration_since(self.decay_time_epoch)
            .as_secs_f64()
            * 1000.0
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
            || self.classifies()
            || self.overlap_refresh_after.is_some()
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
        let (mut tiered, token_seq) = match replay_hashes {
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
        let shared_cache_hits = self.take_pool_hits(&mut tiered);
        let overlap = OverlapAnalysis::new(
            &CacheHitWeights::from(&self.config),
            self.block_size,
            &tiered,
        )
        .signals();
        // Lookups retain candidates only while hints are on.
        let kv_transfer_candidates = tiered.into_kv_transfer_candidates();
        let client = request
            .replay_context
            .as_ref()
            .and_then(ClientRequest::read);
        let reads_prompt = self.classifies()
            && self.classifier.as_ref().is_some_and(|classifier| {
                let inputs = classifier.lock().request_inputs();
                inputs.contains(RequestInputs::PROMPT_TOKENS)
            });
        let prompt_tokens = reads_prompt
            .then(|| request_view.prompt_tokens_for_placement())
            .transpose()?
            .map(|tokens| Arc::new(tokens.into_owned()));
        // Only the client knows how long the reply will be, and it may not say.
        let expected_output_tokens = match &client {
            Some(client) => client.expected_output_tokens,
            None => Some(
                u32::try_from(max_output_tokens)
                    .context("max_output_tokens does not fit into u32")?,
            ),
        };
        let client = client.unwrap_or_default();
        let policy_class = client
            .policy_class()
            .map(str::to_owned)
            .or_else(|| request.policy_class.clone());
        let session_context = client.session.or_else(|| {
            session_id.map(|session_id| SessionContext::new(session_id, None, None, None))
        });
        let session_id = session_context
            .as_ref()
            .map(|session| session.session_id().to_owned());

        Ok(PendingRequest {
            uuid,
            request_id: uuid.to_string(),
            token_seq,
            isl_tokens: input_length,
            overlap,
            shared_cache_hits,
            track_prefill_tokens: self.config.router_track_prefill_tokens,
            expected_output_tokens,
            priority_jump,
            strict_priority,
            policy_class,
            affinity_id: self.affinity_id(request, session_id.as_deref())?,
            affinity_hold: None,
            session_id,
            session_context,
            metadata: client.metadata,
            prompt_tokens,
            block_hashes,
            kv_transfer_candidates,
            // A prefill leg is placed with an output of one token, but the request that the
            // classifier follows ends with the whole reply.
            context_tokens: input_length.saturating_add(request.effective_max_output_tokens()),
            classified: ClassificationOverrides::default(),
            queued_at: self.decay_time_epoch,
            gate_target: Cell::new(None),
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
        let mut eligibility = scheduling_request.eligibility();
        if self.selector_is_exclusive()
            && let Some(target) = scheduling_request.affinity_target
        {
            eligibility =
                eligibility.with_eligible_affinity_target(&self.workers_with_configs, target);
        }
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
        if let Some(classifier) = &self.classifier {
            let mut classifier = classifier.lock();
            if self.classifies() {
                classifier.selected(request.uuid, selection.worker);
            } else {
                classifier.decode_selected(request.uuid, selection.worker);
            }
        }
        let request_id = request.request_id.clone();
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
        worker
            .worker_id
            .checked_sub(self.worker_id_base)
            .and_then(|worker_id| usize::try_from(worker_id).ok())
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
        self.refuse_overdue(decay_now)?;
        let gate = self.gate.clone();
        let gate_is_due = gate.as_ref().is_some_and(|gate| {
            let is_past_deadline = self.gate_recheck_at.is_some_and(|at| at <= decay_now);
            gate.take_recheck() || self.gate_recheck_all || is_past_deadline
        });
        // As in the live queue, a free worker does not reopen a lane that the gate holds.
        self.pending.recheck_blocked_lanes(if gate_is_due {
            self.gate_recheck_at = None;
            RecheckScope::All
        } else {
            RecheckScope::Capacity
        });
        self.gate_recheck_all = false;
        let gate_recheck_at = Cell::new(self.gate_recheck_at);
        let exclusive = self.selector_is_exclusive();
        let mut admissions = Vec::new();
        let mut class_room: Vec<Option<bool>> = vec![None; self.pending.class_count()];
        loop {
            // Every head without an affinity target asks the same question of the same loads,
            // so each class answers it once per pass rather than once per session lane.
            class_room.fill(None);
            let mut pass = DrainPass {
                gate: gate.as_ref().map(|gate| gate.gate.as_ref()),
                gate_recheck_at: &gate_recheck_at,
                slots: &self.slots,
                workers: &self.workers_with_configs,
                dp_size: self.dp_size,
                exclusive,
                decay_now,
                worker_loads: None,
                class_room: &mut class_room,
            };
            if let Some((class_index, key)) = pass.prepare(&self.pending) {
                self.pending.wake_keyed_head(class_index, key);
            }
            let Some(popped) = self
                .pending
                .pop_next(|class_index, class, request| pass.check(class_index, class, request))
            else {
                break;
            };
            let class_index = popped.class_index();
            let mut request = popped.into_payload();
            if let Some(gate) = &gate {
                let target = request.gate_target.take();
                request.as_head(&self.profile.class(class_index).name, |head| {
                    gate.gate.dispatched(head, target);
                });
                if let Some(target) = target {
                    request.classified.worker_selection_target = Some(Some(target.into()));
                }
            }
            self.refresh_overlap(&mut request, decay_now);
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
        self.gate_recheck_at = gate_recheck_at.get();

        Ok(admissions)
    }

    /// Whether the selector keeps a request on its affinity target while that is eligible.
    fn selector_is_exclusive(&self) -> bool {
        WorkerSelector::<ReplayWorkerConfig>::uses_exclusive_affinity_target(&self.selector)
    }

    fn capacity_target(&self, request: &PendingRequest) -> Option<WorkerAffinityTarget> {
        capacity_target(
            request,
            self.selector_is_exclusive(),
            &self.workers_with_configs,
            self.dp_size,
        )
    }

    fn target_workers_busy(
        worker_loads: &FxHashMap<WorkerWithDpRank, WorkerLoadProjection>,
        workers: &HashMap<WorkerId, ReplayWorkerConfig>,
        class: &PolicyClassConfig,
        target: Option<WorkerAffinityTarget>,
    ) -> bool {
        match target {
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
        let mut scheduling_request = request.scheduling_request(FxHashMap::default());
        let cached_tokens = SchedulingContext::new(&scheduling_request, &self.workers_with_configs)
            .best_cached_tokens();
        request.take_back(&mut scheduling_request);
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
mod classifier_tests;

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::Arc;
    use std::time::Duration;

    use dynamo_admission::host::RouterQueuePolicy;
    use dynamo_kv_events::event::{
        KvCacheEvent, KvCacheEventData, KvCacheStoreData, KvCacheStoredBlockData, RouterEvent,
    };
    use dynamo_kv_events::residency::StorageTier;
    use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
    use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
    use dynamo_kv_indexer::host::ApproximateCachePolicyKind;
    use dynamo_kv_router::config::KvRouterConfig;
    use dynamo_router_protocol::WorkerType;
    use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
    use dynamo_scheduler::host::{
        PrefillLoadEstimator, RouterPrefillLoadModel, TrackingHashAlgorithm,
    };
    use rustc_hash::FxHashMap;
    use serde_json::Value;
    use tempfile::NamedTempFile;
    use uuid::Uuid;

    use super::{
        KvReplayMetadata, KvRouterPlacement, OfflineReplayRouter, ReplayRequestHashes,
        RouterEventBatch, SyncReplayIndexer, WorkerAdmission,
    };
    use crate::common::protocols::{DirectRequest, MockerConfig, NativeHostOffloadConfig};
    use crate::replay::ReplayPrefillLoadEstimator;
    use crate::replay::router_shared::replay_cache_owner;
    use aisim_core::replay::{
        KvFetchAction, KvHints, Placement, PlacementDecision, PlacementPolicy,
        ReplayPromptTokenSource, ReplayRequestContext, WorkerTopology,
    };
    use dynamo_kv_indexer::host::KvTransferCandidateSource;

    #[rstest::rstest]
    #[case(2, 1)]
    #[case(1, 2)]
    fn native_affinity_waits_for_dispatch_and_queues_only_on_its_bound_rank(
        #[case] num_workers: usize,
        #[case] dp_size: u32,
    ) {
        use super::KvRouterPlacement as Policy;
        use aisim_core::replay::PlacementPolicy;
        let mut args = queueing_args();
        args.dp_size = dp_size;
        let mut policy = Policy::new_with_selector_seed(
            &args,
            Some(queueing_router_config()),
            None,
            &topology(num_workers, dp_size, false),
            Some(0),
            WorkerType::Aggregated,
            None,
        )
        .unwrap()
        .with_conversation_affinity(Some(crate::replay::ConversationAffinityConfig {
            ttl_seconds: 1.0,
            ..Default::default()
        }))
        .unwrap();
        let submit = |policy: &mut Policy, id, session: &str, now| {
            policy
                .router
                .on_request_arrival_for_session(
                    &request(id, id as u32),
                    None,
                    Some(session.into()),
                    now,
                )
                .unwrap()
                .admissions
        };
        let commit = |policy: &mut Policy, id, now| {
            <Policy as PlacementPolicy<DirectRequest>>::dispatch_committed(policy, id, now)
                .unwrap();
        };
        let advance = |policy: &mut Policy, now| {
            <Policy as PlacementPolicy<DirectRequest>>::advance_clock(policy, now).unwrap()
        };
        let terminal = |policy: &mut Policy, id, now| {
            <Policy as PlacementPolicy<DirectRequest>>::request_terminal(policy, id, now).unwrap()
        };
        let first = submit(&mut policy, 1, "a", 0.0)[0];
        assert!(submit(&mut policy, 2, "a", 0.0).is_empty());
        assert_eq!(policy.router.affinity_waiting.len(), 1);
        commit(&mut policy, first.uuid, 0.0);
        assert!(advance(&mut policy, 0.0).is_empty());
        // An idle unrelated worker cannot override a binding to a busy rank.
        assert_eq!(policy.router.pending_count(), 1);
        let other = submit(&mut policy, 3, "b", 0.0);
        let other = if other.is_empty() {
            advance(&mut policy, 0.0)
        } else {
            policy.placements(other)
        };
        assert_eq!(other.len(), 1);
        assert_ne!(other[0].scheduler_id, first.worker_idx);
        commit(&mut policy, other[0].request_id, 0.0);
        let released = terminal(&mut policy, first.uuid, 10.0);
        assert_eq!(released.len(), 1);
        assert_eq!(released[0].scheduler_id, first.worker_idx);
        commit(&mut policy, released[0].request_id, 10.0);
        terminal(&mut policy, released[0].request_id, 20.0);
        let key = policy
            .router
            .affinity_id(&request(4, 4), Some("a"))
            .unwrap()
            .unwrap();
        for (now, bound) in [(1019.0, true), (1020.0, false)] {
            advance(&mut policy, now);
            assert_eq!(
                policy
                    .router
                    .affinity
                    .as_ref()
                    .unwrap()
                    .1
                    .query_target(&key, None)
                    .unwrap()
                    .is_some(),
                bound
            );
        }
        // Cancellation during tokenization must release an uncommitted initializer.
        let canceled = submit(&mut policy, 4, "a", 1020.0)[0];
        assert!(submit(&mut policy, 5, "a", 1020.0).is_empty());
        terminal(&mut policy, canceled.uuid, 1020.0);
        let retry = advance(&mut policy, 1020.0);
        assert_eq!(retry.len(), 1);
        assert_eq!(retry[0].request_id, Uuid::from_u128(5));
        <Policy as PlacementPolicy<DirectRequest>>::dispatch_aborted(
            &mut policy,
            retry[0].request_id,
            1020.0,
        )
        .unwrap();
        assert_eq!(policy.router.pending_count(), 0);
        assert!(policy.router.affinity_staged.is_empty());
    }

    #[test]
    fn unknown_policy_class_fails_at_class_entry_and_releases_session_affinity() {
        use super::KvRouterPlacement as Policy;
        use aisim_core::replay::PlacementPolicy;
        use dynamo_scheduler::host::KvSchedulerError;
        let mut policy = Policy::new_with_selector_seed(
            &queueing_args(),
            Some(queueing_router_config()),
            None,
            &topology(1, 1, false),
            Some(0),
            WorkerType::Aggregated,
            None,
        )
        .unwrap()
        .with_conversation_affinity(Some(Default::default()))
        .unwrap();
        let arrive = |policy: &mut Policy, id: u128, policy_class: Option<&str>| {
            let mut request = request(id, id as u32);
            request.policy_class = policy_class.map(str::to_string);
            policy
                .router
                .on_request_arrival_for_session(&request, None, Some("a".into()), 0.0)
        };
        let is_unknown = |error: anyhow::Error| {
            matches!(
                error.downcast_ref::<KvSchedulerError>(),
                Some(KvSchedulerError::UnknownPolicyClass(name)) if name == "unknown"
            )
        };

        // Entering its class at arrival, the request fails and releases its session hold,
        // so the next request for the session is not blocked by it.
        assert!(is_unknown(
            arrive(&mut policy, 1, Some("unknown")).unwrap_err()
        ));
        let first = arrive(&mut policy, 2, None).unwrap().admissions;
        assert_eq!(first.len(), 1);
        // Behind that uncommitted request it waits for the session, and fails only when it
        // enters its class.
        assert!(
            arrive(&mut policy, 3, Some("unknown"))
                .unwrap()
                .admissions
                .is_empty()
        );
        assert_eq!(policy.router.affinity_waiting.len(), 1);
        <Policy as PlacementPolicy<DirectRequest>>::dispatch_committed(
            &mut policy,
            first[0].uuid,
            0.0,
        )
        .unwrap();
        assert!(is_unknown(
            <Policy as PlacementPolicy<DirectRequest>>::advance_clock(&mut policy, 0.0)
                .unwrap_err()
        ));
        assert!(policy.router.affinity_waiting.is_empty());
        assert_eq!(policy.router.pending_count(), 0);
    }

    #[test]
    fn affinity_queue_cost_uses_only_the_bound_rank_cache() {
        use aisim_core::replay::PlacementPolicy;
        let mut args = queueing_args();
        args.dp_size = 2;
        let mut policy = super::KvRouterPlacement::new_with_selector_seed(
            &args,
            Some(queueing_router_config_with_policy(RouterQueuePolicy::Wspt)),
            None,
            &topology(1, 2, false),
            Some(0),
            WorkerType::Aggregated,
            None,
        )
        .unwrap()
        .with_conversation_affinity(Some(Default::default()))
        .unwrap();
        let first = policy
            .router
            .on_request_arrival_for_session(&request(1, 1), None, Some("a".into()), 0.0)
            .unwrap()
            .admissions[0];
        <super::KvRouterPlacement as PlacementPolicy<DirectRequest>>::dispatch_committed(
            &mut policy,
            first.uuid,
            0.0,
        )
        .unwrap();
        policy
            .router
            .on_kv_events(vec![store_event_for_rank(
                0,
                1 - first.worker_idx as u32,
                1,
                77,
                StorageTier::Device,
            )])
            .unwrap();
        for (id, tokens, hashes) in [
            (
                2,
                64,
                Some(ReplayRequestHashes {
                    local_block_hashes: vec![77],
                    sequence_hashes: vec![77],
                }),
            ),
            (3, 16, None),
        ] {
            assert!(
                policy
                    .router
                    .on_request_arrival_for_session(
                        &request_with_priorities(id, id as u32, tokens, 0, 0),
                        hashes,
                        Some("a".into()),
                        0.0,
                    )
                    .unwrap()
                    .admissions
                    .is_empty()
            );
        }
        let released = policy
            .router
            .on_request_completed(first.uuid, 1.0)
            .unwrap()
            .admissions;
        assert_eq!(released[0].uuid, Uuid::from_u128(3));
        assert_eq!(released[0].worker_idx, first.worker_idx);
    }

    #[rstest::rstest]
    #[case(false, false)]
    #[case(false, true)]
    #[case(true, false)]
    #[case(true, true)]
    fn affinity_waiter_refreshes_cache_before_admission(
        #[case] evict: bool,
        #[case] authored_hashes: bool,
    ) {
        use aisim_core::replay::PlacementPolicy;
        let mut policy = super::KvRouterPlacement::new_with_selector_seed(
            &queueing_args(),
            Some(queueing_router_config()),
            None,
            &topology(1, 1, false),
            Some(0),
            WorkerType::Aggregated,
            None,
        )
        .unwrap()
        .with_conversation_affinity(Some(Default::default()))
        .unwrap();
        let waiter = request(3, 7);
        let hash = if authored_hashes {
            77
        } else {
            compute_block_hash_for_seq(&waiter.tokens, 64, BlockHashOptions::default())[0].0
        };
        let stored = || store_event(0, 1, hash, StorageTier::Device);
        if evict {
            policy.router.on_kv_events(vec![stored()]).unwrap();
        }
        policy
            .router
            .on_request_arrival_for_session(&request(1, 1), None, Some("busy".into()), 0.0)
            .unwrap();
        assert!(
            policy
                .router
                .on_request_arrival_for_session(
                    &request_with_priorities(2, 2, 16, 0, 0),
                    None,
                    Some("a".into()),
                    0.0,
                )
                .unwrap()
                .admissions
                .is_empty()
        );
        let hashes = authored_hashes.then(|| ReplayRequestHashes {
            local_block_hashes: vec![hash],
            sequence_hashes: vec![hash],
        });
        assert!(
            policy
                .router
                .on_request_arrival_for_session(&waiter, hashes, Some("a".into()), 0.0,)
                .unwrap()
                .admissions
                .is_empty()
        );
        assert_eq!(policy.router.affinity_waiting.len(), 1);
        let mut event = stored();
        if evict {
            event.event.data = KvCacheEventData::Cleared;
        }
        policy.router.on_kv_events(vec![event]).unwrap();
        let initializer = policy
            .router
            .on_request_completed(Uuid::from_u128(1), 1.0)
            .unwrap()
            .admissions;
        assert_eq!(initializer[0].uuid, Uuid::from_u128(2));
        <super::KvRouterPlacement as PlacementPolicy<DirectRequest>>::dispatch_committed(
            &mut policy,
            initializer[0].uuid,
            1.0,
        )
        .unwrap();
        let released = <super::KvRouterPlacement as PlacementPolicy<DirectRequest>>::advance_clock(
            &mut policy,
            1.0,
        )
        .unwrap();
        assert_eq!(released.len(), 1);
        assert_eq!(released[0].request_id, Uuid::from_u128(3));
        assert_eq!(
            released[0].reported_overlap_tokens,
            if evict { 0 } else { 64 }
        );
    }

    #[rstest::rstest]
    #[case(false)]
    #[case(true)]
    fn affinity_clock_does_not_drain_on_decay_and_abort_releases_capacity(#[case] affinity: bool) {
        use aisim_core::replay::PlacementPolicy;
        let mut config = queueing_router_config();
        config.router_prefill_load_model = RouterPrefillLoadModel::Ais;
        let mut policy = super::KvRouterPlacement::new_with_selector_seed(
            &queueing_args(),
            Some(config),
            Some(estimator(Duration::from_secs(10))),
            &topology(1, 1, false),
            Some(0),
            WorkerType::Aggregated,
            None,
        )
        .unwrap()
        .with_conversation_affinity(affinity.then(Default::default))
        .unwrap();
        for (id, session) in [(1, "a"), (2, "b")] {
            let result = policy
                .router
                .on_request_arrival_for_session(
                    &request(id, id as u32),
                    None,
                    Some(session.into()),
                    0.0,
                )
                .unwrap();
            assert_eq!(result.admissions.len(), usize::from(id == 1));
        }
        assert!(
            <super::KvRouterPlacement as PlacementPolicy<DirectRequest>>::advance_clock(
                &mut policy,
                0.0
            )
            .unwrap()
            .is_empty()
        );
        assert!(
            <super::KvRouterPlacement as PlacementPolicy<DirectRequest>>::advance_clock(
                &mut policy,
                10_000.0
            )
            .unwrap()
            .is_empty()
        );
        assert_eq!(policy.router.pending_count(), 1);
        <super::KvRouterPlacement as PlacementPolicy<DirectRequest>>::dispatch_aborted(
            &mut policy,
            Uuid::from_u128(1),
            10_000.0,
        )
        .unwrap();
        assert!(
            policy
                .router
                .debug_snapshot(10_000.0)
                .active_blocks_by_worker
                .iter()
                .all(|(_, blocks)| *blocks == 0)
        );
        let released = <super::KvRouterPlacement as PlacementPolicy<DirectRequest>>::advance_clock(
            &mut policy,
            10_000.0,
        )
        .unwrap();
        assert_eq!(released.len(), 1);
        assert_eq!(released[0].request_id, Uuid::from_u128(2));
    }

    #[test]
    fn affinity_table_full_routes_without_affinity() {
        use super::{KvRouterPlacement as Policy, SessionAffinity, SessionAffinityConfig};
        use aisim_core::replay::PlacementPolicy;
        let mut policy = Policy::new_with_selector_seed(
            &replay_args(),
            None,
            None,
            &topology(1, 1, false),
            Some(0),
            WorkerType::Aggregated,
            None,
        )
        .unwrap();
        let mut config = SessionAffinityConfig::new(Duration::from_secs(60));
        config.max_entries = 1;
        policy.router.affinity = Some((
            Default::default(),
            SessionAffinity::with_manual_clock(config, policy.router.decay_time_epoch).unwrap(),
        ));
        for (id, session) in [(1, "a"), (2, "b"), (3, "a")] {
            let admitted = policy
                .router
                .on_request_arrival_for_session(
                    &request(id, id as u32),
                    None,
                    Some(session.into()),
                    id as f64,
                )
                .unwrap()
                .admissions;
            assert_eq!(admitted.len(), 1);
            assert_eq!(
                policy
                    .router
                    .affinity_staged
                    .contains_key(&admitted[0].uuid),
                session == "a"
            );
            <Policy as PlacementPolicy<DirectRequest>>::dispatch_committed(
                &mut policy,
                admitted[0].uuid,
                id as f64,
            )
            .unwrap();
            <Policy as PlacementPolicy<DirectRequest>>::request_terminal(
                &mut policy,
                admitted[0].uuid,
                id as f64,
            )
            .unwrap();
        }
    }

    struct FixedPrefillLoadEstimator {
        duration: Duration,
    }

    impl PrefillLoadEstimator for FixedPrefillLoadEstimator {
        fn predict_prefill_duration(
            &self,
            _batch_size: usize,
            _effective_isl: usize,
            _prefix: usize,
        ) -> anyhow::Result<Duration> {
            Ok(self.duration)
        }
    }

    fn replay_args() -> MockerConfig {
        MockerConfig::from_value(serde_json::json!({
            "engine": {
                "block_size": 64,
                "max_num_batched_tokens": 256
            }
        }))
        .unwrap()
    }

    fn queueing_args() -> MockerConfig {
        MockerConfig::from_value(serde_json::json!({
            "engine": {
                "block_size": 64,
                "max_num_batched_tokens": 64
            }
        }))
        .unwrap()
    }

    fn router_config() -> KvRouterConfig {
        KvRouterConfig {
            router_track_prefill_tokens: true,
            router_prefill_load_model: RouterPrefillLoadModel::Ais,
            ..KvRouterConfig::default()
        }
    }

    fn queueing_router_config() -> KvRouterConfig {
        queueing_router_config_with_policy(RouterQueuePolicy::Fcfs)
    }

    fn queueing_router_config_with_policy(policy: RouterQueuePolicy) -> KvRouterConfig {
        KvRouterConfig {
            router_queue_threshold: Some(0.5),
            router_queue_policy: policy,
            ..KvRouterConfig::default()
        }
    }

    fn estimator(duration: Duration) -> ReplayPrefillLoadEstimator {
        Arc::new(FixedPrefillLoadEstimator { duration })
    }

    fn request(uuid: u128, token: u32) -> DirectRequest {
        request_with_priorities(uuid, token, 64, 0, 0)
    }

    fn request_with_priorities(
        uuid: u128,
        token: u32,
        input_tokens: usize,
        priority: i32,
        strict_priority: u32,
    ) -> DirectRequest {
        DirectRequest {
            tokens: vec![token; input_tokens],
            max_output_tokens: 2,
            output_token_ids: None,
            uuid: Some(Uuid::from_u128(uuid)),
            dp_rank: 0,
            preferred_dp_rank: None,
            preferred_prefill_dp_rank: None,
            kv_hints: None,
            arrival_timestamp_ms: Some(0.0),
            priority,
            strict_priority,
            policy_class: None,
            replay_context: None,
            images: Vec::new(),
            cache_salt: None,
        }
    }

    #[test]
    fn unhandled_request_fields_are_rejected_instead_of_dropped() {
        let mut router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
        let mut request = request(1, 7);
        request.kv_hints = Some(aisim_core::replay::AuthoredKvHints {
            source_worker: 0,
            source_dp_rank: 0,
        });
        let error = router.on_request_arrival(&request, None, 0.0).unwrap_err();
        assert!(error.to_string().contains("authored KV fetch hints"));
        assert_eq!(router.pending_count(), 0);
        request.kv_hints = None;
        request.images.push(aisim_core::engine::ImageSpec {
            identity: 1,
            token_start: 0,
            token_end: 1,
            encoder: aisim_core::engine::EncoderShape {
                sequences: 1,
                patch_tokens: 1,
                transformer_tokens: 1,
                output_tokens: 1,
            },
            embedding_bytes: 1,
        });
        let error = router.on_request_arrival(&request, None, 0.0).unwrap_err();
        assert!(error.to_string().contains("image requests"));
        assert_eq!(router.pending_count(), 0);
        request.images.clear();
        assert_eq!(
            router
                .on_request_arrival(&request, None, 0.0)
                .unwrap()
                .admissions
                .len(),
            1
        );
    }

    #[test]
    fn length_only_execution_tokens_are_rejected_without_replay_hashes() {
        let router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
        let mut request = request(1, 7);
        request.replay_context = Some(ReplayRequestContext {
            agentic: None,
            authored_id: "length-only".into(),
            session_id: None,
            turn_index: None,
            metadata: Value::Null,
            prompt_token_source: ReplayPromptTokenSource::LengthOnlySynthetic,
        });

        let error =
            match router.build_pending_request(&request, request.max_output_tokens, None, None) {
                Ok(_) => panic!("length-only request unexpectedly reached KV placement"),
                Err(error) => error,
            };
        assert!(
            error
                .to_string()
                .contains("requires authored prompt token IDs or replay hashes"),
            "{error}"
        );
    }

    fn store_event(
        worker_id: WorkerId,
        event_id: u64,
        tokens_hash: u64,
        storage_tier: StorageTier,
    ) -> RouterEvent {
        store_event_for_rank(worker_id, 0, event_id, tokens_hash, storage_tier)
    }

    fn store_event_for_rank(
        worker_id: WorkerId,
        dp_rank: u32,
        event_id: u64,
        tokens_hash: u64,
        storage_tier: StorageTier,
    ) -> RouterEvent {
        RouterEvent::with_storage_tier(
            worker_id,
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: None,
                    start_position: None,
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(event_id),
                        tokens_hash: LocalBlockHash(tokens_hash),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank,
            },
            storage_tier,
        )
    }

    #[test]
    fn a_seed_reaches_a_configured_selection_policy() {
        let mut policy = NamedTempFile::new().unwrap();
        write!(
            policy,
            "worker_selection: {{aggregated: {{type: dynamo-default-cost-fn}}}}"
        )
        .unwrap();
        let picks = |seed| {
            let config = KvRouterConfig {
                router_policy_config: Some(policy.path().display().to_string()),
                router_temperature: 1.0,
                ..Default::default()
            };
            let mut router = OfflineReplayRouter::new_with_selector_seed(
                &replay_args(),
                Some(config),
                None,
                &[false; 8],
                Some(seed),
                WorkerType::Aggregated,
                None,
            )
            .unwrap();
            let mut pick = |number| {
                let request = request(number, 7);
                let effects = router.on_request_arrival(&request, None, 0.0).unwrap();
                effects.admissions[0].worker_idx
            };
            (1..=32).map(&mut pick).collect::<Vec<_>>()
        };
        assert_eq!(picks(7), picks(7));
        assert_ne!(picks(7), picks(8));
    }

    #[test]
    fn session_identity_reaches_scheduling_request() {
        let router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
        let request = request(1, 7);
        let mut pending = router
            .build_pending_request(
                &request,
                request.max_output_tokens,
                None,
                Some("session-a".to_string()),
            )
            .unwrap();
        let scheduling_request = pending.scheduling_request(FxHashMap::default());

        assert_eq!(
            scheduling_request
                .session_context
                .as_ref()
                .map(|context| context.session_id()),
            Some("session-a")
        );
    }

    #[test]
    fn keyed_replay_hashes_derive_tracking_identities_from_tokens() {
        let mut key_file = NamedTempFile::new().unwrap();
        key_file.write_all(&[0x39; 32]).unwrap();
        let config = KvRouterConfig {
            router_tracking_hash: TrackingHashAlgorithm::KeyedXxh3V1,
            router_tracking_key_file: Some(key_file.path().to_path_buf()),
            router_tracking_key_id: Some("2026-01".to_string()),
            ..Default::default()
        };
        let router = OfflineReplayRouter::new(&replay_args(), Some(config), None, 1).unwrap();
        let request = request(1, 7);
        let replay_hashes = ReplayRequestHashes::from_tokens(&request.tokens, router.block_size);
        let expected = router.config.compute_seq_hashes_for_tracking_with_context(
            &router.tracking_hash,
            router.tracking_hash_scope(),
            &request.tokens,
            None,
            BlockHashOptions::default(),
            None,
        );

        let pending = router
            .build_pending_request(
                &request,
                request.max_output_tokens,
                Some(replay_hashes.clone()),
                None,
            )
            .unwrap();

        assert_eq!(pending.token_seq, expected);
        assert_ne!(pending.token_seq, Some(replay_hashes.sequence_hashes));
    }

    fn cache_salt_request(uuid: u128, cache_salt: Option<&str>) -> DirectRequest {
        DirectRequest {
            cache_salt: cache_salt.map(str::to_owned),
            ..request(uuid, 7)
        }
    }

    /// A request list reaches the router without replay hashes. Its salted
    /// requests still have to match what the engine publishes for the salt.
    #[test]
    fn request_list_cache_salt_selects_the_engine_cache_namespace() {
        let mut router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
        let block_size = router.block_size;
        let published = |cache_salt| {
            ReplayRequestHashes::from_tokens_with_cache_salt(
                &request(0, 7).tokens,
                block_size,
                cache_salt,
            )
        };
        // The worker holds the one-block prompt under salt "a".
        router
            .on_kv_events(vec![store_event(
                0,
                1,
                published(Some("a")).local_block_hashes[0],
                StorageTier::Device,
            )])
            .unwrap();

        // Routing overlap and the worker's active blocks after each arrival.
        // Active blocks are shared only inside a namespace, and an empty salt
        // is the unsalted one.
        let namespaces = [Some("a"), Some("b"), None, Some(""), Some("a")];
        let mut observed = Vec::new();
        for (index, cache_salt) in namespaces.into_iter().enumerate() {
            let request = cache_salt_request(index as u128 + 1, cache_salt);
            let effects = router.on_request_arrival(&request, None, 0.0).unwrap();
            observed.push((
                effects.admissions[0].best_available_overlap_blocks,
                router.debug_snapshot(0.0).active_blocks_by_worker[0].1,
            ));
        }
        assert_eq!(observed, [(1, 1), (0, 2), (0, 3), (0, 3), (1, 3)]);

        // Public tracking identities are the engine's sequence hashes.
        for cache_salt in namespaces {
            let request = cache_salt_request(9, cache_salt);
            let pending = router
                .build_pending_request(&request, request.max_output_tokens, None, None)
                .unwrap();
            assert_eq!(
                pending.token_seq,
                Some(published(cache_salt).sequence_hashes),
                "{cache_salt:?}"
            );
        }
    }

    #[rstest::rstest]
    #[case::request_list(false)]
    #[case::replay_hashes(true)]
    fn keyed_tracking_identities_follow_the_cache_salt(#[case] with_replay_hashes: bool) {
        let mut key_file = NamedTempFile::new().unwrap();
        key_file.write_all(&[0x39; 32]).unwrap();
        let config = KvRouterConfig {
            router_tracking_hash: TrackingHashAlgorithm::KeyedXxh3V1,
            router_tracking_key_file: Some(key_file.path().to_path_buf()),
            router_tracking_key_id: Some("2026-01".to_string()),
            ..Default::default()
        };
        let router = OfflineReplayRouter::new(&replay_args(), Some(config), None, 1).unwrap();
        let identities = |cache_salt: Option<&str>| {
            let request = cache_salt_request(1, cache_salt);
            let replay_hashes = with_replay_hashes.then(|| {
                ReplayRequestHashes::from_tokens_with_cache_salt(
                    &request.tokens,
                    router.block_size,
                    cache_salt,
                )
            });
            router
                .build_pending_request(&request, request.max_output_tokens, replay_hashes, None)
                .unwrap()
                .token_seq
                .expect("active blocks are tracked")
        };
        let unsalted = identities(None);
        assert_eq!(unsalted.len(), 1);
        assert_eq!(identities(Some("")), unsalted);
        assert_eq!(identities(Some("a")), identities(Some("a")));
        assert_ne!(identities(Some("a")), unsalted);
        assert_ne!(identities(Some("a")), identities(Some("b")));
    }

    #[test]
    fn lower_tier_events_are_indexed_outside_the_primary_tree() {
        let mut indexer = SyncReplayIndexer::new(64);
        let worker = WorkerWithDpRank::new(7, 0);

        indexer
            .apply_event(store_event(7, 1, 101, StorageTier::HostPinned))
            .unwrap();
        assert_eq!(indexer.debug_snapshot().total_cached_blocks, 0);
        let tiered = indexer.find_matches_for_hashes(vec![LocalBlockHash(101)]);
        assert_eq!(tiered.device.overlap_scores.scores.get(&worker), None);
        assert_eq!(
            tiered.lower_tier[&StorageTier::HostPinned]
                .hits
                .get(&worker),
            Some(&1)
        );

        indexer
            .apply_event(store_event(7, 2, 101, StorageTier::Device))
            .unwrap();
        assert_eq!(indexer.debug_snapshot().total_cached_blocks, 1);

        indexer.remove_worker(7).unwrap();
        let tiered = indexer.find_matches_for_hashes(vec![LocalBlockHash(101)]);
        assert!(tiered.device.overlap_scores.scores.is_empty());
        assert!(
            tiered
                .lower_tier
                .values()
                .all(|matches| matches.hits.is_empty())
        );
    }

    /// One store event covering a whole prompt, as AISimulate relays a
    /// cluster-shared G2 pool's residency (`HostPinned`) to each subscribed rank.
    fn prompt_store_event(
        worker_id: WorkerId,
        event_id: u64,
        local_hashes: &[LocalBlockHash],
        storage_tier: StorageTier,
    ) -> RouterEvent {
        chain_store_event(worker_id, event_id, 0, local_hashes, storage_tier)
    }

    /// Stores `local_hashes` as prompt blocks `first..`, chained under block
    /// `first - 1` so a lower tier can continue a device match.
    fn chain_store_event(
        worker_id: WorkerId,
        event_id: u64,
        first: usize,
        local_hashes: &[LocalBlockHash],
        storage_tier: StorageTier,
    ) -> RouterEvent {
        let block_hash = |index: usize| ExternalSequenceBlockHash(1_000 + index as u64);
        RouterEvent::with_storage_tier(
            worker_id,
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: first.checked_sub(1).map(block_hash),
                    start_position: None,
                    blocks: local_hashes
                        .iter()
                        .enumerate()
                        .map(|(offset, hash)| KvCacheStoredBlockData {
                            block_hash: block_hash(first + offset),
                            tokens_hash: *hash,
                            mm_extra_info: None,
                        })
                        .collect(),
                }),
                dp_rank: 0,
            },
            storage_tier,
        )
    }

    #[test]
    fn host_pinned_hits_are_weighted_into_offline_placement() {
        let mut router = OfflineReplayRouter::new(&replay_args(), Some(router_config()), None, 2)
            .expect("router construction");
        let target = request_with_priorities(1, 7, 256, 0, 0);
        let local_hashes = compute_block_hash_for_seq(
            &target.tokens,
            router.block_size,
            BlockHashOptions::default(),
        );
        assert_eq!(local_hashes.len(), 4);
        router
            .on_kv_events(vec![prompt_store_event(
                1,
                1,
                &local_hashes,
                StorageTier::HostPinned,
            )])
            .unwrap();

        let effects = router.on_request_arrival(&target, None, 0.0).unwrap();
        // Four G2 blocks at the default host_cache_hit_weight of 0.75 score
        // three effective blocks, counted the same way for best and selected.
        assert_eq!(
            effects.admissions,
            vec![WorkerAdmission {
                uuid: Uuid::from_u128(1),
                worker_idx: 1,
                overlap_blocks: 3,
                best_available_overlap_blocks: 3,
                isl_blocks: 4,
                kv_fetch_source: None,
            }]
        );
    }

    #[test]
    fn host_pinned_blocks_extend_a_partial_device_match() {
        let mut router = OfflineReplayRouter::new(&replay_args(), Some(router_config()), None, 2)
            .expect("router construction");
        let target = request_with_priorities(1, 7, 256, 0, 0);
        let local_hashes = compute_block_hash_for_seq(
            &target.tokens,
            router.block_size,
            BlockHashOptions::default(),
        );
        assert_eq!(local_hashes.len(), 4);
        // Worker 1 holds block 0 in G1 and blocks 1..4 in G2.
        router
            .on_kv_events(vec![
                chain_store_event(1, 1, 0, &local_hashes[..1], StorageTier::Device),
                chain_store_event(1, 2, 1, &local_hashes[1..], StorageTier::HostPinned),
            ])
            .unwrap();

        let effects = router.on_request_arrival(&target, None, 0.0).unwrap();
        // One G1 block plus three G2 blocks at 0.75 is 3.25, rounded to 3.
        // Without the device-to-host continuation the G2 chain would not match.
        assert_eq!(
            effects.admissions,
            vec![WorkerAdmission {
                uuid: Uuid::from_u128(1),
                worker_idx: 1,
                overlap_blocks: 3,
                best_available_overlap_blocks: 3,
                isl_blocks: 4,
                kv_fetch_source: None,
            }]
        );
    }

    #[test]
    fn test_prefill_load_estimator_decays_offline_router_active_tokens() {
        let mut router = OfflineReplayRouter::new(
            &replay_args(),
            Some(router_config()),
            Some(estimator(Duration::from_secs(10))),
            1,
        )
        .unwrap();

        let effects = router
            .on_request_arrival(&request(1, 7), None, 0.0)
            .unwrap();
        assert_eq!(effects.admissions.len(), 1);
        assert_eq!(
            router.debug_snapshot(0.0).active_tokens_by_worker,
            vec![(0, 64)]
        );
        assert_eq!(
            router.debug_snapshot(5_000.0).active_tokens_by_worker,
            vec![(0, 32)]
        );
        assert_eq!(
            router.debug_snapshot(10_000.0).active_tokens_by_worker,
            vec![(0, 0)]
        );
    }

    #[test]
    fn test_single_worker_router_honors_queue_threshold() {
        let mut router =
            OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
                .unwrap();

        let first = router
            .on_request_arrival(&request(1, 7), None, 0.0)
            .unwrap();
        assert_eq!(first.admissions.len(), 1);

        let second = router
            .on_request_arrival(&request(2, 8), None, 0.0)
            .unwrap();
        assert!(second.admissions.is_empty());
        assert_eq!(router.pending_count(), 1);
        assert_eq!(
            router
                .debug_snapshot(0.0)
                .pending
                .into_iter()
                .map(|request| request.uuid)
                .collect::<Vec<_>>(),
            vec![Uuid::from_u128(2)]
        );
    }

    #[test]
    fn attention_dp_routes_one_mocker_worker_across_rank_targets() {
        let mut args = queueing_args();
        args.dp_size = 2;
        let mut router =
            OfflineReplayRouter::new(&args, Some(queueing_router_config()), None, 1).unwrap();

        let first = router
            .on_request_arrival(&request(1, 7), None, 0.0)
            .unwrap();
        let second = router
            .on_request_arrival(&request(2, 8), None, 0.0)
            .unwrap();
        let mut targets = first
            .admissions
            .into_iter()
            .chain(second.admissions)
            .map(|admission| admission.worker_idx)
            .collect::<Vec<_>>();
        targets.sort_unstable();

        assert_eq!(targets, vec![0, 1]);
        assert_eq!(router.pending_count(), 0);
    }

    #[test]
    fn attention_dp_kv_router_routes_cached_prefix_to_matching_rank() {
        let mut args = replay_args();
        args.dp_size = 2;
        let mut router = OfflineReplayRouter::new(&args, Some(router_config()), None, 1).unwrap();
        let target = request(1, 7);
        let hashes = ReplayRequestHashes::from_tokens(&target.tokens, router.block_size);

        router
            .on_kv_events(vec![store_event_for_rank(
                0,
                1,
                1,
                hashes.local_block_hashes[0],
                StorageTier::Device,
            )])
            .unwrap();

        let effects = router
            .on_request_arrival(&target, Some(hashes), 0.0)
            .unwrap();
        assert_eq!(
            effects.admissions,
            vec![WorkerAdmission {
                uuid: Uuid::from_u128(1),
                worker_idx: 1,
                overlap_blocks: 1,
                best_available_overlap_blocks: 1,
                isl_blocks: 1,
                kv_fetch_source: None,
            }]
        );
    }

    #[test]
    fn prompt_token_lookup_scores_indexed_prefix() {
        let mut router = OfflineReplayRouter::new(&replay_args(), Some(router_config()), None, 2)
            .expect("router construction");
        let target = request(1, 7);
        let local_hashes = compute_block_hash_for_seq(
            &target.tokens,
            router.block_size,
            BlockHashOptions::default(),
        );
        router
            .on_kv_events(vec![store_event(
                1,
                1,
                local_hashes[0].0,
                StorageTier::Device,
            )])
            .unwrap();

        let effects = router.on_request_arrival(&target, None, 0.0).unwrap();
        assert_eq!(
            effects.admissions,
            vec![WorkerAdmission {
                uuid: Uuid::from_u128(1),
                worker_idx: 1,
                overlap_blocks: 1,
                best_available_overlap_blocks: 1,
                isl_blocks: 1,
                kv_fetch_source: None,
            }]
        );
    }

    #[test]
    fn canceled_pending_request_is_not_admitted_after_capacity_frees() {
        let mut router =
            OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
                .unwrap();

        assert_eq!(
            router
                .on_request_arrival(&request(1, 7), None, 0.0)
                .unwrap()
                .admissions
                .len(),
            1
        );
        assert!(
            router
                .on_request_arrival(&request(2, 8), None, 0.0)
                .unwrap()
                .admissions
                .is_empty()
        );
        assert!(router.cancel_pending(Uuid::from_u128(2)));
        assert!(!router.cancel_pending(Uuid::from_u128(2)));
        assert_eq!(router.pending_count(), 0);

        let effects = router
            .on_request_completed(Uuid::from_u128(1), 1.0)
            .unwrap();
        assert!(effects.admissions.is_empty());
    }

    #[test]
    fn policy_mapping_and_model_selection_use_shared_replay_queue_logic() {
        let path =
            std::env::temp_dir().join(format!("dynamo-replay-policy-{}.yaml", Uuid::new_v4()));
        std::fs::write(
            &path,
            r#"
policy_classes:
  - name: root
    quantum: 1
models:
  replay-model:
    default_policy_class: latency
    policy_classes:
      - name: latency
        quantum: 1
        prefill_busy_threshold: 0
        request_queue_limit_per_worker: 1
      - name: interactive
        quantum: 1
        prefill_busy_threshold: 0
        request_queue_limit_per_worker: 0
      - name: batch
        quantum: 4
        prefill_busy_threshold: 1024
"#,
        )
        .unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(path.display().to_string()),
            ..KvRouterConfig::default()
        }
        .with_policy_model_name(Some("replay-model".to_string()));
        let mut router = OfflineReplayRouter::new(&queueing_args(), Some(config), None, 1).unwrap();
        std::fs::remove_file(path).unwrap();

        let mut active = request(1, 1);
        active.policy_class = Some("interactive".to_string());
        assert_eq!(
            router
                .on_request_arrival(&active, None, 0.0)
                .unwrap()
                .admissions
                .len(),
            1
        );

        let mut mapped_batch = request(2, 2);
        mapped_batch.policy_class = Some("batch".to_string());
        assert_eq!(
            router
                .on_request_arrival(&mapped_batch, None, 0.0)
                .unwrap()
                .admissions
                .len(),
            1,
            "batch should select its own class and use its higher busy threshold"
        );

        let mut cached_latency = request(3, 3);
        cached_latency.policy_class = Some("latency".to_string());
        let cached_hashes =
            ReplayRequestHashes::from_tokens(&cached_latency.tokens, router.block_size);
        router
            .on_kv_events(vec![store_event(
                0,
                1,
                cached_hashes.local_block_hashes[0],
                StorageTier::Device,
            )])
            .unwrap();
        assert!(
            router
                .on_request_arrival(&cached_latency, Some(cached_hashes), 0.0)
                .unwrap()
                .admissions
                .is_empty(),
            "latency should queue while the worker is busy"
        );

        let mut fail_fast = request(4, 4);
        fail_fast.policy_class = Some("interactive".to_string());
        let error = router
            .on_request_arrival(&fail_fast, None, 0.0)
            .unwrap_err();
        let rejection = error
            .downcast_ref::<dynamo_admission::host::QueueRejection>()
            .expect("replay should preserve the typed queue rejection");
        assert_eq!(rejection.policy_class, "interactive");
        assert_eq!(rejection.current, 0);
        assert_eq!(rejection.limit, 0);

        router.add_worker(1, false).unwrap();
        let mut uncached_latency = request(5, 5);
        uncached_latency.policy_class = Some("latency".to_string());
        assert!(
            router
                .on_request_arrival(&uncached_latency, None, 0.0)
                .unwrap()
                .admissions
                .is_empty(),
            "an uncached request should join the same latency backlog under the raised limit"
        );
        assert_eq!(router.pending_count(), 2);

        router.remove_worker(1).unwrap();
        let mut root_class = request(6, 6);
        root_class.policy_class = Some("root".to_string());
        let error = router
            .on_request_arrival(&root_class, None, 0.0)
            .unwrap_err();
        assert!(
            matches!(
                error.downcast_ref::<dynamo_scheduler::host::KvSchedulerError>(),
                Some(dynamo_scheduler::host::KvSchedulerError::UnknownPolicyClass(name))
                    if name == "root"
            ),
            "a root class name is unknown to the model profile: {error:?}"
        );
        assert_eq!(router.pending_count(), 2);

        let error = router
            .on_request_arrival(&request(7, 7), None, 0.0)
            .unwrap_err();
        let rejection = error
            .downcast_ref::<dynamo_admission::host::QueueRejection>()
            .expect("worker removal should retain the typed queue rejection");
        assert_eq!(
            rejection.policy_class, "latency",
            "an omitted name uses the model's default class"
        );
        assert_eq!(rejection.current, 2);
        assert_eq!(rejection.limit, 1);
        assert_eq!(router.pending_count(), 2);
    }

    #[test]
    fn replay_snapshot_ignores_removed_worker_cache() {
        let path =
            std::env::temp_dir().join(format!("dynamo-replay-policy-{}.yaml", Uuid::new_v4()));
        std::fs::write(
            &path,
            r#"
policy_classes:
  - name: standard
    quantum: 1
    prefill_busy_threshold: 0
"#,
        )
        .unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(path.display().to_string()),
            ..KvRouterConfig::default()
        };
        let mut router = OfflineReplayRouter::new(&queueing_args(), Some(config), None, 2).unwrap();
        std::fs::remove_file(path).unwrap();

        let target = request(2, 2);
        let target_hashes = ReplayRequestHashes::from_tokens(&target.tokens, router.block_size);
        router
            .on_kv_events(vec![store_event(
                1,
                1,
                target_hashes.local_block_hashes[0],
                StorageTier::Device,
            )])
            .unwrap();
        router.remove_worker(1).unwrap();

        router
            .on_request_arrival(&request(1, 1), None, 0.0)
            .unwrap();
        assert!(
            router
                .on_request_arrival(&target, Some(target_hashes), 0.0)
                .unwrap()
                .admissions
                .is_empty()
        );
        let stats = router.pending.class_stats(0);
        assert_eq!(
            (stats.requests, stats.raw_isl_tokens, stats.cached_tokens),
            (1, 64, 0),
            "cache state from a removed worker must not reach the queued snapshot"
        );

        let cached = request(3, 3);
        let cached_hashes = ReplayRequestHashes::from_tokens(&cached.tokens, router.block_size);
        router
            .on_kv_events(vec![store_event(
                0,
                2,
                cached_hashes.local_block_hashes[0],
                StorageTier::Device,
            )])
            .unwrap();
        assert!(
            router
                .on_request_arrival(&cached, Some(cached_hashes), 0.0)
                .unwrap()
                .admissions
                .is_empty()
        );
        let stats = router.pending.class_stats(0);
        assert_eq!(
            (stats.requests, stats.raw_isl_tokens, stats.cached_tokens),
            (2, 128, 64)
        );
    }

    #[test]
    fn strict_priority_precedes_each_offline_queue_policy() {
        for policy in [
            RouterQueuePolicy::Fcfs,
            RouterQueuePolicy::Lcfs,
            RouterQueuePolicy::Wspt,
        ] {
            let mut router = OfflineReplayRouter::new(
                &queueing_args(),
                Some(queueing_router_config_with_policy(policy)),
                None,
                1,
            )
            .unwrap();
            router
                .on_request_arrival(&request(1, 1), None, 0.0)
                .unwrap();
            router
                .on_request_arrival(&request_with_priorities(2, 2, 1, 1_000_000, 0), None, 0.0)
                .unwrap();
            router
                .on_request_arrival(&request_with_priorities(3, 3, 64, 0, 1), None, 1_000.0)
                .unwrap();

            let pending = router
                .debug_snapshot(1_000.0)
                .pending
                .into_iter()
                .map(|request| request.uuid)
                .collect::<Vec<_>>();
            assert_eq!(pending, vec![Uuid::from_u128(3), Uuid::from_u128(2)]);
        }
    }

    #[test]
    fn equal_strict_tiers_retain_offline_queue_policy_ordering() {
        let cases = [
            (RouterQueuePolicy::Fcfs, vec![2, 3]),
            (RouterQueuePolicy::Lcfs, vec![3, 2]),
            (RouterQueuePolicy::Wspt, vec![3, 2]),
        ];

        for (policy, expected) in cases {
            let mut router = OfflineReplayRouter::new(
                &queueing_args(),
                Some(queueing_router_config_with_policy(policy)),
                None,
                1,
            )
            .unwrap();
            router
                .on_request_arrival(&request(1, 1), None, 0.0)
                .unwrap();
            router
                .on_request_arrival(&request_with_priorities(2, 2, 64, 0, 4), None, 0.0)
                .unwrap();
            router
                .on_request_arrival(&request_with_priorities(3, 3, 1, 0, 4), None, 100.0)
                .unwrap();

            let pending = router
                .debug_snapshot(100.0)
                .pending
                .into_iter()
                .map(|request| request.uuid.as_u128())
                .collect::<Vec<_>>();
            assert_eq!(pending, expected);
        }
    }

    #[test]
    fn soft_priority_orders_within_an_offline_strict_tier() {
        let mut router =
            OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
                .unwrap();
        router
            .on_request_arrival(&request(1, 1), None, 0.0)
            .unwrap();
        router
            .on_request_arrival(&request_with_priorities(2, 2, 64, 0, 2), None, 0.0)
            .unwrap();
        router
            .on_request_arrival(&request_with_priorities(3, 3, 64, 1_000, 2), None, 100.0)
            .unwrap();

        let pending = router
            .debug_snapshot(100.0)
            .pending
            .into_iter()
            .map(|request| request.uuid)
            .collect::<Vec<_>>();
        assert_eq!(pending, vec![Uuid::from_u128(3), Uuid::from_u128(2)]);
    }

    #[test]
    fn edf_offline_queue_orders_by_virtual_due_time_without_priority_modifiers() {
        let path = std::env::temp_dir().join(format!("dynamo-replay-edf-{}.yaml", Uuid::new_v4()));
        std::fs::write(
            &path,
            r#"
policy_classes:
  - name: standard
    quantum: 64
    slo_ttft_ms: 250
    prefill_busy_threshold_frac: 0.5
"#,
        )
        .unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(path.display().to_string()),
            ..KvRouterConfig::default()
        };
        let mut router = OfflineReplayRouter::new(&queueing_args(), Some(config), None, 1).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(router.profile.class(0).queue_policy, RouterQueuePolicy::Edf);

        router
            .on_request_arrival(&request(1, 1), None, 0.0)
            .unwrap();
        // Each class due time counts from the virtual arrival, so later arrivals keep their
        // order; soft and strict priority do not move them ahead.
        for (uuid, priority, strict_priority, now_ms) in
            [(2, 0, 0, 10.0), (3, 1_000_000, 9, 20.0), (4, 0, 0, 30.0)]
        {
            router
                .on_request_arrival(
                    &request_with_priorities(uuid, uuid as u32, 64, priority, strict_priority),
                    None,
                    now_ms,
                )
                .unwrap();
        }
        let pending = router
            .debug_snapshot(30.0)
            .pending
            .into_iter()
            .map(|request| request.uuid.as_u128())
            .collect::<Vec<_>>();
        assert_eq!(pending, [2, 3, 4]);

        // A passed class budget neither rejects nor delays a queued request.
        let admitted = router
            .on_request_completed(Uuid::from_u128(1), 10_000.0)
            .unwrap();
        assert_eq!(admitted_uuids(admitted), [Uuid::from_u128(2)]);
        assert_eq!(router.pending_count(), 2);
    }

    #[test]
    fn test_scaled_down_router_matches_fresh_single_worker_queueing() {
        let mut fresh =
            OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
                .unwrap();
        fresh.on_request_arrival(&request(1, 7), None, 0.0).unwrap();
        fresh.on_request_arrival(&request(2, 8), None, 0.0).unwrap();

        let mut scaled =
            OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 2)
                .unwrap();
        scaled.remove_worker(1).unwrap();
        scaled
            .on_request_arrival(&request(1, 7), None, 0.0)
            .unwrap();
        scaled
            .on_request_arrival(&request(2, 8), None, 0.0)
            .unwrap();

        assert_eq!(scaled.pending_count(), fresh.pending_count());
        assert_eq!(
            scaled
                .debug_snapshot(0.0)
                .pending
                .into_iter()
                .map(|request| request.uuid)
                .collect::<Vec<_>>(),
            fresh
                .debug_snapshot(0.0)
                .pending
                .into_iter()
                .map(|request| request.uuid)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_router_can_scale_from_zero_workers() {
        let mut router =
            OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
                .unwrap();

        router.remove_worker(0).unwrap();
        router.add_worker(3, false).unwrap();

        let effects = router
            .on_request_arrival(&request(1, 7), None, 0.0)
            .unwrap();
        assert_eq!(
            effects.admissions,
            vec![WorkerAdmission {
                uuid: Uuid::from_u128(1),
                worker_idx: 3,
                overlap_blocks: 0,
                best_available_overlap_blocks: 0,
                isl_blocks: 1,
                kv_fetch_source: None,
            }]
        );
    }

    #[test]
    fn cache_telemetry_excludes_removed_workers() {
        let mut router =
            OfflineReplayRouter::new(&replay_args(), Some(router_config()), None, 2).unwrap();
        let target = request(1, 7);
        let hashes = ReplayRequestHashes::from_tokens(&target.tokens, router.block_size);
        router
            .on_kv_events(vec![store_event(
                1,
                1,
                hashes.local_block_hashes[0],
                StorageTier::Device,
            )])
            .unwrap();
        router.remove_worker(1).unwrap();

        let effects = router
            .on_request_arrival(&target, Some(hashes), 0.0)
            .unwrap();
        assert_eq!(effects.admissions.len(), 1);
        assert_eq!(effects.admissions[0].worker_idx, 0);
        assert_eq!(effects.admissions[0].overlap_blocks, 0);
        assert_eq!(effects.admissions[0].best_available_overlap_blocks, 0);
    }

    #[test]
    fn finalized_worker_removal_drops_retained_topology_and_cache_state() {
        let mut router =
            OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
                .unwrap();
        let target = request(1, 7);
        let hashes = ReplayRequestHashes::from_tokens(&target.tokens, router.block_size);
        router
            .on_kv_events(vec![store_event(
                0,
                1,
                hashes.local_block_hashes[0],
                StorageTier::Device,
            )])
            .unwrap();
        assert_eq!(router.debug_snapshot(0.0).indexer.total_cached_blocks, 1);

        router.remove_worker(0).unwrap();
        router.finalize_worker_removal(0).unwrap();
        let snapshot = router.debug_snapshot(0.0);
        assert!(snapshot.active_blocks_by_worker.is_empty());
        assert!(snapshot.indexer.cached_blocks_by_worker.is_empty());
        router.add_worker(0, false).unwrap();
    }

    #[test]
    fn test_add_worker_preserves_draining_worker_state() {
        let mut router =
            OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 2)
                .unwrap();

        router
            .on_request_arrival(&request(1, 7), None, 0.0)
            .unwrap();
        router
            .on_request_arrival(&request(2, 8), None, 0.0)
            .unwrap();
        assert_eq!(
            router.debug_snapshot(0.0).active_tokens_by_worker,
            vec![(0, 64), (1, 64)]
        );

        router.remove_worker(1).unwrap();
        router.add_worker(2, false).unwrap();

        assert_eq!(
            router.debug_snapshot(0.0).active_tokens_by_worker,
            vec![(0, 64), (1, 64), (2, 0)]
        );
    }

    #[test]
    fn test_readding_removed_worker_reuses_slot_state() {
        let mut router =
            OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
                .unwrap();

        router
            .on_request_arrival(&request(1, 7), None, 0.0)
            .unwrap();
        router.remove_worker(0).unwrap();
        router.add_worker(0, false).unwrap();

        assert_eq!(
            router.debug_snapshot(0.0).active_tokens_by_worker,
            vec![(0, 64)]
        );
    }

    #[test]
    fn test_topology_change_drains_pending_after_scale_up() {
        let mut router =
            OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
                .unwrap();

        router
            .on_request_arrival(&request(1, 7), None, 0.0)
            .unwrap();
        router
            .on_request_arrival(&request(2, 8), None, 0.0)
            .unwrap();
        assert_eq!(router.pending_count(), 1);

        router.add_worker(1, false).unwrap();
        let effects = router.on_topology_changed(0.0).unwrap();

        assert_eq!(
            effects.admissions,
            vec![WorkerAdmission {
                uuid: Uuid::from_u128(2),
                worker_idx: 1,
                overlap_blocks: 0,
                best_available_overlap_blocks: 0,
                isl_blocks: 1,
                kv_fetch_source: None,
            }]
        );
        assert_eq!(router.pending_count(), 0);
        assert_eq!(
            router.debug_snapshot(0.0).active_tokens_by_worker,
            vec![(0, 64), (1, 64)]
        );
    }

    #[test]
    fn no_workers_preserves_pending_requests_during_completion_drain() {
        let mut router =
            OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
                .unwrap();

        router
            .on_request_arrival(&request(1, 7), None, 0.0)
            .unwrap();
        router
            .on_request_arrival(&request(2, 8), None, 0.0)
            .unwrap();
        assert_eq!(router.pending_count(), 1);

        router.remove_worker(0).unwrap();
        let effects = router
            .on_request_completed(Uuid::from_u128(1), 0.0)
            .unwrap();

        assert!(effects.admissions.is_empty());
        assert_eq!(router.pending_count(), 1);
        assert_eq!(
            router.debug_snapshot(0.0).pending[0].uuid,
            Uuid::from_u128(2)
        );
    }

    fn admitted_uuids(effects: super::RouterEffects) -> Vec<Uuid> {
        effects
            .admissions
            .iter()
            .map(|admission| admission.uuid)
            .collect()
    }

    #[test]
    fn lagged_kv_events_stay_invisible_to_routing_until_due() {
        let mut router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
        router.set_kv_event_lag_ms(50.0).unwrap();
        let first = request(1, 7);
        let hashes = ReplayRequestHashes::from_tokens(&first.tokens, router.block_size);
        router
            .on_kv_events_at(
                vec![store_event(
                    0,
                    1,
                    hashes.local_block_hashes[0],
                    StorageTier::Device,
                )],
                0.0,
            )
            .unwrap();

        let hidden = router
            .on_request_arrival(&first, Some(hashes.clone()), 49.0)
            .unwrap();
        assert_eq!(hidden.admissions[0].best_available_overlap_blocks, 0);
        let visible = router
            .on_request_arrival(&request(2, 7), Some(hashes), 50.0)
            .unwrap();
        assert_eq!(visible.admissions[0].best_available_overlap_blocks, 1);
    }

    #[test]
    fn completions_stay_immediate_under_kv_event_lag() {
        let mut router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
        router.set_kv_event_lag_ms(50.0).unwrap();
        router
            .on_request_arrival(&request(1, 7), None, 0.0)
            .unwrap();
        let admitted = router.debug_snapshot(0.0);
        assert_eq!(admitted.active_tokens_by_worker, vec![(0, 64)]);
        assert_ne!(admitted.active_blocks_by_worker, vec![(0, 0)]);

        router
            .on_prefill_completed(Uuid::from_u128(1), 10.0)
            .unwrap();
        assert_eq!(
            router.debug_snapshot(10.0).active_tokens_by_worker,
            vec![(0, 0)]
        );
        router
            .on_request_completed(Uuid::from_u128(1), 20.0)
            .unwrap();
        assert_eq!(
            router.debug_snapshot(20.0).active_blocks_by_worker,
            vec![(0, 0)]
        );

        let mut router =
            OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
                .unwrap();
        router.set_kv_event_lag_ms(50.0).unwrap();
        router
            .on_request_arrival(&request(1, 7), None, 0.0)
            .unwrap();
        router
            .on_request_arrival(&request(2, 8), None, 0.0)
            .unwrap();
        assert_eq!(router.pending_count(), 1);

        let released = router
            .on_request_completed(Uuid::from_u128(1), 10.0)
            .unwrap();
        assert_eq!(admitted_uuids(released), vec![Uuid::from_u128(2)]);
        assert_eq!(router.pending_count(), 0);
    }

    #[test]
    fn completion_drain_applies_due_kv_events_first() {
        let mut router =
            OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
                .unwrap();
        router.set_kv_event_lag_ms(50.0).unwrap();
        router
            .on_request_arrival(&request(1, 7), None, 0.0)
            .unwrap();
        router
            .on_request_arrival(&request(2, 8), None, 0.0)
            .unwrap();
        router
            .on_kv_events_at(vec![store_event(0, 1, 11, StorageTier::Device)], 0.0)
            .unwrap();
        router
            .on_kv_events_at(vec![store_event(0, 2, 12, StorageTier::Device)], 20.0)
            .unwrap();
        assert_eq!(router.debug_snapshot(20.0).indexer.total_cached_blocks, 0);

        // The batch due at 50 ms lands before the drain at 60 ms; the batch due at 70 ms does not.
        let released = router
            .on_request_completed(Uuid::from_u128(1), 60.0)
            .unwrap();
        assert_eq!(admitted_uuids(released), vec![Uuid::from_u128(2)]);
        assert_eq!(router.debug_snapshot(60.0).indexer.total_cached_blocks, 1);
    }

    #[test]
    fn finalized_worker_removal_drops_its_lagged_kv_events() {
        let mut router = OfflineReplayRouter::new(&replay_args(), None, None, 2).unwrap();
        router.set_kv_event_lag_ms(50.0).unwrap();
        router
            .on_kv_events_at(
                vec![
                    store_event(0, 1, 11, StorageTier::Device),
                    store_event(1, 2, 12, StorageTier::Device),
                ],
                0.0,
            )
            .unwrap();
        router.remove_worker(1).unwrap();
        router.finalize_worker_removal(1).unwrap();

        router.on_topology_changed(50.0).unwrap();
        assert_eq!(
            router.debug_snapshot(50.0).indexer.cached_blocks_by_worker,
            vec![(0, 1)]
        );
    }

    #[test]
    fn kv_event_lag_is_validated() {
        let mut router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
        assert!(router.set_kv_event_lag_ms(-1.0).is_err());
        assert!(router.set_kv_event_lag_ms(f64::NAN).is_err());
    }

    fn session_router_config() -> KvRouterConfig {
        KvRouterConfig {
            enable_session_prefix_index: true,
            ..Default::default()
        }
    }

    fn session_store(worker: u64, rank: u32, hash: u64, local: u64, session: &str) -> RouterEvent {
        let mut event = store_event_for_rank(worker, rank, hash, local, StorageTier::Device);
        event.session_id = Some(session.to_owned());
        event
    }

    fn session_lineage(
        router: &OfflineReplayRouter,
        session: &str,
        worker: u64,
        rank: u32,
    ) -> Vec<Vec<u64>> {
        let mut paths = router
            .indexer
            .session_prefix_index
            .as_ref()
            .unwrap()
            .get_session_block_lineage(session, WorkerWithDpRank::new(worker, rank), None)
            .unwrap()
            .into_iter()
            .map(|path| path.into_iter().map(|hash| hash.0).collect())
            .collect::<Vec<Vec<u64>>>();
        paths.sort();
        paths
    }

    fn session_remove(worker: u64, rank: u32, hashes: Vec<u64>) -> RouterEvent {
        RouterEvent::new(
            worker,
            KvCacheEvent {
                event_id: 100,
                dp_rank: rank,
                data: KvCacheEventData::Removed(dynamo_kv_events::event::KvCacheRemoveData {
                    block_hashes: hashes.into_iter().map(ExternalSequenceBlockHash).collect(),
                }),
            },
        )
    }

    #[test]
    fn session_prefix_is_opt_in_and_requires_local_kv_events() {
        let router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
        assert!(router.indexer.session_prefix_index.is_none());
        for config in [
            KvRouterConfig {
                use_kv_events: false,
                ..session_router_config()
            },
            KvRouterConfig {
                use_remote_indexer: true,
                ..session_router_config()
            },
        ] {
            assert!(OfflineReplayRouter::new(&replay_args(), Some(config), None, 1).is_err());
        }
    }

    #[test]
    fn session_prefix_stores_removes_and_clears_are_worker_rank_scoped() {
        let mut args = replay_args();
        args.dp_size = 2;
        let mut router =
            OfflineReplayRouter::new(&args, Some(session_router_config()), None, 2).unwrap();
        let root = session_store(0, 0, 11, 1, "a");
        let mut child = session_store(0, 0, 12, 2, "a");
        let KvCacheEventData::Stored(stored) = &mut child.event.data else {
            unreachable!()
        };
        stored.parent_hash = Some(ExternalSequenceBlockHash(11));
        router
            .on_kv_events(vec![
                root,
                child,
                session_store(0, 1, 11, 1, "a"),
                session_store(1, 0, 11, 1, "b"),
            ])
            .unwrap();
        assert_eq!(session_lineage(&router, "a", 0, 0), vec![vec![11, 12]]);
        router
            .on_kv_events(vec![session_remove(0, 0, vec![12])])
            .unwrap();
        assert_eq!(session_lineage(&router, "a", 0, 0), vec![vec![11]]);
        router
            .on_kv_events(vec![RouterEvent::new(
                0,
                KvCacheEvent {
                    event_id: 101,
                    dp_rank: 0,
                    data: KvCacheEventData::Cleared,
                },
            )])
            .unwrap();
        assert!(session_lineage(&router, "a", 0, 0).is_empty());
        assert_eq!(session_lineage(&router, "a", 0, 1), vec![vec![11]]);
        assert_eq!(session_lineage(&router, "b", 1, 0), vec![vec![11]]);
        router.remove_worker(0).unwrap();
        router.finalize_worker_removal(0).unwrap();
        assert!(session_lineage(&router, "a", 0, 1).is_empty());
        assert_eq!(session_lineage(&router, "b", 1, 0), vec![vec![11]]);
    }

    #[test]
    fn session_prefix_ignores_unattributed_and_lower_tier_stores() {
        let mut router =
            OfflineReplayRouter::new(&replay_args(), Some(session_router_config()), None, 1)
                .unwrap();
        let mut host = session_store(0, 0, 12, 2, "a");
        host.storage_tier = StorageTier::HostPinned;
        router
            .on_kv_events(vec![store_event(0, 11, 1, StorageTier::Device), host])
            .unwrap();
        assert_eq!(
            router
                .indexer
                .session_prefix_index
                .as_ref()
                .unwrap()
                .session_count(),
            0
        );
        // A host-only match must not create a G1 session frontier.
        let hashes = ReplayRequestHashes {
            local_block_hashes: vec![2],
            sequence_hashes: vec![12],
        };
        router
            .on_request_arrival_for_session(&request(1, 7), Some(hashes), Some("a".into()), 0.0)
            .unwrap();
        assert!(session_lineage(&router, "a", 0, 0).is_empty());
    }

    #[test]
    fn session_prefix_does_not_apply_a_physically_rejected_store() {
        let mut router =
            OfflineReplayRouter::new(&replay_args(), Some(session_router_config()), None, 1)
                .unwrap();
        let mut child = session_store(0, 0, 12, 2, "a");
        let KvCacheEventData::Stored(stored) = &mut child.event.data else {
            unreachable!()
        };
        stored.parent_hash = Some(ExternalSequenceBlockHash(11));
        assert!(router.on_kv_events(vec![child]).is_err());
        assert_eq!(
            router
                .indexer
                .session_prefix_index
                .as_ref()
                .unwrap()
                .node_count(),
            0
        );
    }

    #[test]
    fn session_prefix_route_match_uses_device_hashes_not_active_tracking_hashes() {
        for track_active in [true, false] {
            let config = KvRouterConfig {
                router_track_active_blocks: track_active,
                router_assume_kv_reuse: false,
                ..session_router_config()
            };
            let mut router =
                OfflineReplayRouter::new(&replay_args(), Some(config), None, 2).unwrap();
            router
                .on_kv_events(vec![session_store(1, 0, 11, 1, "producer")])
                .unwrap();
            let hashes = ReplayRequestHashes {
                local_block_hashes: vec![1],
                sequence_hashes: vec![999],
            };
            let effects = router
                .on_request_arrival_for_session(
                    &request(1, 7),
                    Some(hashes),
                    Some("consumer".into()),
                    0.0,
                )
                .unwrap();
            assert_eq!(effects.admissions[0].worker_idx, 1);
            assert_eq!(session_lineage(&router, "consumer", 1, 0), vec![vec![11]]);
            assert!(session_lineage(&router, "consumer", 0, 0).is_empty());
        }
    }

    #[test]
    fn session_prefix_queued_match_rechecks_residency_at_admission() {
        let config = KvRouterConfig {
            enable_session_prefix_index: true,
            ..queueing_router_config()
        };
        let mut router = OfflineReplayRouter::new(&queueing_args(), Some(config), None, 1).unwrap();
        router
            .on_request_arrival(&request(1, 7), None, 0.0)
            .unwrap();
        router
            .on_kv_events(vec![session_store(0, 0, 11, 1, "producer")])
            .unwrap();
        let hashes = ReplayRequestHashes {
            local_block_hashes: vec![1],
            sequence_hashes: vec![11],
        };
        let effects = router
            .on_request_arrival_for_session(
                &request(2, 8),
                Some(hashes),
                Some("consumer".into()),
                0.0,
            )
            .unwrap();
        assert!(effects.admissions.is_empty());
        assert!(session_lineage(&router, "consumer", 0, 0).is_empty());
        router
            .on_kv_events(vec![session_remove(0, 0, vec![11])])
            .unwrap();
        let effects = router
            .on_request_completed(Uuid::from_u128(1), 10.0)
            .unwrap();
        assert_eq!(effects.admissions.len(), 1);
        assert!(session_lineage(&router, "consumer", 0, 0).is_empty());
    }

    #[test]
    fn session_prefix_respects_virtual_event_lag_and_worker_removal() {
        let mut router =
            OfflineReplayRouter::new(&replay_args(), Some(session_router_config()), None, 2)
                .unwrap();
        router.set_kv_event_lag_ms(50.0).unwrap();
        router
            .on_kv_events_at(
                vec![
                    session_store(0, 0, 11, 1, "a"),
                    session_store(1, 0, 11, 1, "b"),
                ],
                0.0,
            )
            .unwrap();
        assert!(session_lineage(&router, "a", 0, 0).is_empty());
        router.remove_worker(1).unwrap();
        router.finalize_worker_removal(1).unwrap();
        router.on_topology_changed(50.0).unwrap();
        assert_eq!(session_lineage(&router, "a", 0, 0), vec![vec![11]]);
        assert!(session_lineage(&router, "b", 1, 0).is_empty());
    }

    #[test]
    fn session_prefix_materialized_requests_preserve_placement() {
        let target = request(1, 7);
        let local =
            compute_block_hash_for_seq(&target.tokens, 64, BlockHashOptions::default())[0].0;
        let mut baseline = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
        let mut tracked =
            OfflineReplayRouter::new(&replay_args(), Some(session_router_config()), None, 1)
                .unwrap();
        for router in [&mut baseline, &mut tracked] {
            router
                .on_kv_events(vec![session_store(0, 0, 11, local, "producer")])
                .unwrap();
        }
        let before = baseline
            .on_request_arrival_for_session(&target, None, Some("consumer".into()), 0.0)
            .unwrap();
        let after = tracked
            .on_request_arrival_for_session(&target, None, Some("consumer".into()), 0.0)
            .unwrap();
        assert_eq!(before.admissions, after.admissions);
        assert_eq!(session_lineage(&tracked, "consumer", 0, 0), vec![vec![11]]);
    }

    #[test]
    fn session_prefix_incomplete_attribution_does_not_fail_physical_routing() {
        let mut router =
            OfflineReplayRouter::new(&replay_args(), Some(session_router_config()), None, 1)
                .unwrap();
        let mut child = session_store(0, 0, 12, 2, "a");
        let KvCacheEventData::Stored(stored) = &mut child.event.data else {
            unreachable!()
        };
        stored.parent_hash = Some(ExternalSequenceBlockHash(11));
        // The physical parent is known, but its store had no session attribution.
        router
            .on_kv_events(vec![store_event(0, 11, 1, StorageTier::Device), child])
            .unwrap();
        let details = router
            .indexer
            .find_matches_for_hashes(vec![LocalBlockHash(1), LocalBlockHash(2)]);
        assert_eq!(
            details.device.last_matched_hashes[&WorkerWithDpRank::new(0, 0)],
            ExternalSequenceBlockHash(12)
        );
    }

    fn worker_topology(worker_id: usize, dp_size: u32, router_hint: bool) -> WorkerTopology {
        let dp_size = dp_size as usize;
        WorkerTopology {
            worker_id,
            scheduler_ids: (worker_id * dp_size..(worker_id + 1) * dp_size).collect(),
            router_hint,
        }
    }

    pub(super) fn topology(workers: usize, dp_size: u32, router_hint: bool) -> Vec<WorkerTopology> {
        (0..workers)
            .map(|worker_id| worker_topology(worker_id, dp_size, router_hint))
            .collect()
    }

    /// `config` with the `kv_fetch` hint policy listed for every role. The default policy
    /// sends no KV fetch hints, as in the live router.
    pub(super) fn with_kv_fetch_hints(config: KvRouterConfig) -> KvRouterConfig {
        KvRouterConfig {
            router_policy_config: Some(
                concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/src/replay/offline/extensions/kv_router/testdata/kv_fetch_policy.yaml"
                )
                .to_string(),
            ),
            ..config
        }
    }

    fn kv_fetch_placement(
        args: &MockerConfig,
        config: KvRouterConfig,
        workers: usize,
        router_hint: bool,
    ) -> KvRouterPlacement {
        seeded_placement(args, with_kv_fetch_hints(config), workers, router_hint)
    }

    fn seeded_placement(
        args: &MockerConfig,
        config: KvRouterConfig,
        workers: usize,
        router_hint: bool,
    ) -> KvRouterPlacement {
        let topology = topology(workers, args.dp_size.max(1), router_hint);
        KvRouterPlacement::new_with_selector_seed(
            args,
            Some(config),
            None,
            &topology,
            Some(0),
            WorkerType::Aggregated,
            None,
        )
        .unwrap()
    }

    fn assert_fetches_from_a_peer(placement: &Placement) {
        assert_ne!(
            placement
                .kv_hints
                .map(|hints| hints.fetch.source_scheduler_id),
            Some(placement.scheduler_id)
        );
    }

    pub(super) fn place_now(
        placement: &mut KvRouterPlacement,
        request: &DirectRequest,
        now_ms: f64,
    ) -> Placement {
        match placement
            .place(request, KvReplayMetadata::default(), None, now_ms)
            .unwrap()
            .decision
        {
            PlacementDecision::Immediate(placement) => {
                assert_fetches_from_a_peer(&placement);
                placement
            }
            PlacementDecision::Queued => panic!("the request was queued"),
        }
    }

    pub(super) fn fetch_hint(source_scheduler_id: usize) -> Option<KvHints> {
        Some(KvHints {
            fetch: KvFetchAction {
                source_scheduler_id,
            },
        })
    }

    /// The 8-block prompt whose prefix the KV fetch tests look for.
    pub(super) fn kv_fetch_target(uuid: u128) -> DirectRequest {
        request_with_priorities(uuid, 7, 512, 0, 0)
    }

    fn kv_fetch_target_hashes() -> Vec<LocalBlockHash> {
        compute_block_hash_for_seq(&kv_fetch_target(0).tokens, 64, BlockHashOptions::default())
    }

    /// Worker `worker_id`, rank `dp_rank`, holds the whole target prompt in `tier`.
    fn target_prefix(worker_id: WorkerId, dp_rank: u32, tier: StorageTier) -> RouterEvent {
        let mut event = prompt_store_event(worker_id, 2, &kv_fetch_target_hashes(), tier);
        event.event.dp_rank = dp_rank;
        event
    }

    pub(super) fn target_prefix_in_g2(worker_id: WorkerId, dp_rank: u32) -> RouterEvent {
        target_prefix(worker_id, dp_rank, StorageTier::HostPinned)
    }

    /// Places a request of `input_tokens` on worker `worker_id`, rank `dp_rank`,
    /// where its first block is cached in G1.
    fn load_worker(
        placement: &mut KvRouterPlacement,
        worker_id: WorkerId,
        dp_rank: u32,
        input_tokens: usize,
    ) {
        let request = request_with_priorities(100, 9, input_tokens, 0, 0);
        let first_block =
            compute_block_hash_for_seq(&request.tokens, 64, BlockHashOptions::default())[0];
        placement
            .router
            .on_kv_events(vec![store_event_for_rank(
                worker_id,
                dp_rank,
                1,
                first_block.0,
                StorageTier::Device,
            )])
            .unwrap();
        let scheduler_id = (worker_id * placement.router.dp_size as u64 + dp_rank as u64) as usize;
        assert_eq!(
            place_now(placement, &request, 0.0).scheduler_id,
            scheduler_id
        );
    }

    /// Loads worker 1, rank `dp_rank`, with a 16-block request. Its prefill
    /// load outweighs that rank's G2 credit for the target, so the selector
    /// sends the target elsewhere.
    pub(super) fn occupy_worker_1(placement: &mut KvRouterPlacement, dp_rank: u32) {
        load_worker(placement, 1, dp_rank, 1024);
    }

    #[test]
    fn kv_fetch_hints_need_a_hint_capable_target_and_holder() {
        // `router_hint` of (target worker 0, holder worker 1), whether the role lists
        // `kv_fetch`, whether lookups retain the chain, and the target's hint. As in the
        // live router, the default policy sends no KV fetch hint.
        for (router_hint, kv_fetch, retained, hint) in [
            ((true, true), true, true, fetch_hint(1)),
            ((true, true), false, false, None),
            ((false, false), true, false, None),
            ((false, true), true, true, None),
            ((true, false), true, true, None),
        ] {
            let topology = [
                worker_topology(0, 1, router_hint.0),
                worker_topology(1, 1, router_hint.1),
            ];
            let mut placement = KvRouterPlacement::new_with_selector_seed(
                &replay_args(),
                Some(if kv_fetch {
                    with_kv_fetch_hints(router_config())
                } else {
                    router_config()
                }),
                None,
                &topology,
                Some(0),
                WorkerType::Aggregated,
                None,
            )
            .unwrap();
            occupy_worker_1(&mut placement, 0);
            placement
                .router
                .on_kv_events(vec![target_prefix_in_g2(1, 0)])
                .unwrap();
            let target = kv_fetch_target(1);

            // Every lookup sees worker 1's G2 prefix.
            let pending = placement
                .router
                .build_pending_request(&target, target.max_output_tokens, None, None)
                .unwrap();
            assert_eq!(
                pending
                    .overlap
                    .tier_overlap_blocks
                    .host_pinned
                    .get(&WorkerWithDpRank::new(1, 0)),
                Some(&8)
            );
            assert_eq!(
                placement.router.indexer.retain_kv_transfer_chain, retained,
                "{router_hint:?} {kv_fetch}"
            );
            assert_eq!(
                pending.kv_transfer_candidates.is_some(),
                retained,
                "{router_hint:?} {kv_fetch}"
            );
            let placed = place_now(&mut placement, &target, 0.0);
            assert_eq!(
                (placed.scheduler_id, placed.kv_hints),
                (0, hint),
                "{router_hint:?} {kv_fetch}"
            );
        }
    }

    #[test]
    fn a_configured_kv_fetch_policy_starts_the_index_it_needs() {
        // Overlap credit 0 zeroes every inherited cache weight, so the selection reads
        // no KV index. As in production, the listed `kv_fetch` still starts one: the
        // selection follows load and the idle target fetches from the busy holder.
        let config = KvRouterConfig {
            overlap_score_credit: 0.0,
            ..router_config()
        };
        let mut placement = kv_fetch_placement(&replay_args(), config, 2, true);
        assert!(placement.router.indexer.retain_kv_transfer_chain);
        let busy = place_now(
            &mut placement,
            &request_with_priorities(100, 9, 1024, 0, 0),
            0.0,
        )
        .scheduler_id;
        placement
            .router
            .on_kv_events(vec![target_prefix_in_g2(busy as WorkerId, 0)])
            .unwrap();
        let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
        assert_eq!(
            (placed.scheduler_id, placed.kv_hints),
            (1 - busy, fetch_hint(busy))
        );
    }

    #[test]
    fn default_kv_fetch_of_kvcr_sends_hints_without_copy_credit() {
        // With `shared_cache_multiplier: 0` the `kvcr` selection reads no copy sources.
        // Its default `kv_fetch` still sends the selected worker a fetch; `hints: []`
        // turns that off.
        for (hints, hint) in [("", fetch_hint(1)), ("    hints: []\n", None)] {
            let policy = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(
                policy.path(),
                format!(
                    "worker_selection:\n  aggregated:\n    type: kvcr\n    parameters: {{shared_cache_multiplier: 0.0}}\n{hints}"
                ),
            )
            .unwrap();
            let config = KvRouterConfig {
                router_policy_config: Some(policy.path().display().to_string()),
                ..router_config()
            };
            let mut placement = seeded_placement(&replay_args(), config, 2, true);
            occupy_worker_1(&mut placement, 0);
            placement
                .router
                .on_kv_events(vec![target_prefix_in_g2(1, 0)])
                .unwrap();
            let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
            assert_eq!(
                (placed.scheduler_id, placed.kv_hints),
                (0, hint),
                "hints {hints:?}"
            );
        }
    }

    #[test]
    fn replay_rejects_the_roles_the_live_router_rejects() {
        // A listed `kv_fetch` over an index that retains no chain (approximate, remote
        // or predict-on-route), and a `kvcr` selection whose copies no hint policy sends.
        let unsent_copies = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            unsent_copies.path(),
            "worker_selection:\n  aggregated:\n    type: kvcr\n    parameters: {shared_cache_multiplier: 0.5}\n    hints: []\n",
        )
        .unwrap();
        use dynamo_kv_router::plugins::host::PluginConfigError;
        let no_chain = |config| (with_kv_fetch_hints(config), true);
        for (case, (config, copy_sources_unavailable)) in [
            no_chain(KvRouterConfig {
                use_kv_events: false,
                ..router_config()
            }),
            no_chain(KvRouterConfig {
                use_remote_indexer: true,
                ..router_config()
            }),
            no_chain(KvRouterConfig {
                router_predicted_ttl_secs: Some(1.0),
                ..router_config()
            }),
            (
                KvRouterConfig {
                    router_policy_config: Some(unsent_copies.path().display().to_string()),
                    ..router_config()
                },
                false,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let Err(error) = KvRouterPlacement::new_with_selector_seed(
                &replay_args(),
                Some(config),
                None,
                &topology(2, 1, true),
                Some(0),
                WorkerType::Aggregated,
                None,
            ) else {
                panic!("case {case} was accepted")
            };
            let expected = match error.downcast_ref::<PluginConfigError>() {
                Some(PluginConfigError::CopySourcesUnavailable { .. }) => copy_sources_unavailable,
                Some(PluginConfigError::UnsentCopies { .. }) => !copy_sources_unavailable,
                _ => false,
            };
            assert!(expected, "case {case}: {error}");
        }
    }

    /// A router config written with the `KvRouterConfig` JSON names the router
    /// simulation adapter sends to replay.
    fn router_config_json(value: Value) -> KvRouterConfig {
        serde_json::from_value(value).unwrap()
    }

    /// A live router starts its KV index and its shared cache client for the worker selection's
    /// inputs, whatever the request classifier reads.
    #[rstest::rstest]
    #[case::default_selection("", true)]
    #[case::thunderagent(
        "request_classifier: {type: thunderagent}\nworker_selection: {aggregated: thunderagent}\n",
        false
    )]
    #[case::duru(
        "request_classifier: {type: duru}\nworker_selection: {aggregated: duru}\n",
        false
    )]
    fn cached_prefixes_reach_only_a_selection_that_reads_the_cache(
        #[case] policy_yaml: &str,
        #[case] reads_cache: bool,
        #[values(StorageTier::Device, StorageTier::HostPinned)] tier: StorageTier,
    ) {
        let policy = NamedTempFile::new().unwrap();
        std::fs::write(policy.path(), policy_yaml).unwrap();
        let mut config = KvRouterConfig {
            shared_cache_type: "vllm_mooncake".parse().unwrap(),
            ..router_config()
        };
        if !policy_yaml.is_empty() {
            config.router_policy_config = Some(policy.path().display().to_string());
        }
        let mut args = replay_args();
        args.native_host_offload =
            Some(NativeHostOffloadConfig::new(64).cluster_shared("test-kv-layout"));
        let mut placement = seeded_placement(&args, config, 1, false);
        PlacementPolicy::<DirectRequest>::observe(
            &mut placement,
            RouterEventBatch(vec![target_prefix(0, 0, tier)]),
            0.0,
        )
        .unwrap();
        let target = kv_fetch_target(1);
        let router = &mut placement.router;
        let pending = router
            .build_pending_request(&target, target.max_output_tokens, None, None)
            .unwrap();
        let on_pool = pending
            .shared_cache_hits
            .is_some_and(|hits| hits.hits_beyond(0) > 0);
        let on_device = !pending.overlap.tier_overlap_blocks.device.is_empty();
        assert_eq!(on_pool || on_device, reads_cache);
    }

    #[rstest::rstest]
    #[case::kv_events(true, 512)]
    #[case::approximate(false, 0)]
    fn engine_kv_events_reach_only_an_event_driven_index(
        #[case] use_kv_events: bool,
        #[case] overlap_tokens: usize,
    ) {
        let config = router_config_json(serde_json::json!({ "use_kv_events": use_kv_events }));
        let mut placement = seeded_placement(&replay_args(), config, 2, false);
        PlacementPolicy::<DirectRequest>::observe(
            &mut placement,
            RouterEventBatch(vec![target_prefix(1, 0, StorageTier::Device)]),
            0.0,
        )
        .unwrap();
        let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
        assert_eq!(placed.reported_overlap_tokens, overlap_tokens);
    }

    #[test]
    fn approximate_index_expires_routing_decisions_after_router_ttl() {
        let config = router_config_json(serde_json::json!({
            "use_kv_events": false,
            "router_ttl_secs": 1.0,
        }));
        let mut placement = seeded_placement(&replay_args(), config, 2, false);
        let cached_blocks = |placement: &mut KvRouterPlacement, now_ms: f64| {
            placement.router.apply_due_kv_events(now_ms).unwrap();
            placement
                .router
                .indexer
                .debug_snapshot()
                .total_cached_blocks
        };

        let first = place_now(&mut placement, &kv_fetch_target(1), 0.0);
        assert_eq!(first.reported_overlap_tokens, 0);
        PlacementPolicy::<DirectRequest>::request_terminal(&mut placement, Uuid::from_u128(1), 1.0)
            .unwrap();
        // A repeat inside the TTL hits the decision the router recorded, and
        // restarts the TTL of its blocks.
        let repeat = place_now(&mut placement, &kv_fetch_target(2), 900.0);
        assert_eq!(
            (repeat.scheduler_id, repeat.reported_overlap_tokens),
            (first.scheduler_id, 512)
        );
        PlacementPolicy::<DirectRequest>::request_terminal(
            &mut placement,
            Uuid::from_u128(2),
            901.0,
        )
        .unwrap();
        assert_eq!(cached_blocks(&mut placement, 1_850.0), 8);
        assert_eq!(cached_blocks(&mut placement, 1_950.0), 0);
        let expired = place_now(&mut placement, &kv_fetch_target(3), 1_950.0);
        assert_eq!(expired.reported_overlap_tokens, 0);
    }

    #[test]
    fn approximate_index_rejects_the_lru_cache_policy() {
        let config = KvRouterConfig {
            use_kv_events: false,
            router_approximate_cache_policy: ApproximateCachePolicyKind::Lru,
            ..KvRouterConfig::default()
        };
        let Err(error) = KvRouterPlacement::new_with_selector_seed(
            &replay_args(),
            Some(config),
            None,
            &topology(2, 1, false),
            Some(0),
            WorkerType::Aggregated,
            None,
        ) else {
            panic!("offline replay accepted the lru approximate cache policy");
        };
        assert!(
            format!("{error:#}").contains("ttl retention, not lru"),
            "{error:#}"
        );
    }

    /// A removed worker's decision timers go with it, as in production, so their
    /// expiry does not re-create the worker in the index.
    #[test]
    fn approximate_index_drops_a_removed_workers_timers() {
        let config = router_config_json(serde_json::json!({
            "use_kv_events": false,
            "router_ttl_secs": 1.0,
        }));
        let mut placement = seeded_placement(&replay_args(), config, 2, false);
        let worker = place_now(&mut placement, &kv_fetch_target(1), 0.0).scheduler_id;
        PlacementPolicy::<DirectRequest>::request_terminal(&mut placement, Uuid::from_u128(1), 1.0)
            .unwrap();
        let indexed_workers =
            |placement: &KvRouterPlacement| placement.router.indexer.tree.get_workers();
        assert!(indexed_workers(&placement).contains(&(worker as WorkerId)));
        placement.router.remove_worker(worker).unwrap();
        placement.router.finalize_worker_removal(worker).unwrap();
        placement.router.apply_due_kv_events(2_000.0).unwrap();
        assert!(!indexed_workers(&placement).contains(&(worker as WorkerId)));
    }

    /// Queues the target while both workers are busy and worker 1 holds its
    /// prefix in G2, or with `cache_owner` in its KVCR-owned memory.
    fn queue_kv_fetch_target(cache_owner: bool) -> KvRouterPlacement {
        let mut args = queueing_args();
        if cache_owner {
            args.engine.kvcr = Some(
                serde_json::from_value(serde_json::json!({"local_g2": {"num_blocks": 8}})).unwrap(),
            );
        }
        let mut placement = kv_fetch_placement(&args, queueing_router_config(), 2, true);
        occupy_worker_1(&mut placement, 0);
        let worker_0_request = request_with_priorities(101, 8, 512, 0, 0);
        assert_eq!(
            place_now(&mut placement, &worker_0_request, 0.0).scheduler_id,
            0
        );
        let holder = target_prefix_in_g2(1, 0);
        placement
            .router
            .on_kv_events(vec![if cache_owner {
                cache_owned(holder)
            } else {
                holder
            }])
            .unwrap();
        let effects = placement
            .place(&kv_fetch_target(1), KvReplayMetadata::default(), None, 0.0)
            .unwrap();
        assert!(matches!(effects.decision, PlacementDecision::Queued));
        placement
    }

    /// Completes worker 0's request and returns the admitted target.
    fn admit_queued_kv_fetch_target(placement: &mut KvRouterPlacement) -> Placement {
        let released = PlacementPolicy::<DirectRequest>::request_terminal(
            placement,
            Uuid::from_u128(101),
            10.0,
        )
        .unwrap();
        assert_eq!(released.len(), 1);
        assert_eq!(released[0].request_id, Uuid::from_u128(1));
        assert_fetches_from_a_peer(&released[0]);
        released[0]
    }

    #[test]
    fn queued_request_gets_kv_fetch_hint_at_admission() {
        for cache_owner in [false, true] {
            let mut placement = queue_kv_fetch_target(cache_owner);
            let admitted = admit_queued_kv_fetch_target(&mut placement);
            assert_eq!(
                (admitted.scheduler_id, admitted.kv_hints),
                (0, fetch_hint(1)),
                "cache owner {cache_owner}"
            );
        }
    }

    #[test]
    fn queued_request_gets_no_kv_fetch_hint_after_holder_drains() {
        for cache_owner in [false, true] {
            let mut placement = queue_kv_fetch_target(cache_owner);
            // Candidates date from arrival and still name the holder; eligibility is
            // checked at admission.
            let queued_holders = placement
                .router
                .pending
                .entries()
                .flat_map(|entry| entry.payload().kv_transfer_candidates.iter())
                .flat_map(|candidates| candidates.owner_prefix_blocks.iter())
                .map(|&(source, _)| source)
                .collect::<Vec<_>>();
            let owners = queued_holders
                .iter()
                .filter(|holder| matches!(holder, KvTransferCandidateSource::CacheOwner(_)))
                .count();
            assert_eq!(owners, usize::from(cache_owner), "{queued_holders:?}");
            assert!(
                queued_holders.contains(&KvTransferCandidateSource::Worker(WorkerWithDpRank::new(
                    1, 0
                ))) || cache_owner
            );
            placement.router.remove_worker(1).unwrap();
            let admitted = admit_queued_kv_fetch_target(&mut placement);
            assert_eq!(
                (admitted.scheduler_id, admitted.kv_hints),
                (0, None),
                "cache owner {cache_owner}"
            );
        }
    }

    #[test]
    fn kv_fetch_source_maps_dp_rank_to_scheduler_id() {
        let mut args = replay_args();
        args.dp_size = 2;
        let mut placement = kv_fetch_placement(&args, router_config(), 2, true);
        occupy_worker_1(&mut placement, 1);
        // Worker 0 rank 0 caches the first block in G1, so the target lands there.
        placement
            .router
            .on_kv_events(vec![
                target_prefix_in_g2(1, 1),
                chain_store_event(0, 3, 0, &kv_fetch_target_hashes()[..1], StorageTier::Device),
            ])
            .unwrap();

        let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
        assert_eq!((placed.scheduler_id, placed.kv_hints), (0, fetch_hint(3)));
    }

    #[test]
    fn removed_worker_is_never_a_kv_fetch_source() {
        let mut placement = kv_fetch_placement(&replay_args(), router_config(), 2, true);
        occupy_worker_1(&mut placement, 0);
        placement
            .router
            .on_kv_events(vec![target_prefix_in_g2(1, 0)])
            .unwrap();
        let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
        assert_eq!((placed.scheduler_id, placed.kv_hints), (0, fetch_hint(1)));

        // A draining worker keeps its indexed blocks but is no longer a source.
        placement.router.remove_worker(1).unwrap();
        let placed = place_now(&mut placement, &kv_fetch_target(2), 0.0);
        assert_eq!((placed.scheduler_id, placed.kv_hints), (0, None));

        // Without a hint-capable worker, lookups stop retaining candidates.
        placement.router.remove_worker(0).unwrap();
        let target = kv_fetch_target(3);
        let pending = placement
            .router
            .build_pending_request(&target, target.max_output_tokens, None, None)
            .unwrap();
        assert!(!placement.router.indexer.retain_kv_transfer_chain);
        assert!(pending.kv_transfer_candidates.is_none());
    }

    fn cache_owned(event: RouterEvent) -> RouterEvent {
        let owner = replay_cache_owner(WorkerWithDpRank::new(event.worker_id, event.event.dp_rank));
        RouterEvent::with_cache_owner(event.worker_id, event.event, event.storage_tier, owner)
    }

    #[test]
    fn cache_owners_are_the_kv_fetch_sources_of_their_ranks() {
        let mut args = replay_args();
        args.dp_size = 2;
        args.engine.kvcr = Some(
            serde_json::from_value(serde_json::json!({"local_g2": {"num_blocks": 8}})).unwrap(),
        );
        let mut placement = kv_fetch_placement(&args, router_config(), 2, true);
        occupy_worker_1(&mut placement, 1);
        // Worker 0 rank 0 caches the first block in G1, so the target lands there. Worker 1
        // rank 1 holds the target in its own G2, which a worker with cache owners never serves.
        placement
            .router
            .on_kv_events(vec![
                target_prefix_in_g2(1, 1),
                chain_store_event(0, 3, 0, &kv_fetch_target_hashes()[..1], StorageTier::Device),
            ])
            .unwrap();
        let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
        assert_eq!((placed.scheduler_id, placed.kv_hints), (0, None));

        // The owner's chain is a source, and the engine pulls from the owner's rank.
        placement
            .router
            .on_kv_events(vec![cache_owned(target_prefix_in_g2(1, 1))])
            .unwrap();
        let placed = place_now(&mut placement, &kv_fetch_target(2), 0.0);
        assert_eq!(placed.kv_hints, fetch_hint(3));

        // A draining worker's cache owner is no source.
        placement.router.remove_worker(1).unwrap();
        let placed = place_now(&mut placement, &kv_fetch_target(3), 0.0);
        assert_eq!(placed.kv_hints, None);

        // The owner's residency scores for its rank until the worker's state is dropped,
        // and a later worker with the same id starts without it.
        let host_blocks = |placement: &KvRouterPlacement| {
            let target = kv_fetch_target(4);
            let pending = placement
                .router
                .build_pending_request(&target, target.max_output_tokens, None, None)
                .unwrap();
            let rank = WorkerWithDpRank::new(1, 1);
            pending
                .overlap
                .tier_overlap_blocks
                .host_pinned
                .get(&rank)
                .copied()
        };
        assert_eq!(host_blocks(&placement), Some(8));
        placement.router.finalize_worker_removal(1).unwrap();
        placement.router.add_worker(1, true).unwrap();
        assert_eq!(host_blocks(&placement), None);
    }

    #[test]
    fn worker_added_mid_run_participates_in_kv_fetch_hints() {
        // Lookups retain no chain until a worker that takes hints arrives.
        let mut placement = kv_fetch_placement(&replay_args(), router_config(), 0, true);
        assert!(!placement.router.indexer.retain_kv_transfer_chain);
        for worker_id in [0, 1] {
            PlacementPolicy::<DirectRequest>::worker_ready(
                &mut placement,
                worker_topology(worker_id, 1, true),
                0.0,
            )
            .unwrap();
        }
        occupy_worker_1(&mut placement, 0);
        placement
            .router
            .on_kv_events(vec![target_prefix_in_g2(1, 0)])
            .unwrap();

        let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
        assert_eq!((placed.scheduler_id, placed.kv_hints), (0, fetch_hint(1)));
    }

    #[test]
    fn affinity_waiter_refreshes_kv_fetch_candidates_with_its_overlap() {
        let mut policy = kv_fetch_placement(&replay_args(), router_config(), 2, true)
            .with_conversation_affinity(Some(Default::default()))
            .unwrap();
        // The session's first request binds it to worker 0, where its block is cached.
        let first = request(1, 3);
        let first_block =
            compute_block_hash_for_seq(&first.tokens, 64, BlockHashOptions::default())[0];
        policy
            .router
            .on_kv_events(vec![store_event(0, 1, first_block.0, StorageTier::Device)])
            .unwrap();
        let admitted = policy
            .router
            .on_request_arrival_for_session(&first, None, Some("a".into()), 0.0)
            .unwrap()
            .admissions;
        assert_eq!(admitted[0].worker_idx, 0);
        // The target waits for that binding; worker 1 stores its prefix meanwhile.
        assert!(
            policy
                .router
                .on_request_arrival_for_session(&kv_fetch_target(2), None, Some("a".into()), 0.0)
                .unwrap()
                .admissions
                .is_empty()
        );
        policy
            .router
            .on_kv_events(vec![target_prefix_in_g2(1, 0)])
            .unwrap();
        PlacementPolicy::<DirectRequest>::dispatch_committed(&mut policy, Uuid::from_u128(1), 0.0)
            .unwrap();

        let released = PlacementPolicy::<DirectRequest>::advance_clock(&mut policy, 0.0).unwrap();
        assert_eq!(released.len(), 1);
        assert_fetches_from_a_peer(&released[0]);
        assert_eq!(
            (released[0].scheduler_id, released[0].kv_hints),
            (0, fetch_hint(1))
        );
    }

    #[test]
    fn kv_fetch_hint_names_a_busy_g1_holder() {
        // The chain then comes from the device tier: alone, with no lower tier, or
        // with the holder's G2 copy, which adds nothing past its G1 prefix.
        for g2_copy in [false, true] {
            let mut placement = kv_fetch_placement(&replay_args(), router_config(), 2, true);
            occupy_worker_1(&mut placement, 0);
            let mut events = vec![target_prefix(1, 0, StorageTier::Device)];
            if g2_copy {
                events.push(target_prefix_in_g2(1, 0));
            }
            placement.router.on_kv_events(events).unwrap();
            assert_eq!(placement.router.indexer.lower_tier.is_some(), g2_copy);

            let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
            assert_eq!(
                (placed.scheduler_id, placed.kv_hints),
                (0, fetch_hint(1)),
                "g2_copy={g2_copy}"
            );
        }
    }
}
