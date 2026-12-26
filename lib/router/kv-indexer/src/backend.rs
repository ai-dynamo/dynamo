// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

use crate::ConcurrentRadixTreeCompressed;
use crate::ThreadPoolIndexer;
use crate::checkpoint_lanes::LaneBarrier;
use crate::config::{ApproximateCachePolicyKind, IndexerConfig};
use crate::prelude::{
    DpRank, ExternalSequenceBlockHash, KvCacheEventData, LocalBlockHash, OverlapScores,
    ResidencyProjection, ResidencyRoutingSnapshot, RouterEvent, WorkerId, WorkerWithDpRank,
};
use crate::pruning::PruneConfig;
use crate::{
    ApproximateLruIncarnation, ApproximateLruStats, ApproximateRetentionConfig, KvIndexer,
    KvIndexerInterface, KvIndexerMetrics, KvRouterError, LowerTierIndexers, LowerTierQueryOptions,
    MatchDetails, ResidentBlockCountsHandle, RoutingDecisionHashes, SyncIndexer,
    TieredMatchDetails, TieredMatchProvider, record_unsupported_residency_event,
};

use super::lookup::{HashInput, merge_side_or_warn};
use super::session_updates::{SessionMutation, SessionUpdateSender};

/// Whether the event has a part in recurrent checkpoint presence: a tagged
/// event belongs to it, and a clear resets it. An untagged store or removal,
/// which is almost every event, has none and stays off the checkpoint lanes.
fn changes_checkpoints(event: &RouterEvent) -> bool {
    event.kv_cache_group.is_some() || matches!(event.event.data, KvCacheEventData::Cleared)
}

/// Wait until the checkpoint lanes have applied a queued change.
async fn checkpoints_applied(
    queued: Result<LaneBarrier, KvRouterError>,
) -> Result<(), KvRouterError> {
    queued?.wait().await
}

/// Remove every rank of a worker from a single-threaded index, which only
/// queues a removal. With `wait`, return once the index has applied it.
async fn remove_queued_worker(indexer: &KvIndexer, worker_id: WorkerId, wait: bool) {
    if wait {
        if let Err(error) = indexer.remove_worker_and_wait(worker_id).await {
            tracing::error!(worker_id, %error, "Failed to wait for a worker's removal from an index");
        }
    } else {
        indexer.remove_worker(worker_id).await;
    }
}

/// [`remove_queued_worker`] for one rank of a worker.
async fn remove_queued_rank(indexer: &KvIndexer, worker: WorkerWithDpRank, wait: bool) {
    let WorkerWithDpRank { worker_id, dp_rank } = worker;
    if wait {
        if let Err(error) = indexer
            .remove_worker_dp_rank_and_wait(worker_id, dp_rank)
            .await
        {
            tracing::error!(worker_id, dp_rank, %error, "Failed to wait for a worker rank's removal from an index");
        }
    } else {
        indexer.remove_worker_dp_rank(worker_id, dp_rank).await;
    }
}

/// How the device-tier primary is populated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrimaryRetention {
    /// Engine KV events are the only writer.
    EventDriven,
    /// No engine events: routing decisions are written into the primary and
    /// expire after the TTL. This is the frontend's `use_kv_events=false`
    /// approximate mode.
    ApproximateTtl(Duration),
}

/// Indexer shape derived from the router's indexer configuration slice, mirroring the
/// frontend `KvRouter` indexer resolution so a selection service built from the same
/// configuration indexes the same way.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexerPolicy {
    pub primary: PrimaryRetention,
    /// TTL of the predict-on-route side indexer layered over an event-driven
    /// primary (`router_predicted_ttl_secs`). `None` disables it.
    pub side_ttl: Option<Duration>,
}

impl Default for IndexerPolicy {
    fn default() -> Self {
        Self::event_driven()
    }
}

impl IndexerPolicy {
    pub fn event_driven() -> Self {
        Self {
            primary: PrimaryRetention::EventDriven,
            side_ttl: None,
        }
    }

    /// Resolve the indexer shape for `config`.
    ///
    /// Rejects the same combinations the frontend rejects. The local side indexer
    /// is TTL-only, so `router_approximate_cache_policy=lru` is rejected with
    /// `use_kv_events=true` and falls back to TTL with a warning otherwise.
    pub fn from_config(config: &IndexerConfig) -> Result<Self> {
        if config.use_kv_events
            && config.approximate_cache_policy == ApproximateCachePolicyKind::Lru
        {
            anyhow::bail!(
                "router_approximate_cache_policy=lru requires use_kv_events=false; the local side indexer is TTL-only"
            );
        }
        if config.predicted_ttl_secs.is_some() && !config.use_kv_events {
            anyhow::bail!(
                "router_predicted_ttl_secs requires use_kv_events=true; \
                 do not combine a primary approximate indexer with a side approximate indexer"
            );
        }
        if config.use_kv_events {
            return Ok(Self {
                primary: PrimaryRetention::EventDriven,
                side_ttl: config.predicted_ttl_secs.map(Duration::from_secs_f64),
            });
        }
        if config.approximate_cache_policy == ApproximateCachePolicyKind::Lru {
            tracing::warn!(
                "router_approximate_cache_policy=lru is not supported by the selection service yet; falling back to TTL retention"
            );
        }
        Ok(Self {
            primary: PrimaryRetention::ApproximateTtl(Duration::from_secs_f64(config.ttl_secs)),
            side_ttl: None,
        })
    }
}

/// Predict-on-route side indexer: a short-TTL approximate index that routing
/// decisions populate so a worker gets cache credit for a prompt before the
/// engine's first KV event for it arrives. Always local, never dumped or
/// replayed, and never used to seed lower-tier lookups.
#[derive(Clone)]
pub enum SideIndexer {
    KvIndexer(KvIndexer),
    Concurrent(Arc<ThreadPoolIndexer<ConcurrentRadixTreeCompressed>>),
}

impl SideIndexer {
    /// `cancel` stops the single-threaded indexer's pruning task.
    pub fn new(
        ttl: Duration,
        block_size: u32,
        num_threads: usize,
        metrics: Arc<KvIndexerMetrics>,
        cancel: CancellationToken,
    ) -> Self {
        let prune_config = Some(PruneConfig { ttl });
        if num_threads > 1 {
            return Self::Concurrent(Arc::new(ThreadPoolIndexer::new_with_metrics_and_pruning(
                ConcurrentRadixTreeCompressed::new(),
                num_threads,
                block_size,
                Some(metrics),
                prune_config,
            )));
        }
        Self::KvIndexer(KvIndexer::new_with_pruning(
            cancel,
            block_size,
            metrics,
            prune_config,
        ))
    }

    /// How long a recorded routing decision stays in this index.
    pub fn ttl(&self) -> Option<Duration> {
        match self {
            Self::KvIndexer(indexer) => indexer.approximate_ttl(),
            Self::Concurrent(indexer) => indexer.approximate_ttl(),
        }
    }

    pub(super) async fn find_matches_input(
        &self,
        sequence: HashInput<'_>,
    ) -> Result<OverlapScores, KvRouterError> {
        match self {
            Self::KvIndexer(indexer) => {
                indexer
                    .find_matches(sequence.into_owned_at_boundary())
                    .await
            }
            Self::Concurrent(indexer) => {
                Ok(indexer.backend().find_matches(sequence.as_slice(), false))
            }
        }
    }

    pub(super) async fn record_routing_decision(
        &self,
        worker: WorkerWithDpRank,
        hashes: RoutingDecisionHashes,
    ) -> Result<(), KvRouterError> {
        match self {
            Self::KvIndexer(indexer) => {
                indexer
                    .process_routing_decision_with_hashes(
                        worker,
                        hashes.local_hashes,
                        hashes.sequence_hashes,
                    )
                    .await
            }
            Self::Concurrent(indexer) => {
                indexer
                    .process_routing_decision_hash_slices(
                        worker,
                        &hashes.local_hashes,
                        &hashes.sequence_hashes,
                    )
                    .await
            }
        }
    }

    async fn reset_worker_dp_rank_and_wait(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
    ) -> Result<(), KvRouterError> {
        match self {
            Self::KvIndexer(indexer) => {
                indexer
                    .reset_worker_dp_rank_and_wait(worker_id, dp_rank)
                    .await
            }
            Self::Concurrent(indexer) => {
                indexer
                    .reset_worker_dp_rank_and_wait(worker_id, dp_rank)
                    .await
            }
        }
    }

    /// Remove every rank of a worker. The thread-pool index has applied the
    /// removal when this returns; the single-threaded one has with `wait`.
    async fn remove_worker(&self, worker_id: WorkerId, wait: bool) {
        match self {
            Self::KvIndexer(indexer) => remove_queued_worker(indexer, worker_id, wait).await,
            Self::Concurrent(indexer) => indexer.remove_worker(worker_id).await,
        }
    }

    /// [`Self::remove_worker`] for one rank of a worker.
    async fn remove_worker_dp_rank(&self, worker: WorkerWithDpRank, wait: bool) {
        match self {
            Self::KvIndexer(indexer) => remove_queued_rank(indexer, worker, wait).await,
            Self::Concurrent(indexer) => {
                indexer
                    .remove_worker_dp_rank(worker.worker_id, worker.dp_rank)
                    .await
            }
        }
    }
}

/// A primary index served by another process, with transport supplied by the host.
#[async_trait]
pub trait RemotePrimary: Send + Sync {
    async fn find_matches_by_tier(
        &self,
        block_hashes: Vec<LocalBlockHash>,
        device_only: bool,
    ) -> Result<TieredMatchDetails>;

    async fn find_matches_by_tier_with_limit(
        &self,
        block_hashes: Vec<LocalBlockHash>,
        device_only: bool,
        _max_reusable_blocks: Option<usize>,
    ) -> Result<TieredMatchDetails> {
        self.find_matches_by_tier(block_hashes, device_only).await
    }

    /// Write a booked routing decision into an approximate remote primary.
    async fn record_routing_decision(
        &self,
        worker: WorkerWithDpRank,
        hashes: RoutingDecisionHashes,
    ) -> Result<()>;

    /// Whether the remote primary is fed by engine KV events (a side indexer
    /// may overlay it) rather than by routing decisions.
    fn use_kv_events(&self) -> bool;
}

/// Block-content indexer for one routing partition: a primary device-tier
/// backend plus a per-tier registry of lower-tier indexers (host-pinned,
/// disk, …), or a remote primary, or nothing when routing is load-only.
///
/// `approx` is the optional predict-on-route side indexer, queried alongside
/// the primary and merged by per-worker max. `primary_records_routing_decisions`
/// marks an approximate primary (no engine events) that routing decisions
/// populate directly. At most one of the two is active.
#[derive(Clone)]
pub enum Indexer {
    Single {
        primary: KvIndexer,
        lower_tier: LowerTierIndexers,
        approx: Option<SideIndexer>,
        primary_records_routing_decisions: bool,
        session_updates: Option<SessionUpdateSender>,
    },
    Concurrent {
        primary: Arc<ThreadPoolIndexer<ConcurrentRadixTreeCompressed>>,
        lower_tier: LowerTierIndexers,
        approx: Option<SideIndexer>,
        primary_records_routing_decisions: bool,
        session_updates: Option<SessionUpdateSender>,
    },
    /// Primary served by another process. Lower tiers are that process's
    /// concern and arrive in its tiered response; only the side indexer is
    /// local.
    Remote {
        primary: Arc<dyn RemotePrimary>,
        approx: Option<SideIndexer>,
        primary_records_routing_decisions: bool,
        recurrent_layouts: Arc<crate::KvCacheGroupResidency>,
    },
    /// No KV awareness.
    None,
}

impl Indexer {
    /// Resolve the selected source's routing chain to live native transfer IDs.
    /// A native-only index can return the chain directly. An index with translated
    /// sources must resolve the aliases before passing a chain to an engine.
    pub fn transfer_block_hashes<'a>(
        &self,
        source: crate::KvTransferCandidateSource,
        hashes: &'a [ExternalSequenceBlockHash],
    ) -> Option<std::borrow::Cow<'a, [ExternalSequenceBlockHash]>> {
        self.transfer_block_hashes_with_local_prefix(source, hashes, 0, [])
    }

    /// Keep the hint root-aligned while requiring source aliases only for the
    /// fetched suffix. Earlier positions may use the target's live native IDs.
    pub fn transfer_block_hashes_with_local_prefix<'a>(
        &self,
        source: crate::KvTransferCandidateSource,
        hashes: &'a [ExternalSequenceBlockHash],
        local_prefix_blocks: usize,
        local_sources: impl IntoIterator<Item = crate::KvTransferCandidateSource>,
    ) -> Option<std::borrow::Cow<'a, [ExternalSequenceBlockHash]>> {
        if local_prefix_blocks > hashes.len() {
            return None;
        }
        let mut translated = None;
        let contains_routing_ids =
            self.resolve_transfer_block_hashes(source, hashes, &mut translated);
        if let Some(ids) = &translated {
            if ids[local_prefix_blocks..].iter().any(Option::is_none) {
                return None;
            }
            if ids[..local_prefix_blocks].iter().any(Option::is_none) {
                for local in local_sources {
                    self.resolve_transfer_block_hashes(
                        local,
                        &hashes[..local_prefix_blocks],
                        &mut translated,
                    );
                }
            }
        }
        match translated {
            None if contains_routing_ids => None,
            None => Some(std::borrow::Cow::Borrowed(hashes)),
            Some(translated) => translated
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .map(std::borrow::Cow::Owned),
        }
    }

    fn resolve_transfer_block_hashes(
        &self,
        source: crate::KvTransferCandidateSource,
        hashes: &[ExternalSequenceBlockHash],
        translated: &mut Option<Vec<Option<ExternalSequenceBlockHash>>>,
    ) -> bool {
        let Some((primary, lower_tier)) = self.block_id_tables() else {
            return false;
        };
        let mut contains_routing_ids = primary.resolve_into(source, hashes, translated);
        for indexer in lower_tier.all() {
            contains_routing_ids |= indexer
                .backend()
                .native_block_ids
                .resolve_into(source, hashes, translated);
        }
        contains_routing_ids
    }

    /// A reused rank may still share routing IDs with other workers' prefixes.
    /// Read this at source registration, after the previous source is retired.
    pub fn has_routing_block_ids(&self) -> bool {
        self.block_id_tables().is_some_and(|(primary, lower)| {
            primary.has_routing_block_ids()
                || lower
                    .all()
                    .iter()
                    .any(|index| index.backend().native_block_ids.has_routing_block_ids())
        })
    }

    /// Raw listeners choose the existing partition's scheme before they admit any events.
    pub fn mark_routing_block_ids(&self) {
        if let Some((primary, _)) = self.block_id_tables() {
            primary.mark_routing_block_ids();
        }
    }

    /// Enable canonical IDs after retiring every native source, with their writers
    /// quiesced. A concurrent tree can retain unowned edges until its next sweep.
    pub fn enable_routing_block_ids_after_retirement(&self) -> bool {
        if let Self::Concurrent { primary, .. } = self
            && !primary.backend().discard_retired_native_roots()
        {
            return false;
        }
        self.mark_routing_block_ids();
        true
    }

    fn block_id_tables(
        &self,
    ) -> Option<(&crate::native_block_ids::NativeBlockIds, &LowerTierIndexers)> {
        match self {
            Self::Single {
                primary,
                lower_tier,
                ..
            } => Some((&primary.native_block_ids, lower_tier)),
            Self::Concurrent {
                primary,
                lower_tier,
                ..
            } => Some((&primary.backend().native_block_ids, lower_tier)),
            Self::Remote { .. } | Self::None => None,
        }
    }

    fn approx(&self) -> Option<&SideIndexer> {
        match self {
            Self::Single { approx, .. }
            | Self::Concurrent { approx, .. }
            | Self::Remote { approx, .. } => approx.as_ref(),
            Self::None => None,
        }
    }

    /// Whether the checkpoint table lists an owner as hybrid.
    fn lists_hybrid_owners(&self) -> bool {
        match self {
            Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. } => {
                lower_tier.group_residency().is_active()
            }
            Self::Remote {
                recurrent_layouts, ..
            } => recurrent_layouts.is_active(),
            Self::None => false,
        }
    }

    pub fn supports_overlap_refresh(&self) -> bool {
        matches!(self, Self::Single { .. } | Self::Concurrent { .. })
    }

    pub fn supports_kv_transfer_chain_retention(&self) -> bool {
        matches!(
            self,
            Self::Single {
                approx: None,
                primary_records_routing_decisions: false,
                ..
            } | Self::Concurrent {
                approx: None,
                primary_records_routing_decisions: false,
                ..
            }
        )
    }

    /// Publish a control-plane residency projection for subsequent lookups.
    pub fn set_residency_projection(&self, projection: ResidencyProjection) {
        match self {
            Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. } => {
                lower_tier.set_residency_projection(projection)
            }
            Self::Remote { .. } | Self::None => {}
        }
    }

    pub fn set_residency_routing_snapshot(&self, snapshot: ResidencyRoutingSnapshot) {
        match self {
            Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. } => {
                lower_tier.set_residency_routing_snapshot(snapshot)
            }
            Self::Remote { .. } | Self::None => {}
        }
    }

    /// Apply an event without tier dispatch — kept for callers that have
    /// already determined this is a device-tier event. Most callers should
    /// use [`Self::apply_event_routed`]. A group-tagged event still goes to
    /// the presence table, never to the attention tree.
    pub async fn apply_event(&self, mut event: RouterEvent) {
        if changes_checkpoints(&event) {
            let (rest, checkpoints) = self.queue_checkpoint_change(event);
            // Waits as the other two paths do: for a clear, and for the
            // store that lists a hybrid owner.
            if let Err(error) = checkpoints_applied(checkpoints).await {
                tracing::error!(%error, "Failed to apply a recurrent checkpoint change");
            }
            let Some(rest) = rest else {
                return;
            };
            event = rest;
        }
        match self {
            Indexer::Single { primary, .. } => primary.apply_event(event).await,
            Indexer::Concurrent { primary, .. } => primary.apply_event(event).await,
            Indexer::Remote { .. } | Indexer::None => {
                tracing::trace!("Dropping KV event: no local primary indexer");
            }
        }
    }

    /// Apply an event, routing to the device-tier primary when
    /// `event.storage_tier.is_gpu()` and to the appropriate lower-tier
    /// indexer otherwise. `Cleared` events fan out to their applicable physical
    /// indexes according to the event's reset scope. Failures are logged and
    /// the first one is returned after every tier was attempted.
    pub async fn apply_event_routed(&self, mut event: RouterEvent) -> Result<(), KvRouterError> {
        let targets_primary = match event.targets_primary() {
            Ok(targets_primary) => targets_primary,
            Err(_) => {
                match self {
                    Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. } => {
                        lower_tier.record_unsupported_residency_event(&event);
                    }
                    Self::Remote { .. } | Self::None => {}
                }
                return Ok(());
            }
        };
        let is_clear = matches!(&event.event.data, KvCacheEventData::Cleared);
        let mut reset_error = None;
        if changes_checkpoints(&event) {
            let (rest, checkpoints) = self.queue_checkpoint_change(event);
            // A tagged event waits only if it is a clear or the store that
            // lists its owner as hybrid.
            let Some(rest) = rest else {
                return checkpoints_applied(checkpoints).await;
            };
            // An untagged event that changes checkpoints is a clear.
            if let Err(error) = checkpoints_applied(checkpoints).await {
                tracing::warn!(%error, "Failed to reset recurrent checkpoint presence");
                reset_error = Some(error);
            }
            event = rest;
        }
        match self {
            Indexer::Single {
                primary,
                lower_tier,
                ..
            } => {
                if is_clear {
                    if targets_primary
                        && let Err(error) = primary.apply_event_and_wait(event.clone()).await
                    {
                        tracing::warn!(%error, "Failed to reset primary residency");
                        reset_error.get_or_insert(error);
                    }
                    for indexer in lower_tier.all() {
                        if let Err(error) = indexer.apply_event_and_wait(event.clone()).await {
                            tracing::warn!(%error, "Failed to reset lower-tier residency");
                            reset_error.get_or_insert(error);
                        }
                    }
                    if let Some(error) = reset_error {
                        return Err(error);
                    }
                } else if targets_primary {
                    primary.apply_event(event).await;
                } else {
                    lower_tier
                        .get_or_create(event.storage_tier)
                        .apply_event(event)
                        .await;
                }
            }
            Indexer::Concurrent {
                primary,
                lower_tier,
                ..
            } => {
                if is_clear {
                    if targets_primary
                        && let Err(error) = primary.apply_event_and_wait(event.clone()).await
                    {
                        tracing::warn!(%error, "Failed to reset primary residency");
                        reset_error.get_or_insert(error);
                    }
                    for indexer in lower_tier.all() {
                        if let Err(error) = indexer.apply_event_and_wait(event.clone()).await {
                            tracing::warn!(%error, "Failed to reset lower-tier residency");
                            reset_error.get_or_insert(error);
                        }
                    }
                    if let Some(error) = reset_error {
                        return Err(error);
                    }
                } else if targets_primary {
                    primary.apply_event(event).await;
                } else {
                    lower_tier
                        .get_or_create(event.storage_tier)
                        .apply_event(event)
                        .await;
                }
            }
            Indexer::Remote { .. } | Indexer::None => {
                tracing::trace!("Dropping KV event: no local primary indexer");
            }
        }
        Ok(())
    }

    /// Whether [`Self::declare_recurrent_layout`] has an effect on this
    /// indexer.
    pub fn keeps_recurrent_layouts(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// See [`crate::KvCacheGroupResidency::declare_layout`]. A local indexer
    /// queues the declaration on the worker's checkpoint lane, behind its
    /// earlier changes.
    pub fn declare_recurrent_layout(&self, worker: WorkerWithDpRank) {
        self.declare_recurrent_layouts(&[worker]);
    }

    /// Declare every rank in `workers`, as [`Self::declare_recurrent_layout`]
    /// does for one. The table copies its worker summaries once per call on
    /// a remote primary and once per checkpoint lane on a local indexer, so
    /// a caller that has a fleet's ranks passes them together.
    pub fn declare_recurrent_layouts(&self, workers: &[WorkerWithDpRank]) {
        if workers.is_empty() {
            return;
        }
        let owners: Vec<_> = workers
            .iter()
            .copied()
            .map(crate::prelude::ResidencyOwner::worker)
            .collect();
        match self {
            Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. } => {
                lower_tier.checkpoint_lanes().declare(&owners);
            }
            // A remote primary keeps the layouts only. Declarations and
            // removals are its table's only changes, and they are made on
            // the task that delivers them.
            Self::Remote {
                recurrent_layouts, ..
            } => recurrent_layouts.declare_layouts(&owners),
            Self::None => {}
        }
    }

    /// Forget the layout of a worker rank that left discovery. A remote
    /// primary's table hears of a worker only through declarations, so no
    /// removal reaches it another way, and the rank would stay hybrid for the
    /// life of the router.
    ///
    /// A local indexer keeps the rank listed. A reset of the rank clears its
    /// checkpoints, and only the standalone indexer service issues the
    /// removal that unlists it. In a frontend the rank therefore stays
    /// listed for the life of the router. It holds no checkpoint, so no
    /// lookup credits it, but its registration is kept, the table stays
    /// active after the last hybrid worker leaves, and a dump announces the
    /// rank with an empty store. It is not retired here: a tagged store of
    /// the departed worker that arrives later would register the rank again,
    /// with its checkpoints.
    pub fn retire_recurrent_layout(&self, worker: WorkerWithDpRank) {
        self.retire_recurrent_layouts(&[worker]);
    }

    /// Forget the layouts of the ranks in `workers`, as
    /// [`Self::retire_recurrent_layout`] does for one, with one copy of the
    /// table's worker summaries for the call.
    pub fn retire_recurrent_layouts(&self, workers: &[WorkerWithDpRank]) {
        if let Self::Remote {
            recurrent_layouts, ..
        } = self
        {
            recurrent_layouts.remove_worker_ranks(workers);
        }
    }

    /// Queue the event's part in recurrent checkpoint presence on the
    /// checkpoint lanes: nothing of it is applied on the calling task.
    ///
    /// A tagged event belongs to presence alone, never to the attention
    /// indexes, so `None` comes back in its place. An untagged event comes
    /// back; an untagged clear invalidates both, and the barrier completes
    /// once the lanes have applied its checkpoint part. The barrier of a
    /// tagged store that lists its owner as hybrid completes once the owner
    /// is listed, and the caller waits for it before it delivers the
    /// owner's attention blocks. Callers pass only an event that
    /// [`changes_checkpoints`].
    fn queue_checkpoint_change(
        &self,
        event: RouterEvent,
    ) -> (Option<RouterEvent>, Result<LaneBarrier, KvRouterError>) {
        match self {
            Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. } => {
                lower_tier.checkpoint_lanes().admit(event)
            }
            Self::Remote { .. } | Self::None => (Some(event), Ok(LaneBarrier::default())),
        }
    }

    /// Admit one event with backpressure: a `Cleared` event completes only once
    /// every local tier has applied it (a completion barrier for recovery), a
    /// device event waits for the primary's queue to accept it, and a lower-tier
    /// or recurrent checkpoint event is enqueued. The recurrent checkpoint store
    /// that lists its owner as hybrid completes once the owner is listed. Unlike
    /// [`Self::apply_event_routed`], the first failure stops the fan-out.
    pub async fn try_apply_event(&self, mut event: RouterEvent) -> Result<(), KvRouterError> {
        // Checked before the checkpoint lanes take a tagged event, so that
        // one whose domain does not resolve is counted and not dropped there.
        let targets_primary = match event.targets_primary() {
            Ok(targets_primary) => targets_primary,
            Err(_) => {
                match self {
                    Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. } => {
                        lower_tier.record_unsupported_residency_event(&event);
                    }
                    Self::Remote { .. } | Self::None => {
                        record_unsupported_residency_event(None, &event);
                    }
                }
                return Ok(());
            }
        };
        if changes_checkpoints(&event) {
            let (rest, checkpoints) = self.queue_checkpoint_change(event);
            // A clear leaves something to wait for, and so does the store
            // that lists its owner as hybrid.
            checkpoints_applied(checkpoints).await?;
            let Some(rest) = rest else {
                return Ok(());
            };
            event = rest;
        }
        let session_update = match self {
            Self::Single {
                session_updates, ..
            }
            | Self::Concurrent {
                session_updates, ..
            } => session_updates.as_ref().and_then(|sender| {
                sender
                    .mutation_from_event(&event, targets_primary)
                    .map(|mutation| (sender.clone(), mutation))
            }),
            Self::Remote { .. } | Self::None => None,
        };
        let is_clear = matches!(&event.event.data, KvCacheEventData::Cleared);
        match self {
            Self::Single {
                primary,
                lower_tier,
                ..
            } => {
                if is_clear {
                    if targets_primary {
                        primary.apply_event_and_wait(event.clone()).await?;
                    }
                    for indexer in lower_tier.all() {
                        indexer.apply_event_and_wait(event.clone()).await?;
                    }
                } else if targets_primary {
                    primary
                        .event_sender()
                        .send(event)
                        .await
                        .map_err(|_| KvRouterError::IndexerOffline)?;
                } else {
                    lower_tier
                        .get_or_create(event.storage_tier)
                        .enqueue_event(event)?;
                }
            }
            Self::Concurrent {
                primary,
                lower_tier,
                ..
            } => {
                if is_clear {
                    if targets_primary {
                        primary.apply_event_and_wait(event.clone()).await?;
                    }
                    for indexer in lower_tier.all() {
                        indexer.apply_event_and_wait(event.clone()).await?;
                    }
                } else if targets_primary {
                    primary.enqueue_event(event)?;
                } else {
                    lower_tier
                        .get_or_create(event.storage_tier)
                        .enqueue_event(event)?;
                }
            }
            Self::Remote { .. } | Self::None => {
                tracing::trace!("Dropping KV event: no local primary indexer");
            }
        }
        if let Some((sender, update)) = session_update {
            sender.enqueue(update)?;
        }
        Ok(())
    }

    /// Replay a dump, as recovery does once it has reset what the dump
    /// replaces. An attention event is admitted as [`Self::try_apply_event`]
    /// admits it. The replay returns once the checkpoint lanes have applied
    /// the dump's recurrent checkpoint events, and fails if a lane ends with
    /// one of them queued: the caller then does not take the dump's cursor.
    ///
    /// A dump lists its recurrent checkpoint events last, and the replay
    /// applies them first. A lookup reads a rank the checkpoint table does
    /// not list as a dense worker, so the store that lists a rank goes ahead
    /// of the rank's attention blocks. The replay queues all of them and
    /// waits once, before the first attention event
    /// (`CheckpointLanes::admit_replayed`). Admitted one by one, each store
    /// that lists a rank would be waited for and would publish a registry
    /// snapshot of its own, which a peer's dump of a whole fleet pays once
    /// per rank.
    ///
    /// Events in any other order are admitted one by one, in that order: a
    /// recurrent checkpoint event or a clear that comes before an attention
    /// event stays before it. A dump with no recurrent checkpoint event, as
    /// a dense fleet's is, is admitted the same way and waits for nothing.
    pub async fn replay_dump(&self, mut events: Vec<RouterEvent>) -> Result<(), KvRouterError> {
        let (Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. }) = self else {
            for event in events {
                self.try_apply_event(event).await?;
            }
            return Ok(());
        };
        let lanes = lower_tier.checkpoint_lanes();
        // The tagged events at the end start here. A dense dump ends with
        // an attention event, so this reads one event of it.
        let tail = events
            .iter()
            .rposition(|event| event.kv_cache_group.is_none())
            .map_or(0, |last_attention| last_attention + 1);
        if tail == events.len() || events[..tail].iter().any(changes_checkpoints) {
            let mut owners = Vec::new();
            for event in events {
                if event.kv_cache_group.is_some() {
                    owners.extend(event.residency_owner().ok());
                }
                self.try_apply_event(event).await?;
            }
            return checkpoints_applied(lanes.applied(&owners)).await;
        }
        let checkpoints = events.split_off(tail);
        let resolved = checkpoints.into_iter().filter(|event| {
            // Counted as `try_apply_event` counts it, and not queued.
            let resolves = event.targets_primary().is_ok();
            if !resolves {
                lower_tier.record_unsupported_residency_event(event);
            }
            resolves
        });
        checkpoints_applied(lanes.admit_replayed(resolved)).await?;
        for event in events {
            self.try_apply_event(event).await?;
        }
        Ok(())
    }

    pub fn session_residency_version(&self, worker: WorkerWithDpRank) -> Option<u64> {
        match self {
            Self::Single {
                session_updates, ..
            }
            | Self::Concurrent {
                session_updates, ..
            } => session_updates
                .as_ref()
                .map(|sender| sender.residency_version(worker)),
            Self::Remote { .. } | Self::None => None,
        }
    }

    pub fn enqueue_session_match(
        &self,
        session_id: &str,
        worker: WorkerWithDpRank,
        matched_hash: ExternalSequenceBlockHash,
        residency_version: u64,
    ) -> Result<(), KvRouterError> {
        match self {
            Self::Single {
                session_updates, ..
            }
            | Self::Concurrent {
                session_updates, ..
            } => match session_updates {
                Some(sender) => sender.enqueue(SessionMutation::Matched {
                    worker,
                    session_id: session_id.to_owned(),
                    matched_hash,
                    residency_version,
                }),
                None => Ok(()),
            },
            Self::Remote { .. } | Self::None => Ok(()),
        }
    }

    #[cfg(test)]
    async fn flush_session_updates(&self) -> Result<(), KvRouterError> {
        match self {
            Self::Single {
                session_updates, ..
            }
            | Self::Concurrent {
                session_updates, ..
            } => match session_updates {
                Some(updates) => updates.flush().await,
                None => Ok(()),
            },
            Self::Remote { .. } | Self::None => Ok(()),
        }
    }

    async fn enqueue_session_update_and_wait(
        &self,
        mutation: SessionMutation,
    ) -> Result<(), KvRouterError> {
        let session_updates = match self {
            Self::Single {
                session_updates, ..
            }
            | Self::Concurrent {
                session_updates, ..
            } => session_updates.as_ref(),
            Self::Remote { .. } | Self::None => None,
        };
        if let Some(session_updates) = session_updates {
            session_updates.enqueue(mutation)?;
            session_updates.flush().await?;
        }
        Ok(())
    }

    /// Reset one logical rank's cache while preserving its recurrent layout
    /// for the same source. Wait for every local tier and the side indexer.
    pub async fn reset_worker_dp_rank_and_wait(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
    ) -> Result<(), KvRouterError> {
        if let Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. } = self {
            lower_tier
                .checkpoint_lanes()
                .clear_worker(WorkerWithDpRank::new(worker_id, dp_rank))?
                .wait()
                .await?;
        }
        self.clear_rank_residency_and_wait(worker_id, dp_rank).await
    }

    /// Retire a source before reusing its worker ID and rank. Its cache and
    /// recurrent layout must both be gone before the replacement can publish.
    pub async fn remove_worker_dp_rank_and_wait(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
    ) -> Result<(), KvRouterError> {
        // Keep the hybrid layout until all attention residency is gone.
        self.clear_rank_residency_and_wait(worker_id, dp_rank)
            .await?;
        if let Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. } = self {
            lower_tier
                .checkpoint_lanes()
                .remove_worker_rank(WorkerWithDpRank::new(worker_id, dp_rank))?
                .wait()
                .await?;
        }
        Ok(())
    }

    async fn clear_rank_residency_and_wait(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
    ) -> Result<(), KvRouterError> {
        match self {
            Self::Single {
                primary,
                lower_tier,
                approx,
                ..
            } => {
                primary
                    .reset_worker_dp_rank_and_wait(worker_id, dp_rank)
                    .await?;
                for indexer in lower_tier.all() {
                    indexer
                        .reset_worker_dp_rank_and_wait(worker_id, dp_rank)
                        .await?;
                }
                if let Some(approx) = approx {
                    approx
                        .reset_worker_dp_rank_and_wait(worker_id, dp_rank)
                        .await?;
                }
            }
            Self::Concurrent {
                primary,
                lower_tier,
                approx,
                ..
            } => {
                primary
                    .reset_worker_dp_rank_and_wait(worker_id, dp_rank)
                    .await?;
                for indexer in lower_tier.all() {
                    indexer
                        .reset_worker_dp_rank_and_wait(worker_id, dp_rank)
                        .await?;
                }
                if let Some(approx) = approx {
                    approx
                        .reset_worker_dp_rank_and_wait(worker_id, dp_rank)
                        .await?;
                }
            }
            Self::Remote { approx, .. } => {
                if let Some(approx) = approx {
                    approx
                        .reset_worker_dp_rank_and_wait(worker_id, dp_rank)
                        .await?;
                }
            }
            Self::None => {}
        }
        self.enqueue_session_update_and_wait(SessionMutation::Cleared {
            worker: WorkerWithDpRank::new(worker_id, dp_rank),
        })
        .await?;
        Ok(())
    }

    /// Remove every rank of a worker from the local indexes.
    ///
    /// The attention indexes go first and the recurrent layout last. A
    /// lookup reads a rank the checkpoint table does not list as a dense
    /// worker, so a hybrid rank that was unlisted first would be credited
    /// with the whole attention prefix it still had. Listed, it is credited
    /// no further than its checkpoints while its attention blocks go.
    ///
    /// A thread-pool index has applied a removal when it returns. A
    /// single-threaded one only queues it, so the removal waits for it when
    /// the table lists a hybrid rank. A fleet without one has no layout to
    /// unlist and waits for nothing.
    pub async fn remove_worker(&self, worker_id: WorkerId) {
        let hybrid = self.lists_hybrid_owners();
        if let Some(side) = self.approx() {
            side.remove_worker(worker_id, hybrid).await;
        }
        match self {
            Indexer::Single {
                primary,
                lower_tier,
                ..
            } => {
                for indexer in lower_tier.all() {
                    indexer.remove_worker(worker_id).await;
                }
                remove_queued_worker(primary, worker_id, hybrid).await;
            }
            Indexer::Concurrent {
                primary,
                lower_tier,
                ..
            } => {
                for indexer in lower_tier.all() {
                    indexer.remove_worker(worker_id).await;
                }
                primary.remove_worker(worker_id).await;
            }
            Indexer::Remote {
                recurrent_layouts, ..
            } => recurrent_layouts.remove_worker(worker_id),
            Indexer::None => {}
        }
        if let Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. } = self
            && let Err(error) =
                checkpoints_applied(lower_tier.checkpoint_lanes().remove_worker(worker_id)).await
        {
            tracing::error!(worker_id, %error, "Failed to remove a worker's recurrent checkpoints");
        }
        if let Err(error) = self
            .enqueue_session_update_and_wait(SessionMutation::WorkerRemoved { worker_id })
            .await
        {
            tracing::warn!(%error, worker_id, "failed to clear removed worker from session prefix index");
        }
    }

    /// Wait for queued removals in the serial primary and prediction indexes
    /// before a replacement can publish or receive routing decisions under this ID.
    pub async fn remove_worker_and_wait(&self, worker_id: WorkerId) -> Result<(), KvRouterError> {
        self.remove_worker(worker_id).await;
        if let Self::Single { primary, .. } = self {
            primary.flush_and_wait().await?;
        }
        if let Some(SideIndexer::KvIndexer(side)) = self.approx() {
            side.flush_and_wait().await?;
        }
        Ok(())
    }

    /// Remove one rank of a worker from the local indexes, in the order
    /// [`Self::remove_worker`] keeps: the recurrent layout goes last.
    pub async fn remove_worker_dp_rank(&self, worker_id: WorkerId, dp_rank: u32) {
        let worker = WorkerWithDpRank::new(worker_id, dp_rank);
        let hybrid = self.lists_hybrid_owners();
        if let Some(side) = self.approx() {
            side.remove_worker_dp_rank(worker, hybrid).await;
        }
        match self {
            Indexer::Single {
                primary,
                lower_tier,
                ..
            } => {
                for indexer in lower_tier.all() {
                    indexer.remove_worker_dp_rank(worker_id, dp_rank).await;
                }
                remove_queued_rank(primary, worker, hybrid).await;
            }
            Indexer::Concurrent {
                primary,
                lower_tier,
                ..
            } => {
                for indexer in lower_tier.all() {
                    indexer.remove_worker_dp_rank(worker_id, dp_rank).await;
                }
                primary.remove_worker_dp_rank(worker_id, dp_rank).await;
            }
            Indexer::Remote {
                recurrent_layouts, ..
            } => recurrent_layouts.remove_worker_rank(WorkerWithDpRank::new(worker_id, dp_rank)),
            Indexer::None => {}
        }
        if let Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. } = self
            && let Err(error) = checkpoints_applied(
                lower_tier
                    .checkpoint_lanes()
                    .remove_worker_rank(WorkerWithDpRank::new(worker_id, dp_rank)),
            )
            .await
        {
            tracing::error!(worker_id, dp_rank, %error, "Failed to remove a worker rank's recurrent checkpoints");
        }
        if let Err(error) = self
            .enqueue_session_update_and_wait(SessionMutation::Cleared {
                worker: WorkerWithDpRank::new(worker_id, dp_rank),
            })
            .await
        {
            tracing::warn!(%error, worker_id, dp_rank, "failed to clear removed worker rank from session prefix index");
        }
    }

    /// Device-tier overlap scores, including side-indexer credit. Tier-aware
    /// callers should use [`Self::find_tiered_matches`].
    pub async fn find_matches(&self, hashes: Vec<LocalBlockHash>) -> Result<OverlapScores> {
        if self.lists_hybrid_owners() {
            return Ok(self.find_match_details(hashes).await?.overlap_scores);
        }
        let Some(side) = self.approx() else {
            return self.find_primary_matches(hashes).await;
        };
        let primary = self.find_primary_matches(hashes.clone()).await?;
        let mut merged = MatchDetails::new();
        merged.overlap_scores = primary;
        Ok(
            merge_side_or_warn(Some(side), merged, HashInput::Owned(hashes))
                .await
                .overlap_scores,
        )
    }

    /// Device-tier overlap scores from the primary only (no side-indexer credit).
    async fn find_primary_matches(&self, hashes: Vec<LocalBlockHash>) -> Result<OverlapScores> {
        Ok(match self {
            Indexer::Single { primary, .. } => primary.find_matches(hashes).await?,
            Indexer::Concurrent { primary, .. } => primary.find_matches(hashes).await?,
            Indexer::Remote { primary, .. } => {
                primary
                    .find_matches_by_tier(hashes, true)
                    .await?
                    .device
                    .overlap_scores
            }
            Indexer::None => OverlapScores::default(),
        })
    }

    /// Device match details + per-tier hits, suitable for building the
    /// Mooncake-RFC-shape per-instance breakdown.
    pub async fn find_tiered_matches(
        &self,
        sequence: Vec<LocalBlockHash>,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        self.find_tiered_matches_with_options(sequence, LowerTierQueryOptions::default())
            .await
    }

    /// [`Self::find_tiered_matches`] with lower-tier query options. Block-chain
    /// retention for KV copy sources is honored only by a local event-driven primary (see
    /// [`Self::supports_kv_transfer_chain_retention`]); other shapes ignore it.
    pub async fn find_tiered_matches_with_options(
        &self,
        sequence: Vec<LocalBlockHash>,
        options: LowerTierQueryOptions,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        self.find_tiered_matches_with_limit(sequence, options, None)
            .await
    }

    /// [`Self::find_tiered_matches_with_options`] for a request whose engine
    /// can reuse at most `max_reusable_blocks` blocks: its prefix lookup
    /// excludes the final prompt token. The limit caps hybrid workers only.
    pub async fn find_tiered_matches_with_limit(
        &self,
        sequence: Vec<LocalBlockHash>,
        options: LowerTierQueryOptions,
        max_reusable_blocks: Option<usize>,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        let options = LowerTierQueryOptions {
            retain_kv_transfer_chain: options.retain_kv_transfer_chain
                && self.supports_kv_transfer_chain_retention(),
        };
        self.find_matches_by_tier_with_limit(sequence, options, max_reusable_blocks)
            .await
    }

    /// Borrowed variant of [`Self::find_tiered_matches_with_options`].
    pub async fn find_tiered_matches_ref_with_options(
        &self,
        sequence: &[LocalBlockHash],
        options: LowerTierQueryOptions,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        self.find_tiered_matches_ref_with_limit(sequence, options, None)
            .await
    }

    /// Borrowed variant of [`Self::find_tiered_matches_with_limit`].
    pub async fn find_tiered_matches_ref_with_limit(
        &self,
        sequence: &[LocalBlockHash],
        options: LowerTierQueryOptions,
        max_reusable_blocks: Option<usize>,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        let options = LowerTierQueryOptions {
            retain_kv_transfer_chain: options.retain_kv_transfer_chain
                && self.supports_kv_transfer_chain_retention(),
        };
        self.find_matches_by_tier_ref_with_limit(sequence, options, max_reusable_blocks)
            .await
    }

    /// Wait for admitted residency events on every local tier before a recovered
    /// partition is made available to listeners and transfer-hint lookups.
    pub async fn flush_residency_events(&self) -> Result<(), KvRouterError> {
        let lower_tier = match self {
            Self::Single {
                primary,
                lower_tier,
                ..
            } => {
                primary.flush_and_wait().await?;
                lower_tier
            }
            Self::Concurrent {
                primary,
                lower_tier,
                ..
            } => {
                primary.flush_and_wait().await?;
                lower_tier
            }
            Self::Remote { .. } | Self::None => return Ok(()),
        };
        for indexer in lower_tier.all() {
            indexer.flush_and_wait().await?;
        }
        lower_tier.checkpoint_lanes().flush().await
    }

    /// Dump every event tracked by this indexer in a form replayable by a
    /// peer's [`Self::replay_dump`]: the primary device-tier dump first,
    /// then every allocated lower-tier indexer's dump with `storage_tier`
    /// retagged to the tier it lives in, then the recurrent checkpoint
    /// events.
    pub async fn dump_events(&self) -> Result<Vec<RouterEvent>, KvRouterError> {
        let (primary_events, lower_tier_entries) = match self {
            Indexer::Single {
                primary,
                lower_tier,
                ..
            } => (primary.dump_events().await?, lower_tier.entries()),
            Indexer::Concurrent {
                primary,
                lower_tier,
                ..
            } => (primary.dump_events().await?, lower_tier.entries()),
            // The remote service owns the events; a peer recovers from it, not
            // from this process.
            Indexer::Remote { .. } => return Ok(Vec::new()),
            Indexer::None => {
                return Err(KvRouterError::Unsupported(
                    "event dumping requires a KV indexer".to_string(),
                ));
            }
        };

        let mut out = primary_events;
        for (tier, indexer) in lower_tier_entries {
            let events = indexer.dump_events().await?;
            for mut event in events {
                event.storage_tier = tier;
                out.push(event);
            }
        }
        if let Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. } = self {
            // As each index's dump does, this one holds what the lanes had
            // queued when it was asked for.
            lower_tier.checkpoint_lanes().flush().await?;
            out.extend(lower_tier.group_residency().dump_events());
        }
        Ok(out)
    }

    pub fn uses_approximate_lru(&self) -> bool {
        match self {
            Self::Single { primary, .. } => primary.approximate_lru_enabled(),
            Self::Concurrent { primary, .. } => primary.approximate_lru_enabled(),
            Self::Remote { .. } | Self::None => false,
        }
    }

    pub fn set_approximate_lru_capacity_now(
        &self,
        worker: WorkerWithDpRank,
        incarnation: ApproximateLruIncarnation,
        capacity: Option<usize>,
    ) -> Result<(), KvRouterError> {
        match self {
            Self::Single { primary, .. } => {
                primary.set_approximate_lru_capacity_now(worker, incarnation, capacity)
            }
            Self::Concurrent { primary, .. } => {
                primary.set_approximate_lru_capacity_now(worker, incarnation, capacity)
            }
            Self::Remote { .. } | Self::None => Ok(()),
        }
    }

    pub async fn approximate_lru_stats(&self) -> Result<ApproximateLruStats, KvRouterError> {
        match self {
            Self::Single { primary, .. } => primary.approximate_lru_stats().await,
            Self::Concurrent { primary, .. } => primary.approximate_lru_stats().await,
            Self::Remote { .. } | Self::None => Ok(ApproximateLruStats::default()),
        }
    }

    /// Live per-rank block counts from the local primary, which starts keeping them on the first
    /// call; `None` without a local primary. The counts also carry the local lower tiers, for
    /// cache-owner block counts.
    pub fn track_resident_blocks(&self) -> Option<ResidentBlockCountsHandle> {
        match self {
            Self::Single {
                primary,
                lower_tier,
                ..
            } => Some(primary.track_resident_blocks().with_lower_tier(lower_tier)),
            Self::Concurrent {
                primary,
                lower_tier,
                ..
            } => Some(primary.track_resident_blocks().with_lower_tier(lower_tier)),
            Self::Remote { .. } | Self::None => None,
        }
    }
}

#[async_trait]
impl TieredMatchProvider for Indexer {
    async fn find_tiered_matches(
        &self,
        sequence: &[LocalBlockHash],
    ) -> Result<TieredMatchDetails, KvRouterError> {
        self.find_tiered_matches_ref_with_options(sequence, LowerTierQueryOptions::default())
            .await
    }

    async fn find_tiered_matches_with_options(
        &self,
        sequence: &[LocalBlockHash],
        options: LowerTierQueryOptions,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        self.find_tiered_matches_ref_with_options(sequence, options)
            .await
    }

    async fn find_tiered_matches_with_limit(
        &self,
        sequence: &[LocalBlockHash],
        options: LowerTierQueryOptions,
        max_reusable_blocks: Option<usize>,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        self.find_tiered_matches_ref_with_limit(sequence, options, max_reusable_blocks)
            .await
    }
}

/// Event builders shared with kv-router's service tests.
#[cfg(any(test, feature = "testing"))]
pub mod test_util {
    use super::{Indexer, SideIndexer};
    use crate::KvIndexerInterface;
    use crate::prelude::{
        ExternalSequenceBlockHash, KvCacheEvent, KvCacheEventData, KvCacheStoreData,
        KvCacheStoredBlockData, LocalBlockHash, RouterEvent, StorageTier,
        compute_seq_hash_for_block,
    };

    /// Construct a STORE [`RouterEvent`] for `local_hashes` that chain off
    /// `prefix_hashes` (the parent path). The event is tagged `storage_tier`.
    /// Mirrors the helper used in the request-plane tests so behavior across
    /// the two indexer surfaces stays comparable.
    pub fn store_event(
        worker_id: u64,
        dp_rank: u32,
        event_id: u64,
        prefix_hashes: &[u64],
        local_hashes: &[u64],
        storage_tier: StorageTier,
    ) -> RouterEvent {
        let prefix_block_hashes: Vec<LocalBlockHash> =
            prefix_hashes.iter().copied().map(LocalBlockHash).collect();
        let parent_hash = compute_seq_hash_for_block(&prefix_block_hashes)
            .last()
            .copied()
            .map(ExternalSequenceBlockHash);

        let full_hashes: Vec<LocalBlockHash> = prefix_hashes
            .iter()
            .chain(local_hashes.iter())
            .copied()
            .map(LocalBlockHash)
            .collect();
        let full_sequence_hashes = compute_seq_hash_for_block(&full_hashes);
        let new_sequence_hashes = &full_sequence_hashes[prefix_hashes.len()..];
        let blocks = local_hashes
            .iter()
            .zip(new_sequence_hashes.iter())
            .map(|(&local_hash, &sequence_hash)| KvCacheStoredBlockData {
                block_hash: ExternalSequenceBlockHash(sequence_hash),
                tokens_hash: LocalBlockHash(local_hash),
                mm_extra_info: None,
            })
            .collect();

        RouterEvent::with_storage_tier(
            worker_id,
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash,
                    start_position: None,
                    blocks,
                }),
                dp_rank,
            },
            storage_tier,
        )
    }

    /// Waits for the side indexer, if any, to apply everything queued.
    pub async fn flush_side(approx: &Option<SideIndexer>) {
        match approx {
            Some(SideIndexer::KvIndexer(side)) => {
                let _ = side.flush().await;
            }
            Some(SideIndexer::Concurrent(side)) => {
                let _ = side.flush().await;
            }
            None => {}
        }
    }

    /// Wait until every locally enqueued event and routing decision is applied.
    pub async fn flush(indexer: &Indexer) {
        if let Indexer::Single { lower_tier, .. } | Indexer::Concurrent { lower_tier, .. } = indexer
        {
            let _ = lower_tier.checkpoint_lanes().flush().await;
        }
        match indexer {
            Indexer::Single {
                primary, approx, ..
            } => {
                let _ = primary.flush().await;
                flush_side(approx).await;
            }
            Indexer::Concurrent {
                primary, approx, ..
            } => {
                let _ = primary.flush().await;
                flush_side(approx).await;
            }
            Indexer::Remote { approx, .. } => flush_side(approx).await,
            Indexer::None => {}
        }
    }

    impl Indexer {
        /// Test hook: waits until every locally enqueued event and routing decision is applied.
        pub async fn flush(&self) {
            flush(self).await
        }
    }
}

#[cfg(test)]
mod tests;

pub fn create_indexer(block_size: u32, num_threads: usize) -> Indexer {
    create_indexer_with_metrics(
        block_size,
        num_threads,
        Arc::new(KvIndexerMetrics::new_unregistered()),
    )
}

pub fn create_indexer_with_metrics(
    block_size: u32,
    num_threads: usize,
    metrics: Arc<KvIndexerMetrics>,
) -> Indexer {
    create_indexer_with_policy(
        block_size,
        num_threads,
        metrics,
        &IndexerPolicy::event_driven(),
    )
}

pub fn create_indexer_with_policy(
    block_size: u32,
    num_threads: usize,
    metrics: Arc<KvIndexerMetrics>,
    policy: &IndexerPolicy,
) -> Indexer {
    let approx = policy.side_ttl.map(|ttl| {
        SideIndexer::new(
            ttl,
            block_size,
            num_threads,
            Arc::clone(&metrics),
            CancellationToken::new(),
        )
    });
    let retention = match &policy.primary {
        PrimaryRetention::EventDriven => None,
        PrimaryRetention::ApproximateTtl(ttl) => {
            Some(ApproximateRetentionConfig::Ttl(PruneConfig { ttl: *ttl }))
        }
    };
    let primary_records_routing_decisions = retention.is_some();
    let lower_tier = LowerTierIndexers::new(num_threads.max(1), block_size);
    if num_threads > 1 {
        Indexer::Concurrent {
            primary: Arc::new(
                ThreadPoolIndexer::new_with_metrics_and_approximate_retention(
                    ConcurrentRadixTreeCompressed::new(),
                    num_threads,
                    block_size,
                    Some(metrics),
                    retention,
                ),
            ),
            lower_tier,
            approx,
            primary_records_routing_decisions,
            session_updates: None,
        }
    } else {
        Indexer::Single {
            primary: KvIndexer::new_with_approximate_retention(
                CancellationToken::new(),
                block_size,
                metrics,
                retention,
            ),
            lower_tier,
            approx,
            primary_records_routing_decisions,
            session_updates: None,
        }
    }
}

#[cfg(test)]
mod session_tests;
