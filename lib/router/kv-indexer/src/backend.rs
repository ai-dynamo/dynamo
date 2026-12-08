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

    async fn remove_worker(&self, worker_id: WorkerId) {
        match self {
            Self::KvIndexer(indexer) => indexer.remove_worker(worker_id).await,
            Self::Concurrent(indexer) => indexer.remove_worker(worker_id).await,
        }
    }

    async fn remove_worker_dp_rank(&self, worker_id: WorkerId, dp_rank: u32) {
        match self {
            Self::KvIndexer(indexer) => indexer.remove_worker_dp_rank(worker_id, dp_rank).await,
            Self::Concurrent(indexer) => indexer.remove_worker_dp_rank(worker_id, dp_rank).await,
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
            if let Err(error) = checkpoints {
                tracing::error!(%error, "Failed to queue a recurrent checkpoint change");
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
            let Some(rest) = rest else {
                return checkpoints_applied(checkpoints).await;
            };
            // Only a clear leaves something to wait for.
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
        matches!(self, Self::Single { .. } | Self::Concurrent { .. })
    }

    /// See [`crate::KvCacheGroupResidency::declare_layout`]. The declaration
    /// is queued on the worker's checkpoint lane, behind its earlier changes.
    pub fn declare_recurrent_layout(&self, worker: WorkerWithDpRank) {
        if let Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. } = self {
            lower_tier
                .checkpoint_lanes()
                .declare(crate::prelude::ResidencyOwner::worker(worker));
        }
    }

    /// Queue the event's part in recurrent checkpoint presence on the
    /// checkpoint lanes: nothing of it is applied on the calling task.
    ///
    /// A tagged event belongs to presence alone, never to the attention
    /// indexes, so `None` comes back in its place. An untagged event comes
    /// back; an untagged clear invalidates both, and the barrier completes
    /// once the lanes have applied its checkpoint part. Callers pass only an
    /// event that [`changes_checkpoints`].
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
    /// or recurrent checkpoint event is enqueued. Unlike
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
            // Only a clear leaves something to wait for.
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
        if let Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. } = self {
            lower_tier
                .checkpoint_lanes()
                .remove_worker_rank(WorkerWithDpRank::new(worker_id, dp_rank))?
                .wait()
                .await?;
        }
        self.clear_rank_residency_and_wait(worker_id, dp_rank).await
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

    pub async fn remove_worker(&self, worker_id: WorkerId) {
        if let Some(side) = self.approx() {
            side.remove_worker(worker_id).await;
        }
        if let Self::Single { lower_tier, .. } | Self::Concurrent { lower_tier, .. } = self
            && let Err(error) =
                checkpoints_applied(lower_tier.checkpoint_lanes().remove_worker(worker_id)).await
        {
            tracing::error!(worker_id, %error, "Failed to remove a worker's recurrent checkpoints");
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
                primary.remove_worker(worker_id).await;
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
            Indexer::Remote { .. } | Indexer::None => {}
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

    pub async fn remove_worker_dp_rank(&self, worker_id: WorkerId, dp_rank: u32) {
        if let Some(side) = self.approx() {
            side.remove_worker_dp_rank(worker_id, dp_rank).await;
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
        match self {
            Indexer::Single {
                primary,
                lower_tier,
                ..
            } => {
                for indexer in lower_tier.all() {
                    indexer.remove_worker_dp_rank(worker_id, dp_rank).await;
                }
                primary.remove_worker_dp_rank(worker_id, dp_rank).await;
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
            Indexer::Remote { .. } | Indexer::None => {}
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
        let options = LowerTierQueryOptions {
            retain_kv_transfer_chain: options.retain_kv_transfer_chain
                && self.supports_kv_transfer_chain_retention(),
        };
        self.find_matches_by_tier_with_options(sequence, options)
            .await
    }

    /// Borrowed variant of [`Self::find_tiered_matches_with_options`].
    pub async fn find_tiered_matches_ref_with_options(
        &self,
        sequence: &[LocalBlockHash],
        options: LowerTierQueryOptions,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        let options = LowerTierQueryOptions {
            retain_kv_transfer_chain: options.retain_kv_transfer_chain
                && self.supports_kv_transfer_chain_retention(),
        };
        self.find_matches_by_tier_ref_with_options(sequence, options)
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
    /// peer's [`Self::apply_event_routed`]: the primary device-tier dump first,
    /// then every allocated lower-tier indexer's dump with `storage_tier`
    /// retagged to the tier it lives in.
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
mod tests {
    use super::test_util::{flush, store_event};
    use super::*;
    use crate::KvIndexerInterface;
    use crate::prelude::{
        KvCacheEvent, LocalBlockHash, ResidencyDomain, StorageTier, WorkerWithDpRank,
    };
    #[cfg(feature = "export")]
    use crate::{METRIC_EVENT_CLEARED, METRIC_STATUS_OK};

    /// Recovery replaces a rank by resetting it and admitting the source's dump
    /// (`replace_rank`). Recurrent presence has to come back with it, or a
    /// restarted router scores hybrid workers as dense.
    #[tokio::test]
    async fn recurrent_presence_survives_dump_and_rank_replacement() {
        use crate::prelude::{
            ExternalSequenceBlockHash, KvCacheGroupKind, KvCacheGroupTag, KvCacheStoreData,
            KvCacheStoredBlockData, ResidencyOwner,
        };

        let worker = WorkerWithDpRank::new(9, 0);
        let owner = ResidencyOwner::worker(worker);
        let tagged = |event_id: u64, hashes: &[u64]| {
            RouterEvent::with_storage_tier(
                worker.worker_id,
                KvCacheEvent {
                    event_id,
                    data: KvCacheEventData::Stored(KvCacheStoreData {
                        parent_hash: None,
                        start_position: None,
                        blocks: hashes
                            .iter()
                            .map(|&hash| KvCacheStoredBlockData {
                                block_hash: ExternalSequenceBlockHash(hash),
                                tokens_hash: LocalBlockHash(0),
                                mm_extra_info: None,
                            })
                            .collect(),
                    }),
                    dp_rank: worker.dp_rank,
                },
                StorageTier::Device,
            )
            .with_kv_cache_group(KvCacheGroupTag {
                kind: KvCacheGroupKind::RecurrentCheckpoint,
            })
        };
        let has_checkpoint = |indexer: &Indexer, hash: u64| {
            let Indexer::Single { lower_tier, .. } = indexer else {
                panic!("single indexer");
            };
            lower_tier.group_residency().holds(
                owner,
                ExternalSequenceBlockHash(hash),
                StorageTier::Device,
            )
        };

        // A tagged event is queued on the worker's checkpoint lane; the dump
        // waits for the lanes, so it needs no flush before it.
        let source = create_indexer(4, 1);
        source.try_apply_event(tagged(1, &[77])).await.unwrap();
        let dump = source.dump_events().await.unwrap();
        assert!(has_checkpoint(&source, 77));
        assert!(!has_checkpoint(&source, 88));

        let target = create_indexer(4, 1);
        target.try_apply_event(tagged(1, &[99])).await.unwrap();
        flush(&target).await;
        assert!(has_checkpoint(&target, 99));

        // The reset returns once the lane has cleared the rank, and the
        // dump is queued behind it.
        target
            .reset_worker_dp_rank_and_wait(worker.worker_id, worker.dp_rank)
            .await
            .unwrap();
        assert!(!has_checkpoint(&target, 99));
        for event in dump {
            target.try_apply_event(event).await.unwrap();
        }
        target.flush_residency_events().await.unwrap();
        assert!(has_checkpoint(&target, 77));
        assert!(!has_checkpoint(&target, 88));
        assert!(!has_checkpoint(&target, 99));
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn retired_rank_does_not_leave_a_recurrent_layout_in_peer_dumps(
        #[values(1, 2)] threads: usize,
    ) {
        let index = create_indexer(4, threads);
        let rank = WorkerWithDpRank::new(7, 0);
        let sibling = WorkerWithDpRank::new(7, 1);
        index.declare_recurrent_layout(rank);
        index.declare_recurrent_layout(sibling);
        let has_layout = |events: &[RouterEvent], worker: WorkerWithDpRank| {
            events.iter().any(|event| {
                event.kv_cache_group.is_some()
                    && event.worker_id == worker.worker_id
                    && event.event.dp_rank == worker.dp_rank
            })
        };
        index.reset_worker_dp_rank_and_wait(7, 0).await.unwrap();
        assert!(has_layout(&index.dump_events().await.unwrap(), rank));

        index.remove_worker_dp_rank_and_wait(7, 0).await.unwrap();
        // The replacement only publishes attention blocks.
        index
            .try_apply_event(store_event(7, 0, 1, &[], &[77], StorageTier::Device))
            .await
            .unwrap();
        let dump = index.dump_events().await.unwrap();
        assert!(!has_layout(&dump, rank));
        assert!(has_layout(&dump, sibling));
        assert!(dump.iter().any(|event| event.worker_id == 7
            && event.event.dp_rank == 0
            && event.kv_cache_group.is_none()));
    }

    /// A tagged event whose residency domain does not resolve is counted as
    /// unsupported: on the recovery ingest path, where the checkpoint lanes
    /// do not take it first and drop it uncounted, and by a worker's own
    /// index. Every indexer of the process counts into one total, so the two
    /// cases run here one after the other: neither can pass on the other's
    /// count.
    #[tokio::test]
    async fn a_tagged_event_with_an_unresolved_domain_is_counted() {
        use crate::prelude::{
            KvCacheGroupKind, KvCacheGroupTag, KvCacheStoreData, WireResidencyDomain,
        };

        let indexer = create_indexer(4, 1);
        let mut tagged = RouterEvent::with_storage_tier(
            9,
            KvCacheEvent {
                event_id: 1,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: None,
                    start_position: None,
                    blocks: Vec::new(),
                }),
                dp_rank: 0,
            },
            StorageTier::Device,
        )
        .with_kv_cache_group(KvCacheGroupTag {
            kind: KvCacheGroupKind::RecurrentCheckpoint,
        });
        tagged.residency_domain =
            WireResidencyDomain::Unknown("future_domain+kv_cache_group".into());

        // Other tests may count into the same total, so only its rise is
        // checked, once per case.
        let before = crate::metrics::ignored_residency_events();
        indexer.try_apply_event(tagged.clone()).await.unwrap();
        let after_router = crate::metrics::ignored_residency_events();
        assert!(after_router > before);
        flush(&indexer).await;
        if let Indexer::Single { lower_tier, .. } = &indexer {
            assert!(!lower_tier.group_residency().is_active());
        }

        let local = crate::LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            16,
        );
        local.apply_event_with_buffer(tagged).await.unwrap();
        assert!(crate::metrics::ignored_residency_events() > after_router);
        assert!(local.dump_events().await.unwrap().is_empty());
    }

    /// Tagged events on the recovery ingest path go to recurrent presence,
    /// not into the attention tree, and a rank reset forgets them.
    #[tokio::test]
    async fn try_apply_event_routes_tagged_events_to_group_residency() {
        use crate::prelude::{
            ExternalSequenceBlockHash, KvCacheGroupKind, KvCacheGroupTag, KvCacheStoreData,
            KvCacheStoredBlockData,
        };

        let indexer = create_indexer(4, 1);
        let worker = WorkerWithDpRank::new(9, 0);
        let tagged = RouterEvent::with_storage_tier(
            worker.worker_id,
            KvCacheEvent {
                event_id: 1,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: None,
                    start_position: None,
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(77),
                        tokens_hash: LocalBlockHash(11),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank: worker.dp_rank,
            },
            StorageTier::Device,
        )
        .with_kv_cache_group(KvCacheGroupTag {
            kind: KvCacheGroupKind::RecurrentCheckpoint,
        });
        indexer.try_apply_event(tagged).await.unwrap();
        flush(&indexer).await;
        let owner = crate::prelude::ResidencyOwner::worker(worker);
        if let Indexer::Single { lower_tier, .. } = &indexer {
            let table = lower_tier.group_residency();
            assert!(table.is_active());
            assert!(table.holds(owner, ExternalSequenceBlockHash(77), StorageTier::Device));
        }
        // The attention tree never saw the hash.
        let scores = indexer
            .find_matches(vec![LocalBlockHash(11)])
            .await
            .unwrap();
        assert!(scores.scores.is_empty());

        indexer
            .reset_worker_dp_rank_and_wait(worker.worker_id, worker.dp_rank)
            .await
            .unwrap();
        if let Indexer::Single { lower_tier, .. } = &indexer {
            let table = lower_tier.group_residency();
            assert!(table.is_active());
            assert!(!table.holds(owner, ExternalSequenceBlockHash(77), StorageTier::Device));
        }
    }

    /// Dump every tier's events from a populated indexer, replay through a
    /// fresh indexer with `apply_event_routed`, and assert the tiered query
    /// result is identical. This is the peer-recovery round trip: it would
    /// fail if `dump_events` skipped lower-tier events or omitted their tier
    /// tags (peer would replay HostPinned events into the device primary).
    #[tokio::test]
    async fn dump_events_round_trips_through_apply_event_routed() {
        let block_size = 4;
        let worker = WorkerWithDpRank::new(7, 0);
        let source = create_indexer(block_size, 1);

        source
            .apply_event_routed(store_event(
                worker.worker_id,
                worker.dp_rank,
                1,
                &[],
                &[11, 12],
                StorageTier::Device,
            ))
            .await
            .unwrap();
        source
            .apply_event_routed(store_event(
                worker.worker_id,
                worker.dp_rank,
                2,
                &[11, 12],
                &[13],
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();
        source
            .apply_event_routed(store_event(
                worker.worker_id,
                worker.dp_rank,
                3,
                &[11, 12, 13],
                &[14],
                StorageTier::Disk,
            ))
            .await
            .unwrap();

        if let Indexer::Single {
            primary,
            lower_tier,
            ..
        } = &source
        {
            let _ = primary.flush().await;
            for inner in lower_tier.all() {
                let _ = inner.dump_events().await.unwrap();
            }
        }

        let dump = source.dump_events().await.unwrap();

        // Sanity: dump must surface events from every tier we fed in.
        assert!(
            dump.iter()
                .any(|e| matches!(e.storage_tier, StorageTier::Device)),
            "dump must contain Device events"
        );
        assert!(
            dump.iter()
                .any(|e| matches!(e.storage_tier, StorageTier::HostPinned)),
            "dump must contain HostPinned events with tier retagged"
        );
        assert!(
            dump.iter()
                .any(|e| matches!(e.storage_tier, StorageTier::Disk)),
            "dump must contain Disk events with tier retagged"
        );

        let replayed = create_indexer(block_size, 1);
        for event in dump {
            replayed.apply_event_routed(event).await.unwrap();
        }
        if let Indexer::Single {
            primary,
            lower_tier,
            ..
        } = &replayed
        {
            let _ = primary.flush().await;
            for inner in lower_tier.all() {
                let _ = inner.dump_events().await.unwrap();
            }
        }

        let sequence = vec![
            LocalBlockHash(11),
            LocalBlockHash(12),
            LocalBlockHash(13),
            LocalBlockHash(14),
        ];
        let tiered = replayed.find_tiered_matches(sequence).await.unwrap();

        assert_eq!(
            tiered.device.overlap_scores.scores.get(&worker).copied(),
            Some(2),
            "device should match 2 blocks after replay"
        );
        assert_eq!(
            tiered
                .lower_tier
                .get(&StorageTier::HostPinned)
                .and_then(|d| d.hits.get(&worker).copied()),
            Some(1),
            "host-pinned should report 1 additional block after replay"
        );
        assert_eq!(
            tiered
                .lower_tier
                .get(&StorageTier::Disk)
                .and_then(|d| d.hits.get(&worker).copied()),
            Some(1),
            "disk should report 1 additional block after replay"
        );
    }

    #[tokio::test]
    async fn clear_reports_partial_failure_after_attempting_every_tier() {
        let indexer = create_indexer(4, 1);
        let worker = WorkerWithDpRank::new(7, 0);
        let (failed_tier, healthy_tier) = match &indexer {
            Indexer::Single { lower_tier, .. } => (
                lower_tier.get_or_create(StorageTier::HostPinned),
                lower_tier.get_or_create(StorageTier::Disk),
            ),
            Indexer::Concurrent { .. } | Indexer::Remote { .. } | Indexer::None => {
                unreachable!("test creates the single indexer")
            }
        };

        indexer
            .apply_event_routed(store_event(
                worker.worker_id,
                worker.dp_rank,
                1,
                &[],
                &[11],
                StorageTier::Disk,
            ))
            .await
            .unwrap();
        let _ = healthy_tier.dump_events().await.unwrap();
        failed_tier.shutdown();

        let error = indexer
            .apply_event_routed(RouterEvent::with_residency_domain(
                worker.worker_id,
                KvCacheEvent {
                    event_id: 2,
                    data: KvCacheEventData::Cleared,
                    dp_rank: worker.dp_rank,
                },
                StorageTier::Device,
                ResidencyDomain::Worker,
            ))
            .await
            .unwrap_err();

        assert!(matches!(error, KvRouterError::IndexerOffline));
        assert!(healthy_tier.dump_events().await.unwrap().is_empty());
    }

    fn policy_indexer(num_threads: usize, policy: IndexerPolicy) -> Indexer {
        create_indexer_with_policy(
            4,
            num_threads,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            &policy,
        )
    }

    #[tokio::test]
    async fn event_driven_policy_ignores_routing_decisions() {
        let indexer = policy_indexer(1, IndexerPolicy::event_driven());
        assert!(!indexer.records_routing_decisions());
        assert!(indexer.supports_kv_transfer_chain_retention());
        let worker = WorkerWithDpRank::new(7, 0);
        indexer
            .record_routing_decision_hashes(
                worker,
                RoutingDecisionHashes::from_local_hashes(vec![LocalBlockHash(11)]),
            )
            .await
            .unwrap();
        flush(&indexer).await;
        let tiered = indexer
            .find_tiered_matches(vec![LocalBlockHash(11)])
            .await
            .unwrap();
        assert!(tiered.device.overlap_scores.scores.is_empty());
    }

    #[tokio::test]
    async fn approximate_primary_records_routing_decisions() {
        for num_threads in [1, 2] {
            let indexer = policy_indexer(
                num_threads,
                IndexerPolicy {
                    primary: PrimaryRetention::ApproximateTtl(Duration::from_secs(60)),
                    side_ttl: None,
                },
            );
            assert!(indexer.records_routing_decisions());
            assert!(!indexer.supports_kv_transfer_chain_retention());
            let worker = WorkerWithDpRank::new(7, 0);
            indexer
                .record_routing_decision_hashes(
                    worker,
                    RoutingDecisionHashes::from_local_hashes(vec![
                        LocalBlockHash(11),
                        LocalBlockHash(12),
                    ]),
                )
                .await
                .unwrap();
            flush(&indexer).await;

            let sequence = vec![LocalBlockHash(11), LocalBlockHash(12), LocalBlockHash(13)];
            let tiered = indexer.find_tiered_matches(sequence.clone()).await.unwrap();
            assert_eq!(
                tiered.device.overlap_scores.scores.get(&worker).copied(),
                Some(2),
                "{num_threads} thread(s): approximate primary should credit the routed prefix"
            );
            let flat = indexer.find_matches(sequence).await.unwrap();
            assert_eq!(flat.scores.get(&worker).copied(), Some(2));
            let counts = indexer.track_resident_blocks().unwrap();
            flush(&indexer).await;
            assert_eq!(
                counts.load().get(worker),
                Some(2),
                "{num_threads} thread(s): routed prefix"
            );

            // The recorded prefix is dumped like any other primary state, so a
            // recovering peer inherits it.
            assert!(!indexer.dump_events().await.unwrap().is_empty());
        }
    }

    #[tokio::test]
    async fn side_indexer_merges_predicted_scores_by_worker_max() {
        for num_threads in [1, 2] {
            let indexer = policy_indexer(
                num_threads,
                IndexerPolicy {
                    primary: PrimaryRetention::EventDriven,
                    side_ttl: Some(Duration::from_secs(60)),
                },
            );
            assert!(indexer.records_routing_decisions());
            let confirmed = WorkerWithDpRank::new(7, 0);
            let predicted = WorkerWithDpRank::new(8, 0);

            // Engine event: worker 7 confirmed holds [11, 12].
            indexer
                .apply_event_routed(store_event(
                    confirmed.worker_id,
                    confirmed.dp_rank,
                    1,
                    &[],
                    &[11, 12],
                    StorageTier::Device,
                ))
                .await
                .unwrap();
            // Routing decisions: worker 8 was just routed [11, 12, 13]; worker 7
            // was routed [11] (shorter than what the engine confirmed).
            indexer
                .record_routing_decision_hashes(
                    predicted,
                    RoutingDecisionHashes::from_local_hashes(vec![
                        LocalBlockHash(11),
                        LocalBlockHash(12),
                        LocalBlockHash(13),
                    ]),
                )
                .await
                .unwrap();
            indexer
                .record_routing_decision_hashes(
                    confirmed,
                    RoutingDecisionHashes::from_local_hashes(vec![LocalBlockHash(11)]),
                )
                .await
                .unwrap();
            flush(&indexer).await;

            let sequence = vec![LocalBlockHash(11), LocalBlockHash(12), LocalBlockHash(13)];
            let tiered = indexer.find_tiered_matches(sequence.clone()).await.unwrap();
            let scores = &tiered.device.overlap_scores.scores;
            assert_eq!(
                scores.get(&predicted).copied(),
                Some(3),
                "{num_threads} thread(s)"
            );
            assert_eq!(
                scores.get(&confirmed).copied(),
                Some(2),
                "{num_threads} thread(s): primary wins when it saw the longer prefix"
            );
            // Side scores never seed lower tiers and are never dumped.
            assert!(tiered.lower_tier.values().all(|tier| tier.hits.is_empty()));
            let dumped = indexer.dump_events().await.unwrap();
            assert!(
                dumped
                    .iter()
                    .all(|event| event.worker_id == confirmed.worker_id)
            );

            indexer.remove_worker(predicted.worker_id).await;
            flush(&indexer).await;
            let tiered = indexer.find_tiered_matches(sequence).await.unwrap();
            assert!(!tiered.device.overlap_scores.scores.contains_key(&predicted));
        }
    }

    #[tokio::test]
    async fn remote_primary_merges_local_side_scores() {
        struct TestRemote(Indexer);

        #[async_trait]
        impl RemotePrimary for TestRemote {
            async fn find_matches_by_tier(
                &self,
                hashes: Vec<LocalBlockHash>,
                _device_only: bool,
            ) -> Result<TieredMatchDetails> {
                Ok(self.0.find_tiered_matches(hashes).await?)
            }

            async fn record_routing_decision(
                &self,
                _worker: WorkerWithDpRank,
                _hashes: RoutingDecisionHashes,
            ) -> Result<()> {
                anyhow::bail!("event-driven remote primary must not receive routing decisions")
            }

            fn use_kv_events(&self) -> bool {
                true
            }
        }

        let served_indexer = create_indexer(4, 1);
        let confirmed = WorkerWithDpRank::new(7, 0);
        served_indexer
            .apply_event_routed(store_event(7, 0, 1, &[], &[11, 12], StorageTier::Device))
            .await
            .unwrap();
        served_indexer
            .apply_event_routed(store_event(
                7,
                0,
                2,
                &[11, 12],
                &[13],
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();
        flush(&served_indexer).await;
        if let Indexer::Single { lower_tier, .. } = &served_indexer {
            for inner in lower_tier.all() {
                let _ = inner.dump_events().await.unwrap();
            }
        }
        let indexer = Indexer::Remote {
            primary: Arc::new(TestRemote(served_indexer)),
            approx: Some(SideIndexer::new(
                Duration::from_secs(60),
                4,
                1,
                Arc::new(KvIndexerMetrics::new_unregistered()),
                CancellationToken::new(),
            )),
            primary_records_routing_decisions: false,
        };
        assert!(indexer.records_routing_decisions());
        assert!(!indexer.supports_kv_transfer_chain_retention());

        // Local events are dropped: the remote service owns the primary.
        indexer
            .apply_event_routed(store_event(
                9,
                0,
                1,
                &[],
                &[11, 12, 13],
                StorageTier::Device,
            ))
            .await
            .unwrap();
        assert!(indexer.dump_events().await.unwrap().is_empty());

        // A routing decision lands in the local side indexer only.
        let predicted = WorkerWithDpRank::new(8, 0);
        indexer
            .record_routing_decision_hashes(
                predicted,
                RoutingDecisionHashes::from_local_hashes(vec![LocalBlockHash(11)]),
            )
            .await
            .unwrap();
        flush(&indexer).await;

        let sequence = vec![LocalBlockHash(11), LocalBlockHash(12), LocalBlockHash(13)];
        let tiered = indexer.find_tiered_matches(sequence.clone()).await.unwrap();
        let scores = &tiered.device.overlap_scores.scores;
        assert_eq!(
            scores.get(&confirmed).copied(),
            Some(2),
            "remote device match"
        );
        assert_eq!(scores.get(&predicted).copied(), Some(1), "local side match");
        assert!(!scores.contains_key(&WorkerWithDpRank::new(9, 0)));
        assert_eq!(
            tiered
                .lower_tier
                .get(&StorageTier::HostPinned)
                .and_then(|d| d.hits.get(&confirmed).copied()),
            Some(1),
            "remote lower tiers are carried through"
        );
        let flat = indexer.find_matches(sequence).await.unwrap();
        assert_eq!(flat.scores.get(&confirmed).copied(), Some(2));
        assert_eq!(flat.scores.get(&predicted).copied(), Some(1));
    }

    #[test]
    fn indexer_policy_mirrors_frontend_resolution() {
        let event_driven = IndexerConfig::default();
        assert_eq!(
            IndexerPolicy::from_config(&event_driven).unwrap(),
            IndexerPolicy::event_driven()
        );

        let side = IndexerConfig {
            predicted_ttl_secs: Some(2.5),
            ..Default::default()
        };
        assert_eq!(
            IndexerPolicy::from_config(&side).unwrap().side_ttl,
            Some(Duration::from_secs_f64(2.5))
        );

        let approximate = IndexerConfig {
            use_kv_events: false,
            ttl_secs: 30.0,
            ..Default::default()
        };
        assert_eq!(
            IndexerPolicy::from_config(&approximate).unwrap(),
            IndexerPolicy {
                primary: PrimaryRetention::ApproximateTtl(Duration::from_secs(30)),
                side_ttl: None,
            }
        );

        let lru_without_events = IndexerConfig {
            use_kv_events: false,
            approximate_cache_policy: ApproximateCachePolicyKind::Lru,
            ..Default::default()
        };
        assert!(matches!(
            IndexerPolicy::from_config(&lru_without_events)
                .unwrap()
                .primary,
            PrimaryRetention::ApproximateTtl(_)
        ));

        let lru_with_events = IndexerConfig {
            approximate_cache_policy: ApproximateCachePolicyKind::Lru,
            ..Default::default()
        };
        assert!(IndexerPolicy::from_config(&lru_with_events).is_err());

        let side_without_events = IndexerConfig {
            use_kv_events: false,
            predicted_ttl_secs: Some(1.0),
            ..Default::default()
        };
        assert!(IndexerPolicy::from_config(&side_without_events).is_err());
    }

    #[cfg(feature = "export")]
    #[tokio::test]
    async fn acknowledged_clear_records_primary_event_for_both_indexers() {
        for num_threads in [1, 2] {
            let metrics = Arc::new(KvIndexerMetrics::new_unregistered());
            let indexer = create_indexer_with_metrics(4, num_threads, metrics.clone());
            indexer
                .apply_event_routed(RouterEvent::with_residency_domain(
                    7,
                    KvCacheEvent {
                        event_id: 1,
                        data: KvCacheEventData::Cleared,
                        dp_rank: 0,
                    },
                    StorageTier::Device,
                    ResidencyDomain::Worker,
                ))
                .await
                .unwrap();

            assert_eq!(
                metrics
                    .kv_cache_events_applied
                    .get_metric_with_label_values(&[METRIC_EVENT_CLEARED, METRIC_STATUS_OK])
                    .unwrap()
                    .get(),
                1,
                "clear metric mismatch for {num_threads} indexer thread(s)"
            );
        }
    }

    async fn wait_until(mut done: impl FnMut() -> bool) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while !done() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("condition not reached");
    }

    #[tokio::test]
    async fn resident_block_counts_track_each_rank() {
        use crate::prelude::compute_seq_hash_for_block;
        use crate::testing::{make_clear_event_with_dp_rank, make_store_event_with_dp_rank};

        for num_threads in [1, 4] {
            let indexer = create_indexer(16, num_threads);
            // Stored before tracking starts, so the rank is backfilled.
            indexer
                .apply_event(make_store_event_with_dp_rank(1, &[1, 2, 3], 0))
                .await;
            flush(&indexer).await;
            let counts = indexer.track_resident_blocks().unwrap();
            let held =
                |worker_id, dp_rank| counts.load().get(WorkerWithDpRank::new(worker_id, dp_rank));
            for event in [
                // A repeated store must not count its blocks twice.
                make_store_event_with_dp_rank(1, &[1, 2, 3], 0),
                make_store_event_with_dp_rank(1, &[1, 2], 1),
                make_store_event_with_dp_rank(2, &[1], 0),
            ] {
                indexer.apply_event(event).await;
            }
            let chain = [LocalBlockHash(1), LocalBlockHash(2), LocalBlockHash(3)];
            let tail = ExternalSequenceBlockHash(compute_seq_hash_for_block(&chain)[2]);
            indexer
                .apply_event(crate::testing::remove_event(1, 1, 0, vec![tail]))
                .await;
            flush(&indexer).await;
            assert_eq!(
                [held(1, 0), held(1, 1), held(2, 0), held(3, 0)],
                [Some(2), Some(2), Some(1), None],
                "{num_threads} indexer thread(s)"
            );

            // A cleared rank stays known and empty; a removed rank is gone. The clear takes the
            // path the frontend admits live engine events through.
            indexer
                .try_apply_event(make_clear_event_with_dp_rank(2, 0))
                .await
                .unwrap();
            indexer.remove_worker_dp_rank(1, 1).await;
            flush(&indexer).await;
            assert_eq!(
                [held(2, 0), held(1, 1)],
                [Some(0), None],
                "{num_threads} indexer thread(s)"
            );
            // Clones of the indexer share one set of counters.
            assert_eq!(
                indexer
                    .clone()
                    .track_resident_blocks()
                    .unwrap()
                    .load()
                    .get(WorkerWithDpRank::new(1, 0)),
                Some(2)
            );
            indexer.remove_worker(1).await;
            flush(&indexer).await;
            assert_eq!(held(1, 0), None, "{num_threads} indexer thread(s)");
        }
    }

    #[tokio::test]
    async fn resident_block_counts_withdraw_when_the_primary_stops() {
        for num_threads in [1, 4] {
            let indexer = create_indexer(16, num_threads);
            let counts = indexer.track_resident_blocks().unwrap();
            indexer
                .apply_event(crate::testing::make_store_event_with_dp_rank(1, &[1, 2], 0))
                .await;
            let worker = WorkerWithDpRank::new(1, 0);
            flush(&indexer).await;
            assert_eq!(counts.load().get(worker), Some(2));
            match &indexer {
                Indexer::Single { primary, .. } => primary.shutdown(),
                Indexer::Concurrent { primary, .. } => primary.shutdown(),
                Indexer::Remote { .. } | Indexer::None => unreachable!(),
            }
            // A stopped primary's ranks read None, not counts nothing updates anymore.
            wait_until(|| counts.load().get(worker).is_none()).await;
        }
    }
}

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
            lower_tier: LowerTierIndexers::new(num_threads, block_size),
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
            lower_tier: LowerTierIndexers::new(1, block_size),
            approx,
            primary_records_routing_decisions,
            session_updates: None,
        }
    }
}

#[cfg(test)]
mod session_tests {
    use super::test_util::store_event;
    use super::*;
    use crate::prelude::{KvCacheEvent, KvCacheRemoveData, StorageTier};
    use crate::{SessionPrefixIndexer, SessionResidencyOwner};

    fn make_session_test_indexer() -> (Indexer, Arc<SessionPrefixIndexer>) {
        let session_prefix_index = Arc::new(SessionPrefixIndexer::new());
        let primary = KvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
        );
        let lower_tier = LowerTierIndexers::new(1, 4);
        let indexer = Indexer::Single {
            primary: primary.clone(),
            lower_tier: lower_tier.clone(),
            approx: None,
            primary_records_routing_decisions: false,
            session_updates: Some(SessionUpdateSender::for_legacy(
                Arc::clone(&session_prefix_index),
                primary,
                lower_tier,
            )),
        };
        (indexer, session_prefix_index)
    }

    fn make_concurrent_session_test_indexer() -> (Indexer, Arc<SessionPrefixIndexer>) {
        let session_prefix_index = Arc::new(SessionPrefixIndexer::new());
        let primary = Arc::new(ThreadPoolIndexer::new(
            ConcurrentRadixTreeCompressed::new(),
            2,
            4,
        ));
        let lower_tier = LowerTierIndexers::new(2, 4);
        let indexer = Indexer::Concurrent {
            primary: Arc::clone(&primary),
            lower_tier: lower_tier.clone(),
            approx: None,
            primary_records_routing_decisions: false,
            session_updates: Some(SessionUpdateSender::for_concurrent(
                Arc::clone(&session_prefix_index),
                primary,
                lower_tier,
            )),
        };
        (indexer, session_prefix_index)
    }

    fn session_update_sender(indexer: &Indexer) -> SessionUpdateSender {
        match indexer {
            Indexer::Single {
                session_updates: Some(sender),
                ..
            }
            | Indexer::Concurrent {
                session_updates: Some(sender),
                ..
            } => sender.clone(),
            _ => panic!("session updates are not configured"),
        }
    }

    pub fn remove_event(
        worker_id: u64,
        dp_rank: u32,
        event_id: u64,
        block_hashes: Vec<ExternalSequenceBlockHash>,
    ) -> RouterEvent {
        RouterEvent::new(
            worker_id,
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Removed(KvCacheRemoveData { block_hashes }),
                dp_rank,
            },
        )
    }

    pub fn clear_event(worker_id: u64, dp_rank: u32, event_id: u64) -> RouterEvent {
        RouterEvent::new(
            worker_id,
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Cleared,
                dp_rank,
            },
        )
    }

    #[tokio::test]
    async fn only_attributed_stored_events_update_session_lineage() {
        let (indexer, session_prefix_index) = make_session_test_indexer();

        indexer
            .try_apply_event(
                store_event(7, 0, 1, &[], &[41], StorageTier::Device).with_session_id("session-1"),
            )
            .await
            .unwrap();
        indexer
            .try_apply_event(store_event(7, 0, 2, &[], &[51], StorageTier::HostPinned))
            .await
            .unwrap();
        indexer.flush_session_updates().await.unwrap();

        assert_eq!(
            session_prefix_index
                .get_session_block_lineage("session-1", WorkerWithDpRank::new(7, 0), None)
                .unwrap(),
            vec![vec![ExternalSequenceBlockHash(41)]]
        );
        assert_eq!(session_prefix_index.session_count(), 1);
        assert_eq!(session_prefix_index.node_count(), 1);
        assert!(
            session_prefix_index
                .get_node_from_hash(ExternalSequenceBlockHash(51))
                .is_none()
        );
    }

    #[tokio::test]
    async fn physical_events_update_worker_local_session_frontiers_in_order() {
        let (indexer, session_prefix_index) = make_session_test_indexer();
        let first_worker = WorkerWithDpRank::new(7, 0);
        let second_worker = WorkerWithDpRank::new(8, 0);
        let first_store = store_event(7, 0, 1, &[], &[41, 42, 43], StorageTier::Device)
            .with_session_id("session-1");
        let block_hashes = match &first_store.event.data {
            KvCacheEventData::Stored(stored) => stored
                .blocks
                .iter()
                .map(|block| block.block_hash)
                .collect::<Vec<_>>(),
            _ => unreachable!(),
        };
        let second_store = store_event(8, 0, 1, &[], &[41, 42, 43], StorageTier::Device)
            .with_session_id("session-1");

        indexer.try_apply_event(first_store).await.unwrap();
        indexer.try_apply_event(second_store).await.unwrap();
        indexer
            .try_apply_event(remove_event(7, 0, 2, block_hashes[1..].to_vec()))
            .await
            .unwrap();
        indexer.flush_session_updates().await.unwrap();

        assert_eq!(
            session_prefix_index
                .get_session_block_lineage("session-1", first_worker, None)
                .unwrap(),
            vec![vec![block_hashes[0]]]
        );
        assert_eq!(
            session_prefix_index
                .get_session_block_lineage("session-1", second_worker, None)
                .unwrap(),
            vec![block_hashes.clone()]
        );

        indexer.try_apply_event(clear_event(8, 0, 2)).await.unwrap();
        indexer.flush_session_updates().await.unwrap();
        assert!(
            session_prefix_index
                .get_session_block_lineage("session-1", second_worker, None)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            session_prefix_index.node_count(),
            3,
            "physical removal preserves logical topology"
        );
    }

    #[tokio::test]
    async fn lower_tier_events_track_session_residency_per_tier() {
        for (indexer, session_prefix_index) in [
            make_session_test_indexer(),
            make_concurrent_session_test_indexer(),
        ] {
            let worker = WorkerWithDpRank::new(7, 0);
            let device_store = store_event(7, 0, 1, &[], &[41, 42, 43], StorageTier::Device)
                .with_session_id("session-1");
            let block_hashes = match &device_store.event.data {
                KvCacheEventData::Stored(stored) => stored
                    .blocks
                    .iter()
                    .map(|block| block.block_hash)
                    .collect::<Vec<_>>(),
                _ => unreachable!(),
            };
            let lineage = |tier| {
                session_prefix_index
                    .get_session_block_lineage_in_tier(
                        "session-1",
                        SessionResidencyOwner::Worker(worker),
                        tier,
                        None,
                    )
                    .unwrap()
            };

            // The engine offloads two blocks without naming the session, then evicts the
            // device copies of the last two.
            indexer.try_apply_event(device_store).await.unwrap();
            indexer
                .try_apply_event(store_event(
                    7,
                    0,
                    2,
                    &[],
                    &[41, 42],
                    StorageTier::HostPinned,
                ))
                .await
                .unwrap();
            indexer
                .try_apply_event(remove_event(7, 0, 3, block_hashes[1..].to_vec()))
                .await
                .unwrap();
            indexer.flush_session_updates().await.unwrap();
            assert_eq!(lineage(StorageTier::Device), vec![vec![block_hashes[0]]]);
            assert_eq!(
                lineage(StorageTier::HostPinned),
                vec![block_hashes[..2].to_vec()]
            );

            let host_remove = RouterEvent::with_storage_tier(
                7,
                KvCacheEvent {
                    event_id: 4,
                    data: KvCacheEventData::Removed(KvCacheRemoveData {
                        block_hashes: vec![block_hashes[1]],
                    }),
                    dp_rank: 0,
                },
                StorageTier::HostPinned,
            );
            indexer.try_apply_event(host_remove).await.unwrap();
            indexer.flush_session_updates().await.unwrap();
            assert_eq!(
                lineage(StorageTier::HostPinned),
                vec![vec![block_hashes[0]]]
            );
            assert_eq!(lineage(StorageTier::Device), vec![vec![block_hashes[0]]]);
        }
    }

    #[tokio::test]
    async fn device_load_back_restores_session_device_residency() {
        for (indexer, session_prefix_index) in [
            make_session_test_indexer(),
            make_concurrent_session_test_indexer(),
        ] {
            let worker = WorkerWithDpRank::new(7, 0);
            let device_store = store_event(7, 0, 1, &[], &[41, 42, 43], StorageTier::Device)
                .with_session_id("session-1");
            let block_hashes = match &device_store.event.data {
                KvCacheEventData::Stored(stored) => stored
                    .blocks
                    .iter()
                    .map(|block| block.block_hash)
                    .collect::<Vec<_>>(),
                _ => unreachable!(),
            };
            let lineage = |tier| {
                session_prefix_index
                    .get_session_block_lineage_in_tier(
                        "session-1",
                        SessionResidencyOwner::Worker(worker),
                        tier,
                        None,
                    )
                    .unwrap()
            };

            // Write-through to host, full device eviction, then the engine loads two
            // blocks back without naming the session.
            indexer.try_apply_event(device_store).await.unwrap();
            indexer
                .try_apply_event(store_event(
                    7,
                    0,
                    2,
                    &[],
                    &[41, 42, 43],
                    StorageTier::HostPinned,
                ))
                .await
                .unwrap();
            indexer
                .try_apply_event(remove_event(7, 0, 3, block_hashes.clone()))
                .await
                .unwrap();
            indexer.flush_session_updates().await.unwrap();
            assert!(lineage(StorageTier::Device).is_empty());

            indexer
                .try_apply_event(store_event(7, 0, 4, &[], &[41, 42], StorageTier::Device))
                .await
                .unwrap();
            indexer.flush_session_updates().await.unwrap();
            assert_eq!(
                lineage(StorageTier::Device),
                vec![block_hashes[..2].to_vec()]
            );
            assert_eq!(lineage(StorageTier::HostPinned), vec![block_hashes.clone()]);
        }
    }

    #[tokio::test]
    async fn route_match_is_ordered_after_pending_remove_and_store() {
        let (indexer, session_prefix_index) = make_session_test_indexer();
        let worker = WorkerWithDpRank::new(7, 0);
        let initial_store =
            store_event(7, 0, 1, &[], &[41], StorageTier::Device).with_session_id("session-old");
        let block_hash = match &initial_store.event.data {
            KvCacheEventData::Stored(stored) => stored.blocks[0].block_hash,
            _ => unreachable!(),
        };

        indexer.try_apply_event(initial_store).await.unwrap();
        indexer.flush_session_updates().await.unwrap();

        indexer
            .try_apply_event(remove_event(7, 0, 2, vec![block_hash]))
            .await
            .unwrap();
        indexer
            .try_apply_event(
                store_event(7, 0, 3, &[], &[41], StorageTier::Device).with_session_id("session-a"),
            )
            .await
            .unwrap();
        let residency_version = indexer.session_residency_version(worker).unwrap();
        indexer
            .enqueue_session_match("session-b", worker, block_hash, residency_version)
            .unwrap();
        indexer.flush_session_updates().await.unwrap();

        for session in ["session-a", "session-b"] {
            assert_eq!(
                session_prefix_index
                    .get_session_block_lineage(session, worker, None)
                    .unwrap(),
                vec![vec![block_hash]]
            );
        }
    }

    #[tokio::test]
    async fn stale_route_match_does_not_undo_removal() {
        let (indexer, session_prefix_index) = make_session_test_indexer();
        let worker = WorkerWithDpRank::new(7, 0);
        let store =
            store_event(7, 0, 1, &[], &[41], StorageTier::Device).with_session_id("session-b");
        let block_hash = match &store.event.data {
            KvCacheEventData::Stored(stored) => stored.blocks[0].block_hash,
            _ => unreachable!(),
        };

        indexer.try_apply_event(store).await.unwrap();
        indexer.flush_session_updates().await.unwrap();
        indexer
            .try_apply_event(remove_event(7, 0, 2, vec![block_hash]))
            .await
            .unwrap();
        // The physical removal is queued, but its ordered session mutation has
        // not run yet. A match observed in this window must still be invalidated.
        let stale_version = indexer.session_residency_version(worker).unwrap();
        indexer
            .enqueue_session_match("session-b", worker, block_hash, stale_version)
            .unwrap();
        indexer.flush_session_updates().await.unwrap();

        assert!(
            session_prefix_index
                .get_session_block_lineage("session-b", worker, None)
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn rank_reset_waits_for_session_frontier_clear() {
        let (indexer, session_prefix_index) = make_session_test_indexer();
        let reset_rank = WorkerWithDpRank::new(7, 0);
        let retained_rank = WorkerWithDpRank::new(7, 1);
        let block_hash = ExternalSequenceBlockHash(41);

        for rank in [reset_rank, retained_rank] {
            indexer
                .try_apply_event(
                    store_event(
                        rank.worker_id,
                        rank.dp_rank,
                        1,
                        &[],
                        &[block_hash.0],
                        StorageTier::Device,
                    )
                    .with_session_id("session-1"),
                )
                .await
                .unwrap();
        }
        indexer.flush_session_updates().await.unwrap();

        indexer
            .reset_worker_dp_rank_and_wait(reset_rank.worker_id, reset_rank.dp_rank)
            .await
            .unwrap();

        assert!(
            session_prefix_index
                .get_session_block_lineage("session-1", reset_rank, None)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            session_prefix_index
                .get_session_block_lineage("session-1", retained_rank, None)
                .unwrap(),
            vec![vec![block_hash]]
        );
    }

    #[tokio::test]
    async fn worker_removal_clears_frontiers_and_invalidates_stale_matches() {
        let (indexer, session_prefix_index) = make_session_test_indexer();
        let removed_rank = WorkerWithDpRank::new(7, 0);
        let retained_rank = WorkerWithDpRank::new(7, 1);
        let other_worker = WorkerWithDpRank::new(8, 0);
        let block_hash = ExternalSequenceBlockHash(41);

        for worker in [removed_rank, retained_rank, other_worker] {
            indexer
                .try_apply_event(
                    store_event(
                        worker.worker_id,
                        worker.dp_rank,
                        1,
                        &[],
                        &[block_hash.0],
                        StorageTier::Device,
                    )
                    .with_session_id("session-1"),
                )
                .await
                .unwrap();
        }
        indexer.flush_session_updates().await.unwrap();

        indexer
            .remove_worker_dp_rank(removed_rank.worker_id, removed_rank.dp_rank)
            .await;
        assert!(
            session_prefix_index
                .get_session_block_lineage("session-1", removed_rank, None)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            session_prefix_index
                .get_session_block_lineage("session-1", retained_rank, None)
                .unwrap(),
            vec![vec![block_hash]]
        );

        indexer.remove_worker(retained_rank.worker_id).await;
        assert!(
            session_prefix_index
                .get_session_block_lineage("session-1", retained_rank, None)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            session_prefix_index
                .get_session_block_lineage("session-1", other_worker, None)
                .unwrap(),
            vec![vec![block_hash]]
        );

        let dead_worker = WorkerWithDpRank::new(9, 2);
        let stale_version = indexer.session_residency_version(dead_worker).unwrap();
        indexer
            .enqueue_session_match("queued", dead_worker, block_hash, stale_version)
            .unwrap();
        indexer.remove_worker(dead_worker.worker_id).await;
        assert!(
            session_prefix_index
                .get_session_block_lineage("queued", dead_worker, None)
                .unwrap()
                .is_empty()
        );

        indexer
            .enqueue_session_match("delayed", dead_worker, block_hash, stale_version)
            .unwrap();
        indexer.flush_session_updates().await.unwrap();
        assert!(
            session_prefix_index
                .get_session_block_lineage("delayed", dead_worker, None)
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn worker_removal_invalidates_delayed_store_mutations() {
        for (indexer, session_prefix_index) in [
            make_session_test_indexer(),
            make_concurrent_session_test_indexer(),
        ] {
            let worker = WorkerWithDpRank::new(7, 0);
            let sender = session_update_sender(&indexer);
            let tagged_store =
                store_event(7, 0, 1, &[], &[41], StorageTier::Device).with_session_id("session-1");
            let inherited_store = store_event(7, 0, 2, &[], &[41], StorageTier::HostPinned);
            let delayed_stored = sender.mutation_from_event(&tagged_store, true).unwrap();
            let delayed_inherited = sender.mutation_from_event(&inherited_store, false).unwrap();

            indexer.remove_worker(worker.worker_id).await;
            sender.enqueue(delayed_stored).unwrap();
            sender.enqueue(delayed_inherited).unwrap();
            sender.flush().await.unwrap();

            assert!(
                session_prefix_index
                    .get_session_residency("session-1")
                    .is_empty()
            );
        }
    }

    #[tokio::test]
    async fn stores_ingested_after_a_clear_survive_the_clear() {
        for (indexer, session_prefix_index) in [
            make_session_test_indexer(),
            make_concurrent_session_test_indexer(),
        ] {
            let worker = WorkerWithDpRank::new(7, 0);
            indexer
                .try_apply_event(
                    store_event(7, 0, 1, &[], &[11], StorageTier::Device)
                        .with_session_id("session-1"),
                )
                .await
                .unwrap();

            // The engine clears its cache and stores new blocks before the session
            // consumer has applied the clear.
            indexer.try_apply_event(clear_event(7, 0, 2)).await.unwrap();
            let device_store = store_event(7, 0, 3, &[], &[41, 42], StorageTier::Device)
                .with_session_id("session-1");
            let block_hashes = match &device_store.event.data {
                KvCacheEventData::Stored(stored) => stored
                    .blocks
                    .iter()
                    .map(|block| block.block_hash)
                    .collect::<Vec<_>>(),
                _ => unreachable!(),
            };
            indexer.try_apply_event(device_store).await.unwrap();
            indexer
                .try_apply_event(store_event(
                    7,
                    0,
                    4,
                    &[],
                    &[41, 42],
                    StorageTier::HostPinned,
                ))
                .await
                .unwrap();
            indexer.flush_session_updates().await.unwrap();

            let lineage = |tier| {
                session_prefix_index
                    .get_session_block_lineage_in_tier(
                        "session-1",
                        SessionResidencyOwner::Worker(worker),
                        tier,
                        None,
                    )
                    .unwrap()
            };
            assert_eq!(lineage(StorageTier::Device), vec![block_hashes.clone()]);
            assert_eq!(lineage(StorageTier::HostPinned), vec![block_hashes.clone()]);
        }
    }

    #[tokio::test]
    async fn lower_tier_session_updates_follow_the_lower_tier_physical_apply() {
        let (indexer, session_prefix_index) = make_concurrent_session_test_indexer();
        let worker = WorkerWithDpRank::new(7, 0);

        // Fill the host lane with work the session consumer would otherwise outrun.
        for event_id in 1..=2000u64 {
            let local_hashes: Vec<u64> = (1..=32).map(|i| 100_000 + event_id * 64 + i).collect();
            indexer
                .try_apply_event(store_event(
                    7,
                    0,
                    event_id,
                    &[],
                    &local_hashes,
                    StorageTier::HostPinned,
                ))
                .await
                .unwrap();
        }
        indexer
            .try_apply_event(
                store_event(7, 0, 2001, &[], &[41], StorageTier::Device)
                    .with_session_id("session-1"),
            )
            .await
            .unwrap();
        indexer
            .try_apply_event(store_event(7, 0, 2002, &[], &[41], StorageTier::HostPinned))
            .await
            .unwrap();
        indexer.flush_session_updates().await.unwrap();

        assert_eq!(
            session_prefix_index
                .get_session_block_lineage_in_tier(
                    "session-1",
                    SessionResidencyOwner::Worker(worker),
                    StorageTier::HostPinned,
                    None
                )
                .unwrap()
                .len(),
            1
        );
        let Indexer::Concurrent { lower_tier, .. } = &indexer else {
            unreachable!()
        };
        let host = lower_tier
            .get(StorageTier::HostPinned)
            .expect("host tier allocated");
        assert_eq!(
            host.backend()
                .root_workers(LocalBlockHash(41), &ResidencyProjection::default()),
            vec![worker],
            "host residency was reported before the host index applied the store"
        );
    }
}
