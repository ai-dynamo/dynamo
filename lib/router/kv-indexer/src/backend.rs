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
use crate::config::{ApproximateCachePolicyKind, IndexerConfig, PredictedGateMode};
use crate::prelude::{
    DpRank, ExternalSequenceBlockHash, KvCacheEventData, LocalBlockHash, OverlapScores,
    ResidencyProjection, ResidencyRoutingSnapshot, RouterEvent, WorkerId, WorkerWithDpRank,
};
use crate::pruning::PruneConfig;
use crate::side_gate::SideGate;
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

/// The rank an event comes from.
fn event_rank(event: &RouterEvent) -> WorkerWithDpRank {
    WorkerWithDpRank::new(event.worker_id, event.event.dp_rank)
}

/// The rank whose device cache `event` clears, if it is a clear that resets the device tier.
fn clear_target(event: &RouterEvent) -> Option<WorkerWithDpRank> {
    (matches!(event.event.data, KvCacheEventData::Cleared)
        && event.targets_primary().unwrap_or(false))
    .then(|| event_rank(event))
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
    /// Event check on the side indexer's predictions (`router_predicted_gate`).
    pub side_gate: Option<PredictedGateMode>,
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
            side_gate: None,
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
        if config.predicted_gate.is_some() && config.predicted_ttl_secs.is_none() {
            anyhow::bail!("router_predicted_gate requires router_predicted_ttl_secs");
        }
        if config.use_kv_events {
            return Ok(Self {
                primary: PrimaryRetention::EventDriven,
                side_ttl: config.predicted_ttl_secs.map(Duration::from_secs_f64),
                side_gate: config.predicted_gate,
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
            side_gate: None,
        })
    }
}

/// Predict-on-route side indexer: a short-TTL approximate index that routing
/// decisions populate so a worker gets cache credit for a prompt before the
/// engine's first KV event for it arrives. Always local, never dumped or
/// replayed, and never used to seed lower-tier lookups. With a
/// [`PredictedGateMode`] (`router_predicted_gate`) the KV events check its
/// predictions in every lookup; see `side_gate.rs`.
#[derive(Clone)]
pub struct SideIndexer {
    index: SideIndex,
    gate: Option<Arc<SideGate>>,
}

/// The index behind a [`SideIndexer`].
#[derive(Clone)]
pub enum SideIndex {
    KvIndexer(KvIndexer),
    Concurrent(Arc<ThreadPoolIndexer<ConcurrentRadixTreeCompressed>>),
}

impl From<SideIndex> for SideIndexer {
    fn from(index: SideIndex) -> Self {
        Self { index, gate: None }
    }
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
            return SideIndex::Concurrent(Arc::new(
                ThreadPoolIndexer::new_with_metrics_and_pruning(
                    ConcurrentRadixTreeCompressed::new(),
                    num_threads,
                    block_size,
                    Some(metrics),
                    prune_config,
                ),
            ))
            .into();
        }
        SideIndex::KvIndexer(KvIndexer::new_with_pruning(
            cancel,
            block_size,
            metrics,
            prune_config,
        ))
        .into()
    }

    /// Check this index's predictions against the KV events in every lookup; `None` merges
    /// them unchecked, as before the gate existed.
    pub fn with_predicted_gate(mut self, mode: Option<PredictedGateMode>) -> Self {
        self.gate = mode.map(|mode| Arc::new(SideGate::new(mode)));
        self
    }

    /// [`Self::with_predicted_gate`] with its event lag and health window.
    #[cfg(test)]
    pub(crate) fn with_predicted_gate_timing(
        mut self,
        mode: PredictedGateMode,
        lag: Duration,
        health: Duration,
    ) -> Self {
        self.gate = Some(Arc::new(SideGate::with_timing(mode, lag, health)));
        self
    }

    /// The index behind this side indexer.
    pub fn index(&self) -> &SideIndex {
        &self.index
    }

    /// The event check on this index's predictions, if any.
    pub(crate) fn gate(&self) -> Option<&SideGate> {
        self.gate.as_deref()
    }

    /// How long a recorded routing decision stays in this index.
    pub fn ttl(&self) -> Option<Duration> {
        match &self.index {
            SideIndex::KvIndexer(indexer) => indexer.approximate_ttl(),
            SideIndex::Concurrent(indexer) => indexer.approximate_ttl(),
        }
    }

    pub(super) async fn find_matches_input(
        &self,
        sequence: HashInput<'_>,
    ) -> Result<OverlapScores, KvRouterError> {
        match &self.index {
            SideIndex::KvIndexer(indexer) => {
                indexer
                    .find_matches(sequence.into_owned_at_boundary())
                    .await
            }
            SideIndex::Concurrent(indexer) => {
                Ok(indexer.backend().find_matches(sequence.as_slice(), false))
            }
        }
    }

    pub(super) async fn record_routing_decision(
        &self,
        worker: WorkerWithDpRank,
        hashes: RoutingDecisionHashes,
    ) -> Result<(), KvRouterError> {
        if let Some(gate) = &self.gate {
            gate.note_route(worker, &hashes.local_hashes);
        }
        match &self.index {
            SideIndex::KvIndexer(indexer) => {
                indexer
                    .process_routing_decision_with_hashes(
                        worker,
                        hashes.local_hashes,
                        hashes.sequence_hashes,
                    )
                    .await
            }
            SideIndex::Concurrent(indexer) => {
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
        match &self.index {
            SideIndex::KvIndexer(indexer) => {
                indexer
                    .reset_worker_dp_rank_and_wait(worker_id, dp_rank)
                    .await
            }
            SideIndex::Concurrent(indexer) => {
                indexer
                    .reset_worker_dp_rank_and_wait(worker_id, dp_rank)
                    .await
            }
        }
    }

    /// Remove every rank of a worker. The thread-pool index has applied the
    /// removal when this returns; the single-threaded one has with `wait`.
    /// The gate forgets the worker once every index has dropped it
    /// ([`Indexer::remove_worker`]).
    async fn remove_worker(&self, worker_id: WorkerId, wait: bool) {
        match &self.index {
            SideIndex::KvIndexer(indexer) => remove_queued_worker(indexer, worker_id, wait).await,
            SideIndex::Concurrent(indexer) => indexer.remove_worker(worker_id).await,
        }
    }

    /// [`Self::remove_worker`] for one rank of a worker.
    async fn remove_worker_dp_rank(&self, worker: WorkerWithDpRank, wait: bool) {
        match &self.index {
            SideIndex::KvIndexer(indexer) => remove_queued_rank(indexer, worker, wait).await,
            SideIndex::Concurrent(indexer) => {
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
        self.note_kv_event_arrival(&event);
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
        let clear = clear_target(&event);
        match self {
            Indexer::Single { primary, .. } => primary.apply_event(event).await,
            Indexer::Concurrent { primary, .. } => primary.apply_event(event).await,
            Indexer::Remote { .. } | Indexer::None => {
                tracing::trace!("Dropping KV event: no local primary indexer");
            }
        }
        if let Some(worker) = clear
            && let Err(error) = self.clear_predictions(worker).await
        {
            tracing::warn!(%error, "Failed to clear a reset rank's predictions");
        }
    }

    /// Note that a KV event of `event`'s worker arrived, for the predict-on-route gate's health
    /// check. The indexer's event methods note every event they are given; a caller that applies
    /// events to the indexes past them, as a benchmark does, notes them here.
    pub fn note_kv_event_arrival(&self, event: &RouterEvent) {
        if let Some(gate) = self.approx().and_then(SideIndexer::gate) {
            gate.note_events(event_rank(event));
        }
    }

    /// Drop the side indexer's predictions for a rank whose device cache was cleared: they name
    /// blocks the rank no longer holds.
    async fn clear_predictions(&self, worker: WorkerWithDpRank) -> Result<(), KvRouterError> {
        match self.approx() {
            Some(side) if !matches!(self, Self::Remote { .. }) => {
                side.reset_worker_dp_rank_and_wait(worker.worker_id, worker.dp_rank)
                    .await
            }
            _ => Ok(()),
        }
    }

    /// Apply an event, routing to the device-tier primary when
    /// `event.storage_tier.is_gpu()` and to the appropriate lower-tier
    /// indexer otherwise. `Cleared` events fan out to their applicable physical
    /// indexes according to the event's reset scope. Failures are logged and
    /// the first one is returned after every tier was attempted.
    pub async fn apply_event_routed(&self, mut event: RouterEvent) -> Result<(), KvRouterError> {
        self.note_kv_event_arrival(&event);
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
                    if targets_primary
                        && let Err(error) = self.clear_predictions(event_rank(&event)).await
                    {
                        tracing::warn!(%error, "Failed to clear a reset rank's predictions");
                        reset_error.get_or_insert(error);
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
                    if targets_primary
                        && let Err(error) = self.clear_predictions(event_rank(&event)).await
                    {
                        tracing::warn!(%error, "Failed to clear a reset rank's predictions");
                        reset_error.get_or_insert(error);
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
        self.note_kv_event_arrival(&event);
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
                    if targets_primary {
                        self.clear_predictions(event_rank(&event)).await?;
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
                    if targets_primary {
                        self.clear_predictions(event_rank(&event)).await?;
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
        // Last, so that a lookup made while the indexes drop the worker does not add it back.
        if let Some(gate) = self.approx().and_then(SideIndexer::gate) {
            gate.forget_worker(worker_id);
        }
    }

    /// Wait for queued removals in the serial primary and prediction indexes
    /// before a replacement can publish or receive routing decisions under this ID.
    pub async fn remove_worker_and_wait(&self, worker_id: WorkerId) -> Result<(), KvRouterError> {
        self.remove_worker(worker_id).await;
        if let Self::Single { primary, .. } = self {
            primary.flush_and_wait().await?;
        }
        if let Some(SideIndex::KvIndexer(side)) = self.approx().map(SideIndexer::index) {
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
        if let Some(gate) = self.approx().and_then(SideIndexer::gate) {
            gate.forget_rank(worker);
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
    use super::{Indexer, SideIndex, SideIndexer};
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
        match approx.as_ref().map(SideIndexer::index) {
            Some(SideIndex::KvIndexer(side)) => {
                let _ = side.flush().await;
            }
            Some(SideIndex::Concurrent(side)) => {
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
    use crate::side_gate::DEFAULT_LAG;
    #[cfg(feature = "export")]
    use crate::{METRIC_EVENT_CLEARED, METRIC_STATUS_OK};

    /// Recovery replaces a rank by resetting it and admitting the source's dump
    /// (`replace_rank`). Recurrent presence has to come back with it, or a
    /// restarted router scores hybrid workers as dense.
    #[tokio::test]
    async fn recurrent_presence_survives_dump_and_rank_replacement() {
        use crate::prelude::{
            ExternalSequenceBlockHash, KvCacheGroupKind, KvCacheGroupTag, KvCacheStoreData,
            KvCacheStoredBlockData,
        };

        let worker = WorkerWithDpRank::new(9, 0);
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
            let mut held = false;
            lower_tier.group_residency().device_records().visit(
                ExternalSequenceBlockHash(hash),
                u64::MAX,
                |workers| held = workers.contains(&worker),
            );
            held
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
        // The replay returns with the dump's checkpoints applied: no flush.
        target.replay_dump(dump).await.unwrap();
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
    /// do not take it first and drop it uncounted, in a replayed dump, and
    /// by a worker's own index. Every indexer of the process counts into one
    /// total, so the cases run here one after the other: none can pass on
    /// another's count.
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
        // A replay queues the tagged events of a dump itself.
        indexer.replay_dump(vec![tagged.clone()]).await.unwrap();
        let after_replay = crate::metrics::ignored_residency_events();
        assert!(after_replay > after_router);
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
        assert!(crate::metrics::ignored_residency_events() > after_replay);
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
        if let Indexer::Single { lower_tier, .. } = &indexer {
            assert!(lower_tier.group_residency().is_active());
            let mut held = false;
            lower_tier.group_residency().device_records().visit(
                ExternalSequenceBlockHash(77),
                u64::MAX,
                |workers| held = workers.contains(&worker),
            );
            assert!(held);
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
            assert!(lower_tier.group_residency().is_active());
            let mut held = false;
            lower_tier.group_residency().device_records().visit(
                ExternalSequenceBlockHash(77),
                u64::MAX,
                |workers| held = workers.contains(&worker),
            );
            assert!(!held);
        }
    }

    /// A hybrid worker's attention chain matches 3 blocks but its recurrent
    /// group only checkpointed block 1: the tiered match and the hint chain
    /// must stop at block 1, while a dense worker keeps its full match.
    #[tokio::test]
    async fn recurrent_group_presence_cuts_tiered_match_and_hint_chain() {
        use crate::LowerTierQueryOptions;
        use crate::kv_hints::KvTransferCandidateSource;
        use crate::prelude::{
            ExternalSequenceBlockHash, KvCacheGroupKind, KvCacheGroupTag, KvCacheStoreData,
            KvCacheStoredBlockData, compute_seq_hash_for_block,
        };

        let indexer = create_indexer(4, 1);
        let hybrid = WorkerWithDpRank::new(7, 0);
        let dense = WorkerWithDpRank::new(8, 0);
        let local = [11_u64, 12, 13];
        for (event_id, worker) in [(1, hybrid), (2, dense)] {
            indexer
                .apply_event_routed(store_event(
                    worker.worker_id,
                    worker.dp_rank,
                    event_id,
                    &[],
                    &local,
                    StorageTier::Device,
                ))
                .await
                .unwrap();
        }
        let chain: Vec<u64> = compute_seq_hash_for_block(
            &local
                .iter()
                .copied()
                .map(LocalBlockHash)
                .collect::<Vec<_>>(),
        );
        let mamba = RouterEvent::with_storage_tier(
            hybrid.worker_id,
            KvCacheEvent {
                event_id: 3,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: None,
                    start_position: None,
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(chain[0]),
                        tokens_hash: LocalBlockHash(local[0]),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank: hybrid.dp_rank,
            },
            StorageTier::Device,
        )
        .with_kv_cache_group(KvCacheGroupTag {
            kind: KvCacheGroupKind::RecurrentCheckpoint,
        });
        indexer.apply_event_routed(mamba).await.unwrap();
        flush(&indexer).await;

        let sequence: Vec<LocalBlockHash> = local.iter().copied().map(LocalBlockHash).collect();
        let tiered = indexer
            .find_tiered_matches_with_options(
                sequence.clone(),
                LowerTierQueryOptions {
                    retain_kv_transfer_chain: true,
                },
            )
            .await
            .unwrap();
        assert_eq!(
            tiered.device.overlap_scores.scores.get(&hybrid).copied(),
            Some(1)
        );
        assert_eq!(
            tiered.device.overlap_scores.scores.get(&dense).copied(),
            Some(3)
        );
        assert_eq!(
            tiered.device.last_matched_hashes.get(&hybrid).copied(),
            Some(ExternalSequenceBlockHash(chain[0]))
        );
        let candidates = tiered
            .device
            .kv_transfer_candidates
            .as_ref()
            .expect("chain retained");
        assert_eq!(
            candidates.block_hashes.len(),
            3,
            "dense worker keeps the chain"
        );
        assert!(
            candidates
                .owner_prefix_blocks
                .contains(&(KvTransferCandidateSource::Worker(hybrid), 1))
        );
        assert!(
            candidates
                .owner_prefix_blocks
                .contains(&(KvTransferCandidateSource::Worker(dense), 3))
        );

        // Plain overlap scores (no hint retention requested) are cut too, and
        // the chain is not leaked to callers that did not ask for it.
        let plain = indexer.find_tiered_matches(sequence.clone()).await.unwrap();
        assert_eq!(
            plain.device.overlap_scores.scores.get(&hybrid).copied(),
            Some(1)
        );
        assert!(plain.device.kv_transfer_candidates.is_none());
        let scores = indexer.find_matches(sequence).await.unwrap();
        assert_eq!(scores.scores.get(&hybrid).copied(), Some(1));
        assert_eq!(scores.scores.get(&dense).copied(), Some(3));
    }

    /// The same cut fed through the ZMQ ingress: `filter_reason` keeps the
    /// Mamba store, the tag routes it to the presence table, and the lookup
    /// cuts the hybrid worker. Qwen3.5 group order: GDN groups first,
    /// attention last.
    #[tokio::test]
    async fn recurrent_group_presence_cuts_match_fed_through_ingress() {
        use crate::LowerTierQueryOptions;
        use crate::prelude::{BlockHashOptions, compute_block_hash_for_seq};
        use dynamo_kv_events::zmq_wire::{
            BlockHashValue, KvCacheSpecKind, RawKvEvent, ZmqEventNormalizer,
        };

        async fn overlap_and_hint(with_checkpoint: bool) -> (Option<u32>, usize) {
            let block_size = 2u32;
            let tokens: Vec<u32> = (10..16).collect();
            let worker = WorkerWithDpRank::new(3, 0);
            let stored = |hashes: Vec<u64>, token_ids: Vec<u32>, group_idx: u32, kind| {
                RawKvEvent::BlockStored {
                    block_hashes: hashes.into_iter().map(BlockHashValue::Unsigned).collect(),
                    parent_block_hash: None,
                    token_ids,
                    block_size: block_size as usize,
                    medium: None,
                    lora_name: None,
                    cache_namespace: None,
                    request_cache_salt: Default::default(),
                    block_mm_infos: None,
                    lookahead_tokens: None,
                    group_idx: Some(group_idx),
                    kv_cache_spec_kind: Some(kind),
                    kv_cache_spec_sliding_window: None,
                    locality: None,
                    ownership: None,
                    session_id: None,
                    extra_key_folds: None,
                }
            };
            let mut raws = vec![stored(
                vec![11, 12, 13],
                tokens.clone(),
                3,
                KvCacheSpecKind::FullAttention,
            )];
            if with_checkpoint {
                raws.push(stored(
                    vec![11],
                    tokens[..2].to_vec(),
                    0,
                    KvCacheSpecKind::Mamba,
                ));
            }
            let indexer = create_indexer(block_size, 1);
            let mut normalizer =
                ZmqEventNormalizer::new(block_size).with_recurrent_groups(Some(vec![0]));
            for (i, raw) in raws.into_iter().enumerate() {
                let raw = normalizer
                    .preprocess_with_reason(raw, worker)
                    .expect("kept at ingress");
                let event = normalizer
                    .normalize_preprocessed(raw, i as u64 + 1, worker)
                    .expect("converts")
                    .into_router_event()
                    .expect("router event");
                indexer.apply_event_routed(event).await.unwrap();
            }
            flush(&indexer).await;
            let sequence =
                compute_block_hash_for_seq(&tokens, block_size, BlockHashOptions::default());
            let tiered = indexer
                .find_tiered_matches_with_options(
                    sequence,
                    LowerTierQueryOptions {
                        retain_kv_transfer_chain: true,
                    },
                )
                .await
                .unwrap();
            let overlap = tiered.device.overlap_scores.scores.get(&worker).copied();
            let hint = tiered
                .device
                .kv_transfer_candidates
                .as_ref()
                .and_then(|candidates| {
                    candidates
                        .owner_prefix_blocks
                        .iter()
                        .filter(|(source, _)| {
                            *source == crate::kv_hints::KvTransferCandidateSource::Worker(worker)
                        })
                        .map(|(_, blocks)| *blocks)
                        .max()
                })
                .unwrap_or(0);
            (overlap, hint)
        }

        assert_eq!(overlap_and_hint(false).await, (Some(3), 3));
        assert_eq!(overlap_and_hint(true).await, (Some(1), 1));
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
                    side_gate: None,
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
                    side_gate: None,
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
            recurrent_layouts: Arc::new(crate::KvCacheGroupResidency::new()),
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
        indexer.declare_recurrent_layout(predicted);
        let capped = indexer
            .find_tiered_matches(vec![
                LocalBlockHash(11),
                LocalBlockHash(12),
                LocalBlockHash(13),
            ])
            .await
            .unwrap();
        assert!(!capped.device.overlap_scores.scores.contains_key(&predicted));
        let direct = indexer
            .find_matches(vec![
                LocalBlockHash(11),
                LocalBlockHash(12),
                LocalBlockHash(13),
            ])
            .await
            .unwrap();
        assert!(!direct.scores.contains_key(&predicted));

        // A rank that left discovery stops being hybrid, so its prediction
        // counts again; no other removal reaches a remote primary's table.
        let layouts = match &indexer {
            Indexer::Remote {
                recurrent_layouts, ..
            } => recurrent_layouts.clone(),
            _ => unreachable!("the indexer under test is remote"),
        };
        indexer.retire_recurrent_layout(WorkerWithDpRank::new(predicted.worker_id, 1));
        assert!(
            layouts.is_active(),
            "another rank's retirement is no change"
        );
        indexer.retire_recurrent_layout(predicted);
        assert!(!layouts.is_active());
        let departed = indexer
            .find_matches(vec![
                LocalBlockHash(11),
                LocalBlockHash(12),
                LocalBlockHash(13),
            ])
            .await
            .unwrap();
        assert_eq!(departed.scores.get(&predicted).copied(), Some(1));

        indexer.declare_recurrent_layout(predicted);
        assert!(layouts.is_active());
        indexer.remove_worker(predicted.worker_id).await;
        assert!(!layouts.is_active());
    }

    /// A local indexer keeps a departed rank's layout: the rank's reset
    /// clears its checkpoints, and only a removal, which the standalone
    /// indexer service issues, unlists it.
    #[tokio::test]
    async fn retiring_a_recurrent_layout_leaves_a_local_indexer_s_table_alone() {
        let indexer = create_indexer(4, 1);
        let worker = WorkerWithDpRank::new(7, 0);
        indexer.declare_recurrent_layout(worker);
        flush(&indexer).await;
        let Indexer::Single { lower_tier, .. } = &indexer else {
            unreachable!("one event thread builds a single indexer");
        };
        assert!(lower_tier.group_residency().is_hybrid(worker));
        indexer.retire_recurrent_layout(worker);
        flush(&indexer).await;
        assert!(lower_tier.group_residency().is_hybrid(worker));
    }

    /// The lower-tier indexers of a local indexer, which hold its checkpoint
    /// lanes.
    fn local_lower_tier(indexer: &Indexer) -> &LowerTierIndexers {
        match indexer {
            Indexer::Single { lower_tier, .. } | Indexer::Concurrent { lower_tier, .. } => {
                lower_tier
            }
            Indexer::Remote { .. } | Indexer::None => unreachable!("a local indexer"),
        }
    }

    /// A recurrent checkpoint store of `worker` that names `hashes`. With no
    /// hash, it is how a publisher announces a hybrid rank.
    fn checkpoint_store(worker: WorkerWithDpRank, hashes: &[u64]) -> RouterEvent {
        use crate::prelude::{
            KvCacheGroupKind, KvCacheGroupTag, KvCacheStoreData, KvCacheStoredBlockData,
        };

        let blocks = hashes
            .iter()
            .map(|&hash| KvCacheStoredBlockData {
                block_hash: ExternalSequenceBlockHash(hash),
                tokens_hash: LocalBlockHash(0),
                mm_extra_info: None,
            })
            .collect();
        RouterEvent::with_storage_tier(
            worker.worker_id,
            KvCacheEvent {
                event_id: 1,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: None,
                    start_position: None,
                    blocks,
                }),
                dp_rank: worker.dp_rank,
            },
            StorageTier::Device,
        )
        .with_kv_cache_group(KvCacheGroupTag {
            kind: KvCacheGroupKind::RecurrentCheckpoint,
        })
    }

    /// Whether the checkpoint table holds `hash` for `worker` on the device.
    fn has_checkpoint(indexer: &Indexer, worker: WorkerWithDpRank, hash: u64) -> bool {
        let table = local_lower_tier(indexer).group_residency();
        let mut held = false;
        table
            .device_records()
            .visit(ExternalSequenceBlockHash(hash), u64::MAX, |workers| {
                held = workers.contains(&worker)
            });
        held
    }

    /// Waits for the attention primary alone: the checkpoint lanes may be
    /// stopped.
    async fn flush_attention(indexer: &Indexer) {
        match indexer {
            Indexer::Single { primary, .. } => {
                let _ = primary.flush().await;
            }
            Indexer::Concurrent { primary, .. } => {
                let _ = primary.flush().await;
            }
            Indexer::Remote { .. } | Indexer::None => unreachable!("a local indexer"),
        }
    }

    /// A removal unlists a hybrid rank after its attention blocks are gone.
    /// A lookup reads a rank the table does not list as a dense worker, so a
    /// rank that was unlisted first would be credited with the attention
    /// prefix it still had.
    #[tokio::test]
    async fn a_removed_hybrid_rank_stays_listed_until_its_attention_blocks_are_gone() {
        use crate::prelude::ResidencyOwner;
        use crate::testing::make_store_event_with_dp_rank;

        enum Removal {
            Rank,
            Worker,
            AwaitedRank,
        }
        let worker = WorkerWithDpRank::new(1, 0);
        for (threads, method) in [
            (1, Removal::Rank),
            (1, Removal::Worker),
            (1, Removal::AwaitedRank),
            (4, Removal::Rank),
            (4, Removal::Worker),
            (4, Removal::AwaitedRank),
        ] {
            let indexer = create_indexer(16, threads);
            let lower_tier = local_lower_tier(&indexer);
            let counts = indexer.track_resident_blocks().unwrap();
            indexer.declare_recurrent_layout(worker);
            indexer
                .apply_event(make_store_event_with_dp_rank(1, &[1, 2, 3], 0))
                .await;
            flush(&indexer).await;
            assert_eq!(counts.load().get(worker), Some(3));
            assert!(lower_tier.group_residency().is_hybrid(worker));

            // The checkpoint lane is stopped, so the removal cannot unlist
            // the rank yet. The attention blocks go all the same.
            let held = lower_tier
                .checkpoint_lanes()
                .hold(ResidencyOwner::worker(worker));
            let removal = tokio::spawn({
                let indexer = indexer.clone();
                async move {
                    match method {
                        Removal::Worker => indexer.remove_worker(worker.worker_id).await,
                        Removal::Rank => {
                            indexer
                                .remove_worker_dp_rank(worker.worker_id, worker.dp_rank)
                                .await;
                        }
                        Removal::AwaitedRank => {
                            indexer
                                .remove_worker_dp_rank_and_wait(worker.worker_id, worker.dp_rank)
                                .await
                                .unwrap();
                        }
                    }
                }
            });
            wait_until(|| counts.load().get(worker).is_none()).await;
            assert!(lower_tier.group_residency().is_hybrid(worker));
            assert!(!removal.is_finished());

            drop(held);
            removal.await.unwrap();
            assert!(!lower_tier.group_residency().is_hybrid(worker));
        }
    }

    /// A single-threaded primary only queues a removal. With a hybrid rank
    /// listed, the removal waits until the primary has applied it and
    /// unlists the rank after that. A fleet with no hybrid rank has nothing
    /// to unlist: its removal is queued and returns.
    ///
    /// The clock is paused, so a sleep or a timeout ends as soon as every
    /// task of the test is parked, and takes no time.
    #[tokio::test(start_paused = true)]
    async fn a_removal_waits_for_a_queue_only_primary_only_when_a_rank_is_hybrid() {
        let worker = WorkerWithDpRank::new(1, 0);
        for hybrid in [true, false] {
            for whole_worker in [false, true] {
                // The primary's thread applies nothing until it is released.
                let (primary, release) = KvIndexer::new_parked(
                    CancellationToken::new(),
                    16,
                    Arc::new(KvIndexerMetrics::new_unregistered()),
                    None,
                );
                let indexer = Indexer::Single {
                    primary,
                    lower_tier: LowerTierIndexers::new(1, 16),
                    approx: None,
                    primary_records_routing_decisions: false,
                    session_updates: None,
                };
                let lower_tier = local_lower_tier(&indexer);
                if hybrid {
                    indexer.declare_recurrent_layout(worker);
                    lower_tier.checkpoint_lanes().flush().await.unwrap();
                }
                let removal = tokio::spawn({
                    let indexer = indexer.clone();
                    async move {
                        if whole_worker {
                            indexer.remove_worker(worker.worker_id).await;
                        } else {
                            indexer
                                .remove_worker_dp_rank(worker.worker_id, worker.dp_rank)
                                .await;
                        }
                    }
                });

                if hybrid {
                    // The removal has queued what it can. The checkpoint
                    // lanes are free and have applied what they were
                    // handed, and the rank is still listed: the removal
                    // waits for the primary.
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    lower_tier.checkpoint_lanes().flush().await.unwrap();
                    assert!(lower_tier.group_residency().is_hybrid(worker));
                    assert!(!removal.is_finished(), "{whole_worker}");
                    release.send(()).unwrap();
                    removal.await.unwrap();
                    assert!(!lower_tier.group_residency().is_hybrid(worker));
                } else {
                    // Nothing parks this removal: a wait would end the
                    // timeout at once.
                    let done = tokio::time::timeout(Duration::from_secs(5), removal).await;
                    done.unwrap().unwrap();
                    drop(release);
                }
            }
        }
    }

    /// A publisher announces a hybrid rank with a tagged store, then sends
    /// its attention stores. The task that delivers them hands over no
    /// attention store until the checkpoint lane has listed the rank: a
    /// lookup reads an unlisted rank as a dense worker and would credit
    /// those blocks in full. Each way an event reaches the indexer waits.
    #[tokio::test(start_paused = true)]
    async fn a_hybrid_rank_is_listed_before_its_attention_blocks_are_indexed() {
        use crate::prelude::ResidencyOwner;
        use crate::testing::make_store_event_with_dp_rank;

        #[derive(Clone, Copy, Debug)]
        enum Ingest {
            Apply,
            Routed,
            Try,
        }

        async fn deliver(indexer: &Indexer, ingest: Ingest, event: RouterEvent) {
            match ingest {
                Ingest::Apply => indexer.apply_event(event).await,
                Ingest::Routed => indexer.apply_event_routed(event).await.unwrap(),
                Ingest::Try => indexer.try_apply_event(event).await.unwrap(),
            }
        }

        let worker = WorkerWithDpRank::new(1, 0);
        for threads in [1, 4] {
            for ingest in [Ingest::Apply, Ingest::Routed, Ingest::Try] {
                let indexer = create_indexer(16, threads);
                let lower_tier = local_lower_tier(&indexer);
                let counts = indexer.track_resident_blocks().unwrap();
                let held = lower_tier
                    .checkpoint_lanes()
                    .hold(ResidencyOwner::worker(worker));
                let delivery = tokio::spawn({
                    let indexer = indexer.clone();
                    async move {
                        // A tagged store that names no checkpoint.
                        let announcement = checkpoint_store(worker, &[]);
                        deliver(&indexer, ingest, announcement).await;
                        let attention = make_store_event_with_dp_rank(1, &[1, 2, 3], 0);
                        deliver(&indexer, ingest, attention).await;
                    }
                });

                // The checkpoint lane is stopped. The clock is paused, so
                // the sleep ends once the delivery is parked, with all it
                // could hand over queued. The attention index drains, and
                // holds nothing of the rank: the announcement is still
                // waiting.
                tokio::time::sleep(Duration::from_millis(100)).await;
                flush_attention(&indexer).await;
                assert_eq!(counts.load().get(worker), None, "{threads} {ingest:?}");
                assert!(!lower_tier.group_residency().is_hybrid(worker));
                assert!(!delivery.is_finished());

                drop(held);
                delivery.await.unwrap();
                flush(&indexer).await;
                assert!(lower_tier.group_residency().is_hybrid(worker));
                assert_eq!(counts.load().get(worker), Some(3), "{threads} {ingest:?}");
            }
        }
    }

    /// Recovery replays a rank's dump and then takes the dump's cursor, so
    /// the replay returns with the dump's recurrent checkpoints applied. It
    /// applies them first, though the dump lists the attention blocks first:
    /// it hands over no attention block until the checkpoint lane has
    /// applied them, whether the table lists the rank or not.
    #[tokio::test(start_paused = true)]
    async fn a_replayed_dump_s_checkpoints_are_applied_when_the_replay_returns() {
        use crate::prelude::ResidencyOwner;
        use crate::testing::make_store_event_with_dp_rank;

        let worker = WorkerWithDpRank::new(1, 0);
        let source = create_indexer(16, 1);
        source
            .apply_event(make_store_event_with_dp_rank(1, &[1, 2, 3], 0))
            .await;
        source.apply_event(checkpoint_store(worker, &[77])).await;
        flush(&source).await;
        let dump = source.dump_events().await.unwrap();

        for (threads, listed) in [(1, true), (1, false), (4, true), (4, false)] {
            let target = create_indexer(16, threads);
            let lower_tier = local_lower_tier(&target);
            let counts = target.track_resident_blocks().unwrap();
            if listed {
                target.declare_recurrent_layout(worker);
                flush(&target).await;
            }
            let held = lower_tier
                .checkpoint_lanes()
                .hold(ResidencyOwner::worker(worker));
            let replay = tokio::spawn({
                let target = target.clone();
                let dump = dump.clone();
                async move { target.replay_dump(dump).await }
            });

            // The checkpoint lane is stopped. The clock is paused, so the
            // sleep ends once the replay is parked.
            tokio::time::sleep(Duration::from_millis(100)).await;
            flush_attention(&target).await;
            assert_eq!(counts.load().get(worker), None, "{threads} {listed}");
            assert!(!replay.is_finished(), "{threads} {listed}");
            assert!(!has_checkpoint(&target, worker, 77));

            drop(held);
            replay.await.unwrap().unwrap();
            // No flush: the checkpoint is there when the replay returns.
            assert!(has_checkpoint(&target, worker, 77), "{threads} {listed}");
            flush(&target).await;
            assert_eq!(counts.load().get(worker), Some(3), "{threads} {listed}");
        }
    }

    /// A peer's dump lists a whole fleet. The replay queues every rank's
    /// checkpoint stores and waits once, so the checkpoint lane lists the
    /// ranks with one registry snapshot. Admitted one by one, the store
    /// that lists a rank is waited for, and each rank gets a snapshot.
    #[tokio::test(start_paused = true)]
    async fn a_replayed_fleet_dump_lists_its_ranks_with_one_snapshot() {
        use crate::prelude::ResidencyOwner;
        use crate::testing::make_store_event_with_dp_rank;

        let workers: Vec<WorkerWithDpRank> =
            (1..=8).map(|id| WorkerWithDpRank::new(id, 0)).collect();
        let source = create_indexer(16, 1);
        for &worker in &workers {
            let id = worker.worker_id;
            source
                .apply_event(make_store_event_with_dp_rank(id, &[1, 2, 3], 0))
                .await;
            let checkpoint = checkpoint_store(worker, &[70 + id]);
            source.apply_event(checkpoint).await;
        }
        flush(&source).await;
        let dump = source.dump_events().await.unwrap();

        // One event thread, so one checkpoint lane. It is stopped, and
        // finds every store of the dump queued when it starts again.
        let target = create_indexer(16, 1);
        let lower_tier = local_lower_tier(&target);
        let table = lower_tier.group_residency();
        let counts = target.track_resident_blocks().unwrap();
        let held = lower_tier
            .checkpoint_lanes()
            .hold(ResidencyOwner::worker(workers[0]));
        let replay = tokio::spawn({
            let target = target.clone();
            async move { target.replay_dump(dump).await }
        });
        // The clock is paused, so the sleep ends once the replay is parked.
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!replay.is_finished());
        assert!(!table.is_active());

        drop(held);
        replay.await.unwrap().unwrap();
        for &worker in &workers {
            assert!(table.is_hybrid(worker), "{worker:?}");
            assert!(has_checkpoint(&target, worker, 70 + worker.worker_id));
        }
        // One publish: the snapshot before the current one lists no rank.
        assert_eq!(table.replaced_snapshot_workers(), Some(0));
        flush(&target).await;
        for &worker in &workers {
            assert_eq!(counts.load().get(worker), Some(3), "{worker:?}");
        }
    }

    /// Events that are not in a dump's order are replayed in the order they
    /// have: a recurrent checkpoint event or a clear that comes before an
    /// attention event is applied before it.
    #[tokio::test]
    async fn a_replay_keeps_the_order_of_events_that_are_not_in_a_dump_s() {
        use crate::prelude::KvCacheRemoveData;
        use crate::testing::{make_clear_event_with_dp_rank, make_store_event_with_dp_rank};

        let worker = WorkerWithDpRank::new(1, 0);
        let attention = || make_store_event_with_dp_rank(1, &[1, 2, 3], 0);
        let removal = |hash: u64| {
            let mut event = checkpoint_store(worker, &[]);
            event.event.data = KvCacheEventData::Removed(KvCacheRemoveData {
                block_hashes: vec![ExternalSequenceBlockHash(hash)],
            });
            event
        };

        // A store, then its removal at the end: moved ahead of the store,
        // the removal would find nothing and the checkpoint would stay.
        let target = create_indexer(16, 1);
        let events = vec![checkpoint_store(worker, &[77]), attention(), removal(77)];
        target.replay_dump(events).await.unwrap();
        assert!(!has_checkpoint(&target, worker, 77));

        // A clear resets both kinds: moved ahead of it, the store at the
        // end would be cleared.
        let target = create_indexer(16, 1);
        let counts = target.track_resident_blocks().unwrap();
        let events = vec![
            attention(),
            make_clear_event_with_dp_rank(1, 0),
            checkpoint_store(worker, &[78]),
        ];
        target.replay_dump(events).await.unwrap();
        assert!(has_checkpoint(&target, worker, 78));
        flush(&target).await;
        assert_eq!(counts.load().get(worker), Some(0));
    }

    /// A checkpoint lane that ends with a store of the dump queued fails the
    /// replay, so recovery does not take the dump's cursor.
    #[tokio::test(start_paused = true)]
    async fn a_replayed_dump_fails_when_its_checkpoint_lane_ends() {
        use crate::prelude::ResidencyOwner;

        let worker = WorkerWithDpRank::new(1, 0);
        let target = create_indexer(16, 1);
        target.declare_recurrent_layout(worker);
        flush(&target).await;
        let held = local_lower_tier(&target)
            .checkpoint_lanes()
            .hold(ResidencyOwner::worker(worker));
        let replay = tokio::spawn({
            let target = target.clone();
            let dump = vec![checkpoint_store(worker, &[77])];
            async move { target.replay_dump(dump).await }
        });
        // The store is queued behind the stopped lane, and the replay waits
        // for it. The clock is paused, so the sleep ends once it is parked.
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!replay.is_finished());

        held.send(()).unwrap();
        assert!(replay.await.unwrap().is_err());
        assert!(!has_checkpoint(&target, worker, 77));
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
                side_gate: None,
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

        let gated = IndexerConfig {
            predicted_ttl_secs: Some(3600.0),
            predicted_gate: Some(PredictedGateMode::Contested),
            ..Default::default()
        };
        assert_eq!(
            IndexerPolicy::from_config(&gated).unwrap().side_gate,
            Some(PredictedGateMode::Contested)
        );

        let gate_without_side = IndexerConfig {
            predicted_gate: Some(PredictedGateMode::Strict),
            ..Default::default()
        };
        assert!(IndexerPolicy::from_config(&gate_without_side).is_err());
    }

    /// An event-driven indexer whose side indexer keeps predictions for an hour, checked by a
    /// gate in `mode` with an event lag of `lag` and a health window of an hour.
    fn gated_indexer(num_threads: usize, mode: PredictedGateMode, lag: Duration) -> Indexer {
        let mut indexer = policy_indexer(
            num_threads,
            IndexerPolicy {
                primary: PrimaryRetention::EventDriven,
                side_ttl: Some(Duration::from_secs(3600)),
                side_gate: None,
            },
        );
        let (Indexer::Single { approx, .. } | Indexer::Concurrent { approx, .. }) = &mut indexer
        else {
            unreachable!("a policy indexer is local");
        };
        *approx = Some(gated_side(num_threads, mode, lag));
        indexer
    }

    fn gated_side(num_threads: usize, mode: PredictedGateMode, lag: Duration) -> SideIndexer {
        SideIndexer::new(
            Duration::from_secs(3600),
            4,
            num_threads,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            CancellationToken::new(),
        )
        .with_predicted_gate_timing(mode, lag, Duration::from_secs(3600))
    }

    fn blocks(hashes: impl IntoIterator<Item = u64>) -> Vec<LocalBlockHash> {
        hashes.into_iter().map(LocalBlockHash).collect()
    }

    async fn store(
        indexer: &Indexer,
        worker_id: u64,
        prefix: &[u64],
        new: &[u64],
        tier: StorageTier,
    ) {
        indexer
            .apply_event_routed(store_event(worker_id, 0, 1, prefix, new, tier))
            .await
            .unwrap();
    }

    async fn route(indexer: &Indexer, worker_id: u64, prompt: Vec<LocalBlockHash>) {
        indexer
            .record_routing_decision_hashes(
                WorkerWithDpRank::new(worker_id, 0),
                RoutingDecisionHashes::from_local_hashes(prompt),
            )
            .await
            .unwrap();
    }

    /// Wait for every queued event and decision, the lower tiers' too.
    async fn flush_all(indexer: &Indexer) {
        flush(indexer).await;
        if let Indexer::Single { lower_tier, .. } | Indexer::Concurrent { lower_tier, .. } = indexer
        {
            for inner in lower_tier.all() {
                let _ = inner.dump_events().await.unwrap();
            }
        }
    }

    fn the_gate(indexer: &Indexer) -> &SideGate {
        indexer.approx().and_then(SideIndexer::gate).unwrap()
    }

    async fn device_scores(
        indexer: &Indexer,
        request: Vec<LocalBlockHash>,
    ) -> rustc_hash::FxHashMap<WorkerWithDpRank, u32> {
        indexer
            .find_tiered_matches(request)
            .await
            .unwrap()
            .device
            .overlap_scores
            .scores
    }

    #[tokio::test]
    async fn the_gate_checks_predictions_in_the_indexer_s_tiered_lookup() {
        let (w1, w2) = (WorkerWithDpRank::new(1, 0), WorkerWithDpRank::new(2, 0));
        for num_threads in [1, 2] {
            for mode in [PredictedGateMode::Contested, PredictedGateMode::Strict] {
                // No prediction is recent; both workers' events are arriving.
                let indexer = gated_indexer(num_threads, mode, Duration::ZERO);
                store(
                    &indexer,
                    2,
                    &[],
                    &[1, 2, 3, 4, 5, 6, 7, 8],
                    StorageTier::Device,
                )
                .await;
                store(&indexer, 1, &[], &[1, 2, 3, 4], StorageTier::Device).await;
                route(&indexer, 1, blocks(1..=20)).await;
                flush_all(&indexer).await;
                // The events place more of the prefix on worker 2: worker 1 keeps its event match.
                let scores = device_scores(&indexer, blocks(1..=20)).await;
                assert_eq!(scores.get(&w1), Some(&4), "{num_threads} {mode:?}");
                assert_eq!(scores.get(&w2), Some(&8), "{num_threads} {mode:?}");
                // A borrowed request reads the same.
                let borrowed = indexer
                    .find_tiered_matches_ref_with_options(&blocks(1..=20), Default::default())
                    .await
                    .unwrap();
                assert_eq!(borrowed.device.overlap_scores.scores.get(&w1), Some(&4));
            }
            // Without the gate the prediction merges unchecked.
            let ungated = policy_indexer(
                num_threads,
                IndexerPolicy {
                    primary: PrimaryRetention::EventDriven,
                    side_ttl: Some(Duration::from_secs(3600)),
                    side_gate: None,
                },
            );
            store(
                &ungated,
                2,
                &[],
                &[1, 2, 3, 4, 5, 6, 7, 8],
                StorageTier::Device,
            )
            .await;
            route(&ungated, 1, blocks(1..=20)).await;
            flush_all(&ungated).await;
            assert_eq!(
                device_scores(&ungated, blocks(1..=20)).await.get(&w1),
                Some(&20)
            );
        }
    }

    /// The indexer the frontend builds from its policy, with the default timing.
    #[tokio::test]
    async fn a_policy_with_a_gate_checks_the_indexer_s_tiered_lookups() {
        let w1 = WorkerWithDpRank::new(1, 0);
        for num_threads in [1, 2] {
            let indexer = policy_indexer(
                num_threads,
                IndexerPolicy {
                    primary: PrimaryRetention::EventDriven,
                    side_ttl: Some(Duration::from_secs(3600)),
                    side_gate: Some(PredictedGateMode::Strict),
                },
            );
            store(
                &indexer,
                2,
                &[],
                &[1, 2, 3, 4, 5, 6, 7, 8],
                StorageTier::Device,
            )
            .await;
            store(&indexer, 1, &[], &[1, 2, 3, 4], StorageTier::Device).await;
            route(&indexer, 1, blocks(1..=20)).await;
            flush_all(&indexer).await;
            // The events place more of the prefix on worker 2, which strict mode would take, but
            // worker 1 was routed the prompt a moment ago: its prediction stands as recent.
            assert_eq!(
                device_scores(&indexer, blocks(1..=20)).await.get(&w1),
                Some(&20),
                "{num_threads}"
            );
            assert_eq!(the_gate(&indexer).recent_verdicts(), 1, "{num_threads}");
        }
    }

    #[tokio::test]
    async fn a_request_sharing_the_head_of_a_prompt_routed_a_moment_ago_keeps_its_prediction() {
        let w1 = WorkerWithDpRank::new(1, 0);
        for num_threads in [1, 2] {
            for mode in [PredictedGateMode::Contested, PredictedGateMode::Strict] {
                let indexer = gated_indexer(num_threads, mode, DEFAULT_LAG);
                // Worker 2 shows an 8-block head; worker 1 publishes events, but none yet of
                // the 40-block prompt it was just routed.
                store(
                    &indexer,
                    2,
                    &[],
                    &[1, 2, 3, 4, 5, 6, 7, 8],
                    StorageTier::Device,
                )
                .await;
                store(&indexer, 1, &[], &[500], StorageTier::Device).await;
                route(&indexer, 1, blocks(1..=40)).await;
                flush_all(&indexer).await;
                // A request sharing the prompt's first 35 blocks only, as in a burst.
                let request: Vec<_> = blocks((1..=35).chain(900..=905));
                assert_eq!(
                    device_scores(&indexer, request.clone()).await.get(&w1),
                    Some(&35),
                    "{num_threads} {mode:?}"
                );
                // So does a request whose owned hashes move into a single-thread side query.
                assert_eq!(
                    indexer
                        .find_tiered_matches_with_options(request, Default::default())
                        .await
                        .unwrap()
                        .device
                        .overlap_scores
                        .scores
                        .get(&w1),
                    Some(&35)
                );
            }
        }
    }

    #[tokio::test]
    async fn a_raised_match_drops_the_host_hits_it_covers() {
        let (w1, w3) = (WorkerWithDpRank::new(1, 0), WorkerWithDpRank::new(3, 0));
        for num_threads in [1, 2] {
            for gate in [None, Some(PredictedGateMode::Contested)] {
                let indexer = match gate {
                    Some(mode) => gated_indexer(num_threads, mode, DEFAULT_LAG),
                    None => policy_indexer(
                        num_threads,
                        IndexerPolicy {
                            primary: PrimaryRetention::EventDriven,
                            side_ttl: Some(Duration::from_secs(3600)),
                            side_gate: None,
                        },
                    ),
                };
                // Both workers hold 10 blocks on GPU; worker 1 the next 120 in host memory,
                // worker 3 the next 20. Both were routed the first 100 blocks.
                let device: Vec<u64> = (1..=10).collect();
                store(&indexer, 1, &[], &device, StorageTier::Device).await;
                store(
                    &indexer,
                    1,
                    &device,
                    &Vec::from_iter(11..=130),
                    StorageTier::HostPinned,
                )
                .await;
                store(&indexer, 3, &[], &device, StorageTier::Device).await;
                store(
                    &indexer,
                    3,
                    &device,
                    &Vec::from_iter(11..=30),
                    StorageTier::HostPinned,
                )
                .await;
                route(&indexer, 1, blocks(1..=100)).await;
                route(&indexer, 3, blocks(1..=100)).await;
                flush_all(&indexer).await;
                let tiered = indexer.find_tiered_matches(blocks(1..=130)).await.unwrap();
                let scores = &tiered.device.overlap_scores.scores;
                let host = &tiered.lower_tier[&StorageTier::HostPinned].hits;
                let case = format!("{num_threads} thread(s), gate {gate:?}");
                assert_eq!(scores.get(&w1), Some(&100), "{case}");
                assert_eq!(scores.get(&w3), Some(&100), "{case}");
                // The device match counts blocks 10..100 now: worker 1 keeps the host blocks
                // 100..130, worker 3 none of its host blocks 10..30.
                assert_eq!(host.get(&w1), Some(&30), "{case}");
                assert_eq!(host.get(&w3), None, "{case}");
            }
        }
    }

    #[tokio::test]
    async fn removing_a_worker_drops_what_the_gate_keeps_for_it() {
        let w1 = WorkerWithDpRank::new(1, 0);
        for num_threads in [1, 2] {
            let indexer = gated_indexer(num_threads, PredictedGateMode::Strict, DEFAULT_LAG);
            store(&indexer, 1, &[], &[1, 2], StorageTier::Device).await;
            route(&indexer, 1, blocks(1..=20)).await;
            flush_all(&indexer).await;
            let gate = the_gate(&indexer);
            assert!(gate.has_arrival(w1) && gate.has_routes(w1));
            indexer.remove_worker(1).await;
            assert!(!gate.has_arrival(w1) && !gate.has_routes(w1));
            // A late event adds the worker back; the next table copy after the health window
            // drops it (see side_gate's tests). A rank's removal drops it as well.
            store(&indexer, 1, &[], &[3], StorageTier::Device).await;
            assert!(gate.has_arrival(w1));
            indexer.remove_worker_dp_rank(1, 0).await;
            assert!(!gate.has_arrival(w1));
        }
    }

    #[tokio::test]
    async fn a_cleared_rank_loses_its_predictions() {
        let w1 = WorkerWithDpRank::new(1, 0);
        for num_threads in [1, 2] {
            for routed in [false, true] {
                let indexer = gated_indexer(num_threads, PredictedGateMode::Contested, DEFAULT_LAG);
                route(&indexer, 1, blocks(1..=20)).await;
                flush_all(&indexer).await;
                assert_eq!(
                    device_scores(&indexer, blocks(1..=20)).await.get(&w1),
                    Some(&20)
                );
                let clear = RouterEvent::with_residency_domain(
                    1,
                    KvCacheEvent {
                        event_id: 2,
                        data: KvCacheEventData::Cleared,
                        dp_rank: 0,
                    },
                    StorageTier::Device,
                    ResidencyDomain::Worker,
                );
                if routed {
                    indexer.apply_event_routed(clear).await.unwrap();
                } else {
                    indexer.try_apply_event(clear).await.unwrap();
                }
                flush_all(&indexer).await;
                assert_eq!(
                    device_scores(&indexer, blocks(1..=20)).await.get(&w1),
                    None,
                    "{num_threads} routed={routed}"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_remote_primary_s_tiered_lookup_is_gated() {
        struct Served(Indexer);

        #[async_trait]
        impl RemotePrimary for Served {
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

        let w1 = WorkerWithDpRank::new(1, 0);
        for gate in [None, Some(PredictedGateMode::Strict)] {
            let served = create_indexer(4, 1);
            store(
                &served,
                2,
                &[],
                &[1, 2, 3, 4, 5, 6, 7, 8],
                StorageTier::Device,
            )
            .await;
            flush_all(&served).await;
            let side = match gate {
                Some(mode) => gated_side(1, mode, Duration::ZERO),
                None => SideIndexer::new(
                    Duration::from_secs(3600),
                    4,
                    1,
                    Arc::new(KvIndexerMetrics::new_unregistered()),
                    CancellationToken::new(),
                ),
            };
            let indexer = Indexer::Remote {
                recurrent_layouts: Arc::new(crate::KvCacheGroupResidency::new()),
                primary: Arc::new(Served(served)),
                approx: Some(side),
                primary_records_routing_decisions: false,
            };
            route(&indexer, 1, blocks(1..=20)).await;
            flush_all(&indexer).await;
            // This process sees no event of worker 1, yet the remote's events refute it.
            let expected = if gate.is_some() { None } else { Some(&20) };
            assert_eq!(
                device_scores(&indexer, blocks(1..=20)).await.get(&w1),
                expected
            );
        }
    }

    #[tokio::test]
    async fn a_lookup_with_hybrid_workers_merges_predictions_unchecked_and_warns() {
        let w1 = WorkerWithDpRank::new(1, 0);
        let indexer = gated_indexer(2, PredictedGateMode::Strict, Duration::ZERO);
        store(
            &indexer,
            2,
            &[],
            &[1, 2, 3, 4, 5, 6, 7, 8],
            StorageTier::Device,
        )
        .await;
        route(&indexer, 1, blocks(1..=20)).await;
        indexer.declare_recurrent_layout(WorkerWithDpRank::new(9, 0));
        flush_all(&indexer).await;
        assert_eq!(
            device_scores(&indexer, blocks(1..=20)).await.get(&w1),
            Some(&20)
        );
        assert!(the_gate(&indexer).warned_hybrid());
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
        .with_predicted_gate(policy.side_gate)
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
