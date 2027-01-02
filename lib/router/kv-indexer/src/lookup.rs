// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Match lookups over an [`Indexer`]: primary device tier, lower tiers seeded
//! from confirmed primary matches, and the predict-on-route side overlay.

use std::collections::HashMap;

use crate::prelude::{LocalBlockHash, OverlapScores, StorageTier, WorkerWithDpRank};
use crate::{ConcurrentRadixTreeCompressed, ThreadPoolIndexer};
use crate::{
    KvCacheGroupResidency, KvIndexer, KvRouterError, LowerTierIndexers, LowerTierMatchDetails,
    LowerTierQueryOptions, MatchDetails, TieredMatchDetails, lower_tier_query_order,
    query_lower_tiers_with_hybrid, query_lower_tiers_with_options,
};

use super::backend::{Indexer, RemotePrimary, SideIndexer};
use crate::forward_prefix::ForwardDeviceEvaluator;
use crate::hybrid_prefix::HybridPrefixEvaluator;

/// Block hashes for one lookup, borrowed when the caller keeps them and owned
/// when it does not, so a borrowed query is copied only at the one boundary
/// that needs an owned `Vec`.
pub enum HashInput<'a> {
    Borrowed(&'a [LocalBlockHash]),
    Owned(Vec<LocalBlockHash>),
}

impl<'a> HashInput<'a> {
    pub fn as_slice(&self) -> &[LocalBlockHash] {
        match self {
            Self::Borrowed(sequence) => sequence,
            Self::Owned(sequence) => sequence,
        }
    }

    fn clone_for_boundary(&self) -> Vec<LocalBlockHash> {
        self.as_slice().to_vec()
    }

    pub(super) fn into_owned_at_boundary(self) -> Vec<LocalBlockHash> {
        match self {
            Self::Borrowed(sequence) => sequence.to_vec(),
            Self::Owned(sequence) => sequence,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct LookupPipeline<'a> {
    primary: PrimaryLookup<'a>,
    lower_tier: Option<&'a LowerTierIndexers>,
    side: Option<&'a SideIndexer>,
    recurrent_layouts: Option<&'a KvCacheGroupResidency>,
}

#[derive(Clone, Copy)]
enum PrimaryLookup<'a> {
    KvIndexer(&'a KvIndexer),
    Concurrent(&'a ThreadPoolIndexer<ConcurrentRadixTreeCompressed>),
    Remote(&'a dyn RemotePrimary),
    None,
}

impl Indexer {
    pub(super) fn lookup_pipeline(&self) -> LookupPipeline<'_> {
        match self {
            Self::Single {
                primary,
                lower_tier,
                approx,
                ..
            } => LookupPipeline {
                primary: PrimaryLookup::KvIndexer(primary),
                lower_tier: Some(lower_tier),
                side: approx.as_ref(),
                recurrent_layouts: Some(lower_tier.group_residency()),
            },
            Self::Concurrent {
                primary,
                lower_tier,
                approx,
                ..
            } => LookupPipeline {
                primary: PrimaryLookup::Concurrent(primary.as_ref()),
                lower_tier: Some(lower_tier),
                side: approx.as_ref(),
                recurrent_layouts: Some(lower_tier.group_residency()),
            },
            Self::Remote {
                primary,
                approx,
                recurrent_layouts,
                ..
            } => LookupPipeline {
                primary: PrimaryLookup::Remote(primary.as_ref()),
                lower_tier: None,
                side: approx.as_ref(),
                recurrent_layouts: Some(recurrent_layouts),
            },
            Self::None => LookupPipeline {
                primary: PrimaryLookup::None,
                lower_tier: None,
                side: None,
                recurrent_layouts: None,
            },
        }
    }

    /// Device-tier match details with the side overlay merged in.
    pub async fn find_match_details(
        &self,
        sequence: Vec<LocalBlockHash>,
    ) -> Result<MatchDetails, KvRouterError> {
        self.lookup_pipeline()
            .find_match_details(HashInput::Owned(sequence))
            .await
    }

    /// Device-tier match details from the primary only (no side overlay).
    pub async fn find_primary_match_details(
        &self,
        sequence: Vec<LocalBlockHash>,
    ) -> Result<MatchDetails, KvRouterError> {
        self.lookup_pipeline()
            .find_primary_match_details(HashInput::Owned(sequence))
            .await
    }

    pub async fn find_primary_match_details_ref(
        &self,
        sequence: &[LocalBlockHash],
    ) -> Result<MatchDetails, KvRouterError> {
        self.lookup_pipeline()
            .find_primary_match_details(HashInput::Borrowed(sequence))
            .await
    }

    /// Device match details plus per-tier hits, with copy-source chain retention
    /// disabled. Use [`Indexer::find_tiered_matches_with_options`] to request
    /// retention through the capability-gated variant.
    pub async fn find_matches_by_tier(
        &self,
        sequence: Vec<LocalBlockHash>,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        self.find_matches_by_tier_with_options(sequence, LowerTierQueryOptions::default())
            .await
    }

    pub async fn find_matches_by_tier_with_options(
        &self,
        sequence: Vec<LocalBlockHash>,
        lower_tier_options: LowerTierQueryOptions,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        self.find_matches_by_tier_with_limit(sequence, lower_tier_options, None)
            .await
    }

    /// [`Self::find_matches_by_tier_with_options`] for a request whose engine
    /// can reuse at most `max_reusable_blocks` blocks: its prefix lookup
    /// excludes the final prompt token. The limit caps hybrid workers only.
    pub async fn find_matches_by_tier_with_limit(
        &self,
        sequence: Vec<LocalBlockHash>,
        lower_tier_options: LowerTierQueryOptions,
        max_reusable_blocks: Option<usize>,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        self.lookup_pipeline()
            .find_matches_by_tier(
                HashInput::Owned(sequence),
                lower_tier_options,
                max_reusable_blocks,
            )
            .await
    }

    pub async fn find_matches_by_tier_ref_with_options(
        &self,
        sequence: &[LocalBlockHash],
        lower_tier_options: LowerTierQueryOptions,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        self.find_matches_by_tier_ref_with_limit(sequence, lower_tier_options, None)
            .await
    }

    /// Borrowed variant of [`Self::find_matches_by_tier_with_limit`].
    pub async fn find_matches_by_tier_ref_with_limit(
        &self,
        sequence: &[LocalBlockHash],
        lower_tier_options: LowerTierQueryOptions,
        max_reusable_blocks: Option<usize>,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        self.lookup_pipeline()
            .find_matches_by_tier(
                HashInput::Borrowed(sequence),
                lower_tier_options,
                max_reusable_blocks,
            )
            .await
    }

    /// Tiered matches from the primary and lower tiers only (no side overlay).
    pub async fn find_primary_matches_by_tier(
        &self,
        sequence: Vec<LocalBlockHash>,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        self.lookup_pipeline()
            .find_primary_matches_by_tier(HashInput::Owned(sequence), None)
            .await
    }
}

impl Indexer {
    pub async fn find_primary_match_details_with_limit(
        &self,
        sequence: Vec<LocalBlockHash>,
        max_blocks: Option<usize>,
    ) -> Result<MatchDetails, KvRouterError> {
        self.lookup_pipeline()
            .primary_device(HashInput::Owned(sequence), false, max_blocks, false)
            .await
    }
    pub async fn find_primary_matches_by_tier_with_limit(
        &self,
        sequence: Vec<LocalBlockHash>,
        max_blocks: Option<usize>,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        self.lookup_pipeline()
            .find_primary_matches_by_tier(HashInput::Owned(sequence), max_blocks)
            .await
    }
}

impl<'a> LookupPipeline<'a> {
    fn group_residency(&self) -> Option<&'a KvCacheGroupResidency> {
        self.recurrent_layouts
            .filter(|residency| residency.is_active())
    }

    /// The evaluator of a lookup that awaits. It is boxed: a lookup's future
    /// is nested in every request's future, and it would hold the evaluator
    /// by value once for each future that passes it on.
    fn evaluator(
        residency: &KvCacheGroupResidency,
        max_blocks: Option<usize>,
    ) -> Box<HybridPrefixEvaluator> {
        Box::new(HybridPrefixEvaluator::new(residency, max_blocks))
    }

    /// The request's block hashes when its device match includes
    /// predict-on-route scores, for crediting predicted checkpoints.
    fn predicted_request<'s>(
        &self,
        sequence: &'s HashInput<'_>,
        with_side: bool,
    ) -> Option<&'s [LocalBlockHash]> {
        if with_side && self.side.is_some() {
            Some(sequence.as_slice())
        } else {
            None
        }
    }

    /// Merge the side indexer's scores into a match that no evaluator caps
    /// afterwards: a remote primary's, or a local one's with no hybrid
    /// worker. A hybrid worker keeps the score the primary confirmed. The
    /// side indexer does not know its checkpoints, so its score neither
    /// raises that worker nor adds it. `raised` collects each worker the side
    /// scores raise, with its confirmed score.
    async fn merge_side(
        &self,
        primary: MatchDetails,
        sequence: HashInput<'_>,
        raised: Option<&mut Vec<(WorkerWithDpRank, u32)>>,
    ) -> MatchDetails {
        let Some(side) = self.side else {
            return primary;
        };
        match side.find_matches_input(sequence).await {
            Ok(side_scores) => {
                // One registry load for the whole merge.
                let hybrid = self
                    .group_residency()
                    .map(KvCacheGroupResidency::known_worker_read);
                merge_overlap_scores(
                    primary,
                    side_scores,
                    |worker| {
                        hybrid
                            .as_ref()
                            .is_some_and(|known| known.filter_bit(worker).is_some())
                    },
                    raised,
                )
            }
            Err(error) => {
                tracing::warn!(
                    error = %error,
                    "predict-on-route side indexer query failed; using primary only"
                );
                primary
            }
        }
    }

    /// Merge the side indexer's scores while `evaluator` still holds its
    /// view of the checkpoint table. A single-thread side indexer answers
    /// from its own thread, so the view gives up its registry guard first.
    async fn merge_side_before_caps(
        &self,
        raw: MatchDetails,
        sequence: &[LocalBlockHash],
        evaluator: &mut HybridPrefixEvaluator,
        raised: Option<&mut Vec<(WorkerWithDpRank, u32)>>,
    ) -> MatchDetails {
        if matches!(self.side, Some(SideIndexer::KvIndexer(_))) {
            evaluator.release_guard();
        }
        merge_side_or_warn(self.side, raw, HashInput::Borrowed(sequence), raised).await
    }

    /// Keep the dense workers among `raised`: the evaluator credits a hybrid
    /// worker's lower tiers itself, from its checkpoints.
    fn dense_only(&self, raised: &mut Vec<(WorkerWithDpRank, u32)>) {
        if raised.is_empty() {
            return;
        }
        let Some(known) = self
            .group_residency()
            .map(KvCacheGroupResidency::known_worker_read)
        else {
            return;
        };
        raised.retain(|(worker, _)| known.filter_bit(*worker).is_none());
    }

    async fn find_match_details(
        &self,
        sequence: HashInput<'_>,
    ) -> Result<MatchDetails, KvRouterError> {
        if self.side.is_none() && self.group_residency().is_none() {
            return self.primary.find_match_details_owned(sequence).await;
        }
        self.primary_device(sequence, false, None, true).await
    }

    async fn primary_device(
        &self,
        sequence: HashInput<'_>,
        retain: bool,
        max_blocks: Option<usize>,
        with_side: bool,
    ) -> Result<MatchDetails, KvRouterError> {
        let merges_side = with_side && self.side.is_some();
        let residency = self.group_residency().filter(|_| self.lower_tier.is_some());
        if !merges_side
            && let Some(residency) = residency
            && let Some(details) = self
                .primary
                .find_forward_device(&sequence, retain, max_blocks, residency)
        {
            return Ok(details);
        }
        let mut details = if let Some(residency) = residency {
            let mut evaluator = Self::evaluator(residency, max_blocks);
            evaluator.reserve_blocks(sequence.as_slice().len());
            // After the walk the hashes are read by the side merge and, for
            // predicted checkpoints, by the evaluator. Without a side merge
            // the primary takes the caller's vector: a primary on another
            // thread would copy a borrowed one.
            let (walk, kept) = if merges_side {
                (HashInput::Borrowed(sequence.as_slice()), Some(&sequence))
            } else {
                (sequence, None)
            };
            let (mut raw, mut evaluator) =
                self.primary.find_observed(walk, retain, evaluator).await?;
            evaluator.prepare_device(&raw);
            if let Some(sequence) = kept {
                raw = self
                    .merge_side_before_caps(raw, sequence.as_slice(), &mut evaluator, None)
                    .await;
            }
            evaluator.finish_with_request(
                &mut raw,
                &mut Default::default(),
                &Default::default(),
                kept.map(HashInput::as_slice),
            );
            raw
        } else if merges_side {
            // As on main: the primary borrows the hashes, and the side merge,
            // their last reader, takes the vector.
            let raw = self
                .primary
                .find_match_details_retained_with_options(
                    HashInput::Borrowed(sequence.as_slice()),
                    retain,
                    max_blocks,
                )
                .await?;
            self.merge_side(raw, sequence, None).await
        } else {
            self.primary
                .find_match_details_retained_with_options(sequence, retain, max_blocks)
                .await?
        };
        if !retain {
            details.kv_transfer_candidates = None;
        }
        Ok(details)
    }

    async fn find_primary_match_details(
        &self,
        sequence: HashInput<'_>,
    ) -> Result<MatchDetails, KvRouterError> {
        if self.group_residency().is_none() {
            return self.primary.find_match_details_owned(sequence).await;
        }
        self.primary_device(sequence, false, None, false).await
    }

    async fn local_tiered(
        &self,
        sequence: HashInput<'_>,
        options: LowerTierQueryOptions,
        max_blocks: Option<usize>,
        with_side: bool,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        let Some(lower_tier) = self.lower_tier else {
            return Ok(TieredMatchDetails::default());
        };
        let (mut device, lower) = if let Some(residency) = self.group_residency() {
            // One read of the tier list: a tier created during this lookup is
            // seen by the next one.
            let no_lower_tier = lower_tier.is_empty();
            if no_lower_tier
                && (!with_side || self.side.is_none())
                && let Some(device) = self.primary.find_forward_device(
                    &sequence,
                    options.retain_kv_transfer_chain,
                    max_blocks,
                    residency,
                )
            {
                return Ok(TieredMatchDetails {
                    device,
                    lower_tier: Default::default(),
                });
            }
            let mut evaluator = Self::evaluator(residency, max_blocks);
            evaluator.reserve_blocks(sequence.as_slice().len());
            let (mut raw, mut evaluator) = self
                .primary
                .find_observed(
                    HashInput::Borrowed(sequence.as_slice()),
                    options.retain_kv_transfer_chain,
                    evaluator,
                )
                .await?;
            let (mut lower, snapshot) = if no_lower_tier {
                evaluator.prepare_device(&raw);
                (Default::default(), None)
            } else {
                let continuations = evaluator.device_continuations(&raw);
                let snapshot = lower_tier.routing_snapshot();
                let lower = query_lower_tiers_with_hybrid(
                    lower_tier,
                    sequence.as_slice(),
                    continuations,
                    raw.kv_transfer_candidates.as_ref(),
                    options,
                    snapshot.clone(),
                    &mut evaluator,
                );
                (lower, Some(snapshot))
            };
            let mut raised = Vec::new();
            if with_side {
                raw = self
                    .merge_side_before_caps(
                        raw,
                        sequence.as_slice(),
                        &mut evaluator,
                        Some(&mut raised),
                    )
                    .await;
            }
            evaluator.finish_with_request(
                &mut raw,
                &mut lower,
                snapshot.as_deref().unwrap_or(&Default::default()),
                self.predicted_request(&sequence, with_side),
            );
            self.dense_only(&mut raised);
            credit_lower_tiers_past_device(&raw, &raised, &mut lower);
            (raw, lower)
        } else {
            let mut raw = self
                .primary
                .find_match_details_retained_with_options(
                    HashInput::Borrowed(sequence.as_slice()),
                    options.retain_kv_transfer_chain,
                    max_blocks,
                )
                .await?;
            let mut lower =
                query_lower_tiers_with_options(lower_tier, sequence.as_slice(), &raw, options);
            if with_side {
                // The side merge is the last reader: it takes the vector.
                let mut raised = Vec::new();
                raw = self.merge_side(raw, sequence, Some(&mut raised)).await;
                credit_lower_tiers_past_device(&raw, &raised, &mut lower);
            }
            (raw, lower)
        };
        if !options.retain_kv_transfer_chain {
            device.kv_transfer_candidates = None;
        }
        Ok(TieredMatchDetails {
            device,
            lower_tier: lower,
        })
    }

    async fn find_matches_by_tier(
        &self,
        sequence: HashInput<'_>,
        options: LowerTierQueryOptions,
        max_blocks: Option<usize>,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        match self.primary {
            PrimaryLookup::KvIndexer(_) | PrimaryLookup::Concurrent(_) => {
                self.local_tiered(sequence, options, max_blocks, true).await
            }
            PrimaryLookup::Remote(primary) => {
                // Only the side merge reads the hashes after the query.
                let (query, kept) = if self.side.is_some() {
                    (sequence.clone_for_boundary(), Some(sequence))
                } else {
                    (sequence.into_owned_at_boundary(), None)
                };
                let mut tiered = primary
                    .find_matches_by_tier_with_limit(query, false, max_blocks)
                    .await
                    .map_err(|error| {
                        tracing::warn!(%error, "Remote indexer tiered query failed");
                        KvRouterError::IndexerOffline
                    })?;
                if let Some(sequence) = kept {
                    let mut raised = Vec::new();
                    tiered.device = self
                        .merge_side(tiered.device, sequence, Some(&mut raised))
                        .await;
                    credit_lower_tiers_past_device(&tiered.device, &raised, &mut tiered.lower_tier);
                }
                Ok(tiered)
            }
            PrimaryLookup::None => Ok(TieredMatchDetails::default()),
        }
    }

    async fn find_primary_matches_by_tier(
        &self,
        sequence: HashInput<'_>,
        max_blocks: Option<usize>,
    ) -> Result<TieredMatchDetails, KvRouterError> {
        match self.primary {
            PrimaryLookup::KvIndexer(_) | PrimaryLookup::Concurrent(_) => {
                self.local_tiered(
                    sequence,
                    LowerTierQueryOptions::default(),
                    max_blocks,
                    false,
                )
                .await
            }
            PrimaryLookup::Remote(primary) => primary
                .find_matches_by_tier_with_limit(
                    sequence.into_owned_at_boundary(),
                    false,
                    max_blocks,
                )
                .await
                .map_err(|error| {
                    tracing::warn!(%error, "Remote indexer tiered query failed");
                    KvRouterError::IndexerOffline
                }),
            PrimaryLookup::None => Ok(TieredMatchDetails::default()),
        }
    }
}

impl<'a> PrimaryLookup<'a> {
    fn find_forward_device(
        &self,
        sequence: &HashInput<'_>,
        retain: bool,
        max_blocks: Option<usize>,
        residency: &KvCacheGroupResidency,
    ) -> Option<MatchDetails> {
        let Self::Concurrent(primary) = self else {
            return None;
        };
        let mut evaluator = ForwardDeviceEvaluator::new(residency, max_blocks);
        evaluator.reserve_blocks(sequence.as_slice().len());
        let mut details = primary.backend().find_match_details_impl_with_observer(
            sequence.as_slice(),
            false,
            retain,
            &mut evaluator,
        );
        evaluator.finish(&mut details);
        Some(details)
    }

    /// A single-thread primary sends the hashes to its thread, so it takes
    /// them by value: an owned vector moves and a borrowed one is copied.
    async fn find_observed(
        &self,
        sequence: HashInput<'_>,
        retain: bool,
        mut evaluator: Box<HybridPrefixEvaluator>,
    ) -> Result<(MatchDetails, Box<HybridPrefixEvaluator>), KvRouterError> {
        match self {
            Self::KvIndexer(primary) => {
                // The evaluator crosses to the indexer's thread and back.
                evaluator.release_guard();
                primary
                    .find_match_details_with_observer(
                        sequence.into_owned_at_boundary(),
                        retain,
                        evaluator,
                    )
                    .await
            }
            Self::Concurrent(primary) => {
                let details = primary.backend().find_match_details_impl_with_observer(
                    sequence.as_slice(),
                    false,
                    retain,
                    &mut *evaluator,
                );
                Ok((details, evaluator))
            }
            // Only a local primary walks its own tree. A remote one applies
            // the checkpoints on its side and never reaches this.
            Self::Remote(_) | Self::None => Err(KvRouterError::Unsupported(
                "checkpoint evidence is collected by a local primary only".to_string(),
            )),
        }
    }

    async fn find_match_details_owned(
        &self,
        sequence: HashInput<'_>,
    ) -> Result<MatchDetails, KvRouterError> {
        match self {
            Self::KvIndexer(primary) => {
                primary
                    .find_match_details(sequence.into_owned_at_boundary())
                    .await
            }
            Self::Concurrent(primary) => Ok(primary
                .backend()
                .find_match_details_impl(sequence.as_slice(), false)),
            Self::Remote(primary) => primary
                .find_matches_by_tier(sequence.into_owned_at_boundary(), true)
                .await
                .map(|tiered| tiered.device)
                .map_err(|error| {
                    tracing::warn!(%error, "Remote indexer query failed");
                    KvRouterError::IndexerOffline
                }),
            Self::None => Ok(MatchDetails::default()),
        }
    }

    /// A single-thread or remote primary takes the hashes by value: an owned
    /// vector moves and a borrowed one is copied.
    async fn find_match_details_retained_with_options(
        &self,
        sequence: HashInput<'_>,
        retain_kv_transfer_chain: bool,
        max_blocks: Option<usize>,
    ) -> Result<MatchDetails, KvRouterError> {
        let primary_details = match self {
            Self::KvIndexer(primary) => {
                primary
                    .find_match_details_with_options(
                        sequence.into_owned_at_boundary(),
                        retain_kv_transfer_chain,
                    )
                    .await?
            }
            Self::Concurrent(primary) => primary.backend().find_match_details_impl_with_options(
                sequence.as_slice(),
                false,
                retain_kv_transfer_chain,
            ),
            Self::Remote(primary) => {
                let tiered = primary
                    .find_matches_by_tier_with_limit(
                        sequence.into_owned_at_boundary(),
                        true,
                        max_blocks,
                    )
                    .await
                    .map_err(|e| {
                        tracing::warn!(error = %e, "Remote indexer query failed");
                        KvRouterError::IndexerOffline
                    })?;
                tiered.device
            }
            Self::None => return Ok(MatchDetails::new()),
        };

        Ok(primary_details)
    }
}

/// Merge a side-indexer's `OverlapScores` into the primary's `MatchDetails`
/// by taking the per-worker max overlap. The side indexer covers the window
/// before the engine's first KV event arrives; for workers it knows about,
/// we use whichever indexer saw the longer prefix. `last_matched_hashes`,
/// `frequencies`, and `tree_sizes` come from the primary -- the side
/// indexer's short-TTL view isn't meaningful for those signals.
///
/// IMPORTANT: the returned `MatchDetails` is no longer guaranteed to satisfy
/// `overlap_scores.scores` <-> `last_matched_hashes` lockstep. Side-only
/// workers gain a score with no paired hash by design. The result is safe
/// for scheduling / cache-hit signal but MUST NOT be used to seed
/// `query_lower_tiers_with_options`, which assumes the lockstep invariant. The local
/// arm of `find_matches_by_tier` enforces this by running the lower-tier
/// query against primary-only `MatchDetails` before merging side scores.
///
/// A worker that `keeps_confirmed` names takes nothing from the side scores.
/// `raised` collects each worker whose score the side scores raise, with its
/// confirmed score (0 for a side-only worker).
fn merge_overlap_scores(
    mut primary: MatchDetails,
    side: OverlapScores,
    keeps_confirmed: impl Fn(WorkerWithDpRank) -> bool,
    mut raised: Option<&mut Vec<(WorkerWithDpRank, u32)>>,
) -> MatchDetails {
    for (worker, side_score) in side.scores {
        if keeps_confirmed(worker) {
            continue;
        }
        let score = primary.overlap_scores.scores.entry(worker).or_insert(0);
        if side_score > *score {
            if let Some(raised) = raised.as_deref_mut() {
                raised.push((worker, *score));
            }
            *score = side_score;
        }
    }
    primary
}

/// Credit each raised worker's lower-tier hits only past its merged device
/// score, so that no block counts on two tiers. A dense worker's lower-tier
/// walk starts where its confirmed device match ends, and each tier continues
/// where the one before it ended. When the side merge raises the device score
/// past that point, the blocks in between would otherwise count twice: once as
/// predicted device blocks and again as lower-tier hits. `raised` holds each
/// raised worker's confirmed device score; a hybrid worker's tiers are cut by
/// its checkpoints instead and must not be in it.
fn credit_lower_tiers_past_device(
    device: &MatchDetails,
    raised: &[(WorkerWithDpRank, u32)],
    lower: &mut HashMap<StorageTier, LowerTierMatchDetails>,
) {
    if lower.is_empty() {
        return;
    }
    for &(worker, confirmed) in raised {
        let Some(&merged) = device.overlap_scores.scores.get(&worker) else {
            continue;
        };
        let merged = merged as usize;
        let mut walked_to = confirmed as usize;
        for tier in lower_tier_query_order() {
            let Some(hits) = lower
                .get_mut(&tier)
                .and_then(|details| details.hits.get_mut(&worker))
            else {
                continue;
            };
            let walked_from = walked_to;
            walked_to += *hits;
            *hits = walked_to.saturating_sub(walked_from.max(merged));
        }
    }
}

/// Query the predict-on-route side indexer (if present) and merge its scores
/// into the primary device match details. Side scores never feed lower-tier
/// or shared-cache scoring. On query error, log a warning and return `primary`
/// unchanged so the caller still has a usable scheduling signal. See
/// [`merge_overlap_scores`] for the lockstep caveat on the returned shape.
///
/// The lower-tier walk is seeded from the primary-only depth, so a caller that
/// combines the merged device scores with lower-tier hits passes `raised` and
/// then credits those hits only past the merged scores
/// ([`credit_lower_tiers_past_device`]). Otherwise a returning prompt whose
/// prefix the side indexer predicts on Device and the engine also holds in
/// host memory is counted on both tiers.
pub(super) async fn merge_side_or_warn(
    side: Option<&SideIndexer>,
    primary: MatchDetails,
    sequence: HashInput<'_>,
    raised: Option<&mut Vec<(WorkerWithDpRank, u32)>>,
) -> MatchDetails {
    let Some(side) = side else {
        return primary;
    };
    match side.find_matches_input(sequence).await {
        Ok(side_scores) => merge_overlap_scores(primary, side_scores, |_| false, raised),
        Err(error) => {
            tracing::warn!(
                error = %error,
                "predict-on-route side indexer query failed; using primary only"
            );
            primary
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ForwardDeviceEvaluator, HybridPrefixEvaluator};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use tokio_util::sync::CancellationToken;

    use crate::backend::Indexer;
    use crate::backend::test_util::store_event;
    use crate::prelude::{
        BlockHashOptions, LocalBlockHash, StorageTier, TokensWithHashes, WorkerWithDpRank,
        compute_block_hash_for_seq, compute_seq_hash_for_block,
    };
    use crate::testing::recurrent_store as checkpoint;
    use crate::{
        ConcurrentRadixTreeCompressed, KvIndexer, KvIndexerInterface, KvIndexerMetrics,
        RoutingDecisionHashes, ThreadPoolIndexer, pruning::PruneConfig,
    };
    use crate::{LowerTierIndexers, LowerTierQueryOptions};

    fn make_test_indexer() -> Indexer {
        Indexer::Single {
            primary: KvIndexer::new(
                CancellationToken::new(),
                4,
                Arc::new(KvIndexerMetrics::new_unregistered()),
            ),
            lower_tier: LowerTierIndexers::new(1, 4),
            approx: None,
            primary_records_routing_decisions: false,
            session_updates: None,
        }
    }

    fn make_test_concurrent_indexer() -> Indexer {
        Indexer::Concurrent {
            primary: Arc::new(ThreadPoolIndexer::new(
                ConcurrentRadixTreeCompressed::new(),
                2,
                4,
            )),
            lower_tier: LowerTierIndexers::new(2, 4),
            approx: None,
            primary_records_routing_decisions: false,
            session_updates: None,
        }
    }

    fn make_test_concurrent_approx_indexer() -> Indexer {
        Indexer::Concurrent {
            primary: Arc::new(ThreadPoolIndexer::new_with_pruning(
                ConcurrentRadixTreeCompressed::new(),
                2,
                4,
                PruneConfig {
                    ttl: Duration::from_secs(60),
                },
            )),
            lower_tier: LowerTierIndexers::new(2, 4),
            approx: None,
            primary_records_routing_decisions: true,
            session_updates: None,
        }
    }

    #[test]
    fn router_hint_chain_retention_requires_event_driven_primary() {
        assert!(make_test_indexer().supports_kv_transfer_chain_retention());
        assert!(make_test_concurrent_indexer().supports_kv_transfer_chain_retention());
        assert!(!make_test_concurrent_approx_indexer().supports_kv_transfer_chain_retention());
        assert!(!Indexer::None.supports_kv_transfer_chain_retention());
    }

    async fn flush_indexer(indexer: &Indexer) {
        match indexer {
            Indexer::Single {
                primary,
                lower_tier,
                ..
            } => {
                lower_tier.checkpoint_lanes().flush().await.unwrap();
                let _ = primary.flush().await;
                for indexer in lower_tier.all() {
                    let _ = indexer.dump_events().await.unwrap();
                }
            }
            Indexer::Concurrent {
                primary,
                lower_tier,
                ..
            } => {
                lower_tier.checkpoint_lanes().flush().await.unwrap();
                primary.flush().await;
                for indexer in lower_tier.all() {
                    let _ = indexer.dump_events().await.unwrap();
                }
            }
            Indexer::Remote { .. } | Indexer::None => {}
        }
    }

    #[tokio::test]
    async fn forward_presence_matches_general_evaluator_and_observes_cleared_state() {
        for missing in [false, true] {
            let indexer = make_test_concurrent_indexer();
            let sequence: Vec<_> = [11, 12, 13].into_iter().map(LocalBlockHash).collect();
            let chain = compute_seq_hash_for_block(&sequence);
            let workers = [WorkerWithDpRank::new(1, 0), WorkerWithDpRank::new(2, 0)];
            // Declare every layout before storing the common checkpoint.
            for worker in workers {
                indexer.declare_recurrent_layout(worker);
            }
            for worker in workers {
                indexer
                    .try_apply_event(store_event(
                        worker.worker_id,
                        0,
                        1,
                        &[],
                        &[11, 12, 13],
                        StorageTier::Device,
                    ))
                    .await
                    .unwrap();
                let hash = if missing && worker == workers[1] {
                    chain[1]
                } else {
                    chain[2]
                };
                indexer
                    .try_apply_event(checkpoint(worker, StorageTier::Device, hash))
                    .await
                    .unwrap();
            }
            flush_indexer(&indexer).await;
            let Indexer::Concurrent {
                primary,
                lower_tier,
                ..
            } = &indexer
            else {
                unreachable!()
            };
            let mut evaluator = HybridPrefixEvaluator::new(lower_tier.group_residency(), None);
            let mut expected = primary.backend().find_match_details_impl_with_observer(
                &sequence,
                false,
                true,
                &mut evaluator,
            );
            evaluator.prepare_device(&expected);
            evaluator.finish(&mut expected, &mut Default::default(), &Default::default());
            let actual = indexer
                .find_matches_by_tier_with_options(
                    sequence.clone(),
                    LowerTierQueryOptions {
                        retain_kv_transfer_chain: true,
                    },
                )
                .await
                .unwrap()
                .device;
            assert_eq!(actual.overlap_scores.scores, expected.overlap_scores.scores);
            assert_eq!(actual.last_matched_hashes, expected.last_matched_hashes);
            assert_eq!(
                actual.kv_transfer_candidates,
                expected.kv_transfer_candidates
            );
            if !missing {
                lower_tier.group_residency().clear_worker(workers[0]);
                let mut observer = ForwardDeviceEvaluator::new(lower_tier.group_residency(), None);
                let mut after_clear = primary.backend().find_match_details_impl_with_observer(
                    &sequence,
                    false,
                    false,
                    &mut observer,
                );
                observer.finish(&mut after_clear);
                assert!(!after_clear.overlap_scores.scores.contains_key(&workers[0]));
            }
        }
    }

    #[tokio::test]
    async fn bounded_forward_presence_matches_general_caps_and_keeps_dense_coverage() {
        for with_dense_worker in [false, true] {
            let indexer = make_test_concurrent_indexer();
            let sequence: Vec<_> = [11, 12, 13].into_iter().map(LocalBlockHash).collect();
            let chain = compute_seq_hash_for_block(&sequence);
            for id in [1, 2] {
                indexer.declare_recurrent_layout(WorkerWithDpRank::new(id, 0));
            }
            for id in 1..=if with_dense_worker { 3 } else { 2 } {
                indexer
                    .try_apply_event(store_event(
                        id,
                        0,
                        1,
                        &[],
                        &[11, 12, 13],
                        StorageTier::Device,
                    ))
                    .await
                    .unwrap();
                if id != 3 {
                    for &hash in &chain {
                        indexer
                            .try_apply_event(checkpoint(
                                WorkerWithDpRank::new(id, 0),
                                StorageTier::Device,
                                hash,
                            ))
                            .await
                            .unwrap();
                    }
                }
            }
            flush_indexer(&indexer).await;
            let Indexer::Concurrent {
                primary,
                lower_tier,
                ..
            } = &indexer
            else {
                unreachable!()
            };
            for limit in [Some(0), Some(1), Some(2), Some(3), Some(8), None] {
                let mut evaluator = HybridPrefixEvaluator::new(lower_tier.group_residency(), limit);
                let mut expected = primary.backend().find_match_details_impl_with_observer(
                    &sequence,
                    false,
                    true,
                    &mut evaluator,
                );
                evaluator.prepare_device(&expected);
                evaluator.finish(&mut expected, &mut Default::default(), &Default::default());
                let actual = indexer
                    .find_matches_by_tier_with_limit(
                        sequence.clone(),
                        LowerTierQueryOptions {
                            retain_kv_transfer_chain: true,
                        },
                        limit,
                    )
                    .await
                    .unwrap()
                    .device;
                assert_eq!(
                    actual.overlap_scores.scores, expected.overlap_scores.scores,
                    "dense={with_dense_worker}, limit={limit:?}"
                );
                assert_eq!(actual.last_matched_hashes, expected.last_matched_hashes);
                assert_eq!(
                    actual.kv_transfer_candidates,
                    expected.kv_transfer_candidates
                );
                // The lookup that answers a remote query gives the same scores.
                let served = indexer
                    .find_primary_matches_by_tier_with_limit(sequence.clone(), limit)
                    .await
                    .unwrap()
                    .device;
                assert_eq!(
                    served.overlap_scores.scores, expected.overlap_scores.scores,
                    "dense={with_dense_worker}, limit={limit:?}"
                );
                if with_dense_worker {
                    assert_eq!(
                        actual
                            .overlap_scores
                            .scores
                            .get(&WorkerWithDpRank::new(3, 0)),
                        Some(&3)
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn device_only_hints_match_with_and_without_an_allocated_empty_lower_tier() {
        let worker = WorkerWithDpRank::new(7, 0);
        let sequence: Vec<_> = [11, 12, 13].into_iter().map(LocalBlockHash).collect();
        let chain = compute_seq_hash_for_block(&sequence);
        for concurrent in [false, true] {
            for allocated in [false, true] {
                let indexer = if concurrent {
                    make_test_concurrent_indexer()
                } else {
                    make_test_indexer()
                };
                indexer.declare_recurrent_layout(worker);
                indexer
                    .try_apply_event(store_event(
                        7,
                        0,
                        1,
                        &[],
                        &[11, 12, 13],
                        StorageTier::Device,
                    ))
                    .await
                    .unwrap();
                indexer
                    .try_apply_event(checkpoint(worker, StorageTier::Device, chain[1]))
                    .await
                    .unwrap();
                if allocated {
                    match &indexer {
                        Indexer::Single { lower_tier, .. }
                        | Indexer::Concurrent { lower_tier, .. } => {
                            lower_tier.get_or_create(StorageTier::HostPinned);
                        }
                        _ => unreachable!(),
                    }
                }
                flush_indexer(&indexer).await;

                let result = indexer
                    .find_matches_by_tier_with_options(
                        sequence.clone(),
                        LowerTierQueryOptions {
                            retain_kv_transfer_chain: true,
                        },
                    )
                    .await
                    .unwrap();
                assert_eq!(result.device.overlap_scores.scores.get(&worker), Some(&2));
                assert_eq!(
                    result.device.last_matched_hashes.get(&worker),
                    Some(&crate::prelude::ExternalSequenceBlockHash(chain[1]))
                );
                assert!(
                    result
                        .lower_tier
                        .values()
                        .all(|details| details.hits.values().all(|hits| *hits == 0))
                );
                let hints = result.kv_transfer_candidates().unwrap();
                assert_eq!(
                    hints.block_hashes,
                    chain[..2]
                        .iter()
                        .copied()
                        .map(crate::prelude::ExternalSequenceBlockHash)
                        .collect::<Vec<_>>()
                );
                assert_eq!(hints.owner_prefix_blocks, vec![(worker.into(), 2)]);
            }
        }
    }

    #[tokio::test]
    async fn hybrid_cumulative_cut_uses_one_boundary_for_host_and_disk() {
        for disk_fills_gap in [false, true] {
            let indexer = make_test_indexer();
            let worker = WorkerWithDpRank::new(7, 0);
            let sequence: Vec<_> = [11, 12, 13, 14, 15]
                .into_iter()
                .map(LocalBlockHash)
                .collect();
            let chain = compute_seq_hash_for_block(&sequence);
            indexer
                .try_apply_event(store_event(7, 0, 1, &[], &[11, 12], StorageTier::Device))
                .await
                .unwrap();
            indexer
                .try_apply_event(store_event(
                    7,
                    0,
                    2,
                    &[11, 12],
                    &[13, 14],
                    StorageTier::HostPinned,
                ))
                .await
                .unwrap();
            indexer
                .try_apply_event(store_event(
                    7,
                    0,
                    3,
                    &[11, 12, 13, 14],
                    &[15],
                    StorageTier::Disk,
                ))
                .await
                .unwrap();
            for (tier, pos) in [
                (StorageTier::Device, 1),
                (StorageTier::HostPinned, 2),
                (StorageTier::Disk, 4),
            ] {
                indexer
                    .try_apply_event(checkpoint(
                        worker,
                        tier,
                        if tier == StorageTier::Disk && !disk_fills_gap {
                            0xdead
                        } else {
                            chain[pos]
                        },
                    ))
                    .await
                    .unwrap();
            }
            flush_indexer(&indexer).await;
            let result = indexer
                .find_tiered_matches_with_options(
                    sequence,
                    LowerTierQueryOptions {
                        retain_kv_transfer_chain: true,
                    },
                )
                .await
                .unwrap();
            let candidates = result
                .kv_transfer_candidates()
                .expect("host hints retained");
            assert!(
                candidates
                    .owner_prefix_blocks
                    .iter()
                    .all(|(_, blocks)| *blocks <= 3),
                "host-only hints need a host checkpoint"
            );
            assert!(
                candidates
                    .source_intervals
                    .iter()
                    .all(|interval| interval.end <= 3)
            );
            assert_eq!(result.device.overlap_scores.scores[&worker], 2);
            assert_eq!(
                result.lower_tier[&StorageTier::HostPinned].hits[&worker],
                if disk_fills_gap { 2 } else { 1 }
            );
            assert_eq!(
                result.lower_tier[&StorageTier::Disk]
                    .hits
                    .get(&worker)
                    .copied()
                    .unwrap_or(0),
                if disk_fills_gap { 1 } else { 0 }
            );
        }
    }

    #[tokio::test]
    async fn cpu_checkpoint_does_not_grant_device_credit_and_prompt_limit_survives_wrappers() {
        let indexer = make_test_indexer();
        let worker = WorkerWithDpRank::new(7, 0);
        let sequence: Vec<_> = [11, 12, 13].into_iter().map(LocalBlockHash).collect();
        let chain = compute_seq_hash_for_block(&sequence);
        for tier in [StorageTier::Device, StorageTier::HostPinned] {
            indexer
                .try_apply_event(store_event(7, 0, 1, &[], &[11, 12, 13], tier))
                .await
                .unwrap();
        }
        indexer.declare_recurrent_layout(worker);
        for hash in [chain[1], chain[2]] {
            indexer
                .try_apply_event(checkpoint(worker, StorageTier::HostPinned, hash))
                .await
                .unwrap();
        }
        flush_indexer(&indexer).await;
        let uncapped = indexer.find_tiered_matches(sequence.clone()).await.unwrap();
        assert!(!uncapped.device.overlap_scores.scores.contains_key(&worker));
        assert_eq!(
            uncapped.lower_tier[&StorageTier::HostPinned].hits[&worker],
            3
        );
        for retain in [false, true] {
            let result = indexer
                .find_tiered_matches_with_limit(
                    sequence.clone(),
                    LowerTierQueryOptions {
                        retain_kv_transfer_chain: retain,
                    },
                    Some(2),
                )
                .await
                .unwrap();
            assert!(!result.device.overlap_scores.scores.contains_key(&worker));
            assert_eq!(result.lower_tier[&StorageTier::HostPinned].hits[&worker], 2);
            if let Some(candidates) = result.kv_transfer_candidates() {
                assert!(
                    candidates
                        .owner_prefix_blocks
                        .iter()
                        .all(|(_, blocks)| *blocks <= 2)
                );
                assert!(
                    candidates
                        .source_intervals
                        .iter()
                        .all(|interval| interval.end <= 2)
                );
            }
        }
        indexer.reset_worker_dp_rank_and_wait(7, 0).await.unwrap();
        indexer
            .try_apply_event(store_event(
                7,
                0,
                9,
                &[],
                &[11, 12, 13],
                StorageTier::Device,
            ))
            .await
            .unwrap();
        flush_indexer(&indexer).await;
        assert!(
            !indexer
                .find_tiered_matches(sequence)
                .await
                .unwrap()
                .device
                .overlap_scores
                .scores
                .contains_key(&worker),
            "reset must preserve an empty hybrid layout"
        );
    }

    async fn assert_rank_reset_is_acknowledged(indexer: Indexer) {
        let reset_rank = WorkerWithDpRank::new(7, 0);
        let retained_rank = WorkerWithDpRank::new(7, 1);

        for dp_rank in [reset_rank.dp_rank, retained_rank.dp_rank] {
            indexer
                .try_apply_event(store_event(7, dp_rank, 1, &[], &[41], StorageTier::Device))
                .await
                .unwrap();
            indexer
                .try_apply_event(store_event(
                    7,
                    dp_rank,
                    2,
                    &[41],
                    &[42],
                    StorageTier::HostPinned,
                ))
                .await
                .unwrap();
        }
        flush_indexer(&indexer).await;

        indexer
            .reset_worker_dp_rank_and_wait(reset_rank.worker_id, reset_rank.dp_rank)
            .await
            .unwrap();

        let matches = indexer
            .find_matches_by_tier(vec![LocalBlockHash(41), LocalBlockHash(42)])
            .await
            .unwrap();
        assert!(
            !matches
                .device
                .overlap_scores
                .scores
                .contains_key(&reset_rank)
        );
        assert_eq!(
            matches.device.overlap_scores.scores.get(&retained_rank),
            Some(&1)
        );
        let host_hits = &matches
            .lower_tier
            .get(&StorageTier::HostPinned)
            .unwrap()
            .hits;
        assert!(!host_hits.contains_key(&reset_rank));
        assert_eq!(host_hits.get(&retained_rank), Some(&1));
    }

    #[tokio::test]
    async fn single_thread_rank_reset_waits_for_all_local_tiers() {
        assert_rank_reset_is_acknowledged(make_test_indexer()).await;
    }

    #[tokio::test]
    async fn concurrent_rank_reset_waits_for_all_local_tiers() {
        assert_rank_reset_is_acknowledged(make_test_concurrent_indexer()).await;
    }

    #[tokio::test]
    async fn tiered_query_chains_device_host_and_disk() {
        let indexer = make_test_indexer();
        let worker = WorkerWithDpRank::new(7, 0);

        indexer
            .try_apply_event(store_event(7, 0, 1, &[], &[11, 12], StorageTier::Device))
            .await
            .unwrap();
        indexer
            .try_apply_event(store_event(
                7,
                0,
                2,
                &[11, 12],
                &[13],
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();
        indexer
            .try_apply_event(store_event(
                7,
                0,
                3,
                &[11, 12, 13],
                &[14],
                StorageTier::Disk,
            ))
            .await
            .unwrap();
        flush_indexer(&indexer).await;

        let matches = indexer
            .find_matches_by_tier(vec![
                LocalBlockHash(11),
                LocalBlockHash(12),
                LocalBlockHash(13),
                LocalBlockHash(14),
            ])
            .await
            .unwrap();

        assert_eq!(matches.device.overlap_scores.scores.get(&worker), Some(&2));
        assert_eq!(
            matches
                .lower_tier
                .get(&StorageTier::HostPinned)
                .and_then(|tier| tier.hits.get(&worker)),
            Some(&1)
        );
        assert_eq!(
            matches
                .lower_tier
                .get(&StorageTier::Disk)
                .and_then(|tier| tier.hits.get(&worker)),
            Some(&1)
        );
    }

    #[tokio::test]
    async fn tiered_query_seeds_lower_tier_only_workers_without_affecting_device_scores() {
        let indexer = make_test_indexer();
        let device_worker = WorkerWithDpRank::new(10, 0);
        let host_only_worker = WorkerWithDpRank::new(20, 0);
        let disk_only_worker = WorkerWithDpRank::new(30, 0);

        indexer
            .try_apply_event(store_event(10, 0, 1, &[], &[21], StorageTier::Device))
            .await
            .unwrap();
        indexer
            .try_apply_event(store_event(20, 0, 2, &[], &[21], StorageTier::HostPinned))
            .await
            .unwrap();
        indexer
            .try_apply_event(store_event(30, 0, 3, &[], &[21], StorageTier::Disk))
            .await
            .unwrap();
        flush_indexer(&indexer).await;

        let matches = indexer
            .find_matches_by_tier(vec![LocalBlockHash(21)])
            .await
            .unwrap();

        assert_eq!(
            matches.device.overlap_scores.scores.get(&device_worker),
            Some(&1)
        );
        assert!(
            !matches
                .device
                .overlap_scores
                .scores
                .contains_key(&host_only_worker)
        );
        assert!(
            !matches
                .device
                .overlap_scores
                .scores
                .contains_key(&disk_only_worker)
        );

        assert_eq!(
            matches
                .lower_tier
                .get(&StorageTier::HostPinned)
                .and_then(|tier| tier.hits.get(&host_only_worker)),
            Some(&1)
        );
        assert_eq!(
            matches
                .lower_tier
                .get(&StorageTier::Disk)
                .and_then(|tier| tier.hits.get(&disk_only_worker)),
            Some(&1)
        );
    }

    #[tokio::test]
    async fn tiered_query_only_seeds_matching_root_workers() {
        let indexer = make_test_indexer();
        let matching_host_worker = WorkerWithDpRank::new(20, 0);
        let nonmatching_host_worker = WorkerWithDpRank::new(21, 0);

        indexer
            .try_apply_event(store_event(20, 0, 1, &[], &[31], StorageTier::HostPinned))
            .await
            .unwrap();
        indexer
            .try_apply_event(store_event(21, 0, 2, &[], &[32], StorageTier::HostPinned))
            .await
            .unwrap();
        flush_indexer(&indexer).await;

        let matches = indexer
            .find_matches_by_tier(vec![LocalBlockHash(31)])
            .await
            .unwrap();

        assert_eq!(
            matches
                .lower_tier
                .get(&StorageTier::HostPinned)
                .and_then(|tier| tier.hits.get(&matching_host_worker)),
            Some(&1)
        );
        assert!(
            !matches
                .lower_tier
                .get(&StorageTier::HostPinned)
                .is_some_and(|tier| tier.hits.contains_key(&nonmatching_host_worker))
        );
    }

    #[tokio::test]
    async fn concurrent_tiered_query_chains_device_and_lower_tier_matches() {
        let indexer = make_test_concurrent_indexer();
        let worker = WorkerWithDpRank::new(7, 0);

        indexer
            .try_apply_event(store_event(7, 0, 1, &[], &[11, 12], StorageTier::Device))
            .await
            .unwrap();
        indexer
            .try_apply_event(store_event(
                7,
                0,
                2,
                &[11, 12],
                &[13],
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();
        flush_indexer(&indexer).await;

        let matches = indexer
            .find_matches_by_tier(vec![
                LocalBlockHash(11),
                LocalBlockHash(12),
                LocalBlockHash(13),
            ])
            .await
            .unwrap();

        assert_eq!(matches.device.overlap_scores.scores.get(&worker), Some(&2));
        assert_eq!(
            matches
                .lower_tier
                .get(&StorageTier::HostPinned)
                .and_then(|tier| tier.hits.get(&worker)),
            Some(&1)
        );
    }

    #[tokio::test]
    async fn concurrent_records_precomputed_routing_hashes() {
        let indexer = make_test_concurrent_approx_indexer();
        assert!(indexer.records_routing_decisions());

        let worker = WorkerWithDpRank::new(7, 0);
        let local_hashes = vec![LocalBlockHash(91), LocalBlockHash(92)];
        let sequence_hashes = compute_seq_hash_for_block(&local_hashes);
        indexer
            .record_routing_decision_hashes(
                worker,
                RoutingDecisionHashes {
                    local_hashes: local_hashes.clone(),
                    sequence_hashes,
                },
            )
            .await
            .unwrap();
        flush_indexer(&indexer).await;

        let matches = indexer.find_matches_by_tier(local_hashes).await.unwrap();
        assert_eq!(matches.device.overlap_scores.scores.get(&worker), Some(&2));
    }

    #[tokio::test]
    async fn event_driven_primary_without_side_skips_route_recording() {
        let indexer = make_test_indexer();
        assert!(!indexer.records_routing_decisions());

        let worker = WorkerWithDpRank::new(7, 0);
        let tokens = vec![1, 2, 3, 4];
        let block_hashes = compute_block_hash_for_seq(&tokens, 4, BlockHashOptions::default());
        let mut tokens_with_hashes = TokensWithHashes::new(tokens, 4);

        indexer
            .process_routing_decision_for_request(&mut tokens_with_hashes, worker)
            .await
            .unwrap();
        flush_indexer(&indexer).await;

        let matches = indexer.find_matches_by_tier(block_hashes).await.unwrap();
        assert!(
            !matches.device.overlap_scores.scores.contains_key(&worker),
            "event-driven primary without side overlay should rely on KV events, not route-time writes"
        );
    }

    /// Predicted attention alone cannot lift confirmed recurrent credit: the
    /// overlay's blocks count only up to the worker's checkpoint, and not at
    /// all when its only checkpoint is off the prefix. The blocks are written
    /// past `record_hashed_routing_decision`, so no prediction covers them.
    #[tokio::test]
    async fn side_merge_does_not_lift_hybrid_worker_above_its_checkpoint() {
        let hybrid = WorkerWithDpRank::new(10, 0);
        let local = [11_u64, 12, 13];
        let block_hashes: Vec<LocalBlockHash> = local.iter().copied().map(LocalBlockHash).collect();
        let chain = compute_seq_hash_for_block(&block_hashes);
        // A checkpoint on the prefix at block one, then one off the prefix.
        for (checkpoint_hash, expected) in [(chain[0], Some(1)), (0xdead_beef, None)] {
            let primary = Arc::new(ThreadPoolIndexer::new(
                ConcurrentRadixTreeCompressed::new(),
                2,
                4,
            ));
            let side = Arc::new(ThreadPoolIndexer::new_with_pruning(
                ConcurrentRadixTreeCompressed::new(),
                1,
                4,
                PruneConfig {
                    ttl: Duration::from_secs(60),
                },
            ));
            let indexer = Indexer::Concurrent {
                primary,
                lower_tier: LowerTierIndexers::new(2, 4),
                approx: Some(super::SideIndexer::Concurrent(side.clone())),
                primary_records_routing_decisions: false,
                session_updates: None,
            };
            indexer
                .try_apply_event(store_event(10, 0, 1, &[], &local, StorageTier::Device))
                .await
                .unwrap();
            indexer
                .try_apply_event(checkpoint(hybrid, StorageTier::Device, checkpoint_hash))
                .await
                .unwrap();
            side.process_routing_decision_hash_slices(hybrid, &block_hashes, &chain)
                .await
                .unwrap();
            flush_indexer(&indexer).await;
            side.flush().await;

            let tiered = indexer
                .find_matches_by_tier(block_hashes.clone())
                .await
                .unwrap();
            assert_eq!(
                tiered.device.overlap_scores.scores.get(&hybrid).copied(),
                expected
            );
            assert!(tiered.device.kv_transfer_candidates.is_none());
            let details = indexer
                .find_match_details(block_hashes.clone())
                .await
                .unwrap();
            assert_eq!(
                details.overlap_scores.scores.get(&hybrid).copied(),
                expected
            );
            let scores = indexer.find_matches(block_hashes.clone()).await.unwrap();
            assert_eq!(scores.scores.get(&hybrid).copied(), expected);
        }
    }

    /// A concurrent indexer with a predict-on-route overlay that keeps a
    /// routing decision for `ttl`. A predicted checkpoint lives as long.
    fn predicting_indexer(
        ttl: Duration,
    ) -> (
        Indexer,
        Arc<ThreadPoolIndexer<ConcurrentRadixTreeCompressed>>,
    ) {
        let primary = Arc::new(ThreadPoolIndexer::new(
            ConcurrentRadixTreeCompressed::new(),
            2,
            4,
        ));
        let side = Arc::new(ThreadPoolIndexer::new_with_pruning(
            ConcurrentRadixTreeCompressed::new(),
            1,
            4,
            PruneConfig { ttl },
        ));
        let lower_tier = LowerTierIndexers::new(2, 4);
        let indexer = Indexer::Concurrent {
            primary,
            lower_tier,
            approx: Some(super::SideIndexer::Concurrent(side.clone())),
            primary_records_routing_decisions: false,
            session_updates: None,
        };
        (indexer, side)
    }

    fn blocks(local: &[u64]) -> Vec<LocalBlockHash> {
        local.iter().copied().map(LocalBlockHash).collect()
    }

    /// A routing decision predicts a checkpoint at the routed prompt's end.
    /// Only a request that contains the whole routed prompt reaches it, and
    /// only within the blocks its engine can reuse.
    #[tokio::test]
    async fn predicted_checkpoint_credits_a_repeat_and_a_continuation_of_the_routed_prompt() {
        let (indexer, side) = predicting_indexer(Duration::from_secs(60));
        let hybrid = WorkerWithDpRank::new(10, 0);
        let dense = WorkerWithDpRank::new(20, 0);
        // An off-prefix checkpoint makes the worker a known hybrid worker,
        // once its lane has applied it: a prediction is taken only then.
        indexer
            .try_apply_event(checkpoint(hybrid, StorageTier::Device, 0xdead_beef))
            .await
            .unwrap();
        flush_indexer(&indexer).await;
        let routed = blocks(&[11, 12, 13]);
        for worker in [hybrid, dense] {
            indexer
                .record_hashed_routing_decision(
                    worker,
                    routed.clone(),
                    compute_seq_hash_for_block(&routed),
                )
                .await
                .unwrap();
        }
        flush_indexer(&indexer).await;
        side.flush().await;

        // A repeat of the routed prompt is credited to its end, on every path.
        let tiered = indexer.find_matches_by_tier(routed.clone()).await.unwrap();
        assert_eq!(
            tiered.device.overlap_scores.scores.get(&hybrid).copied(),
            Some(3)
        );
        let details = indexer.find_match_details(routed.clone()).await.unwrap();
        assert_eq!(details.overlap_scores.scores.get(&hybrid).copied(), Some(3));
        let scores = indexer.find_matches(routed.clone()).await.unwrap();
        assert_eq!(scores.scores.get(&hybrid).copied(), Some(3));
        assert_eq!(scores.scores.get(&dense).copied(), Some(3));

        // A continuation is credited to the routed prompt's end.
        let scores = indexer
            .find_matches(blocks(&[11, 12, 13, 14, 15]))
            .await
            .unwrap();
        assert_eq!(scores.scores.get(&hybrid).copied(), Some(3));

        // An engine's prefix lookup leaves out the final prompt token. A
        // repeat of a prompt that ends exactly at its third block can reuse
        // two, so it stops short of the predicted checkpoint. A repeat of a
        // prompt that goes on into a fourth block can reuse all three.
        for (limit, expected) in [(2, None), (3, Some(3))] {
            let limited = indexer
                .find_matches_by_tier_with_limit(
                    routed.clone(),
                    LowerTierQueryOptions::default(),
                    Some(limit),
                )
                .await
                .unwrap();
            let scores = &limited.device.overlap_scores.scores;
            assert_eq!(scores.get(&hybrid).copied(), expected, "limit {limit}");
            // The limit caps hybrid workers only.
            assert_eq!(scores.get(&dense).copied(), Some(3), "limit {limit}");
        }

        // A prompt that shares only a shorter prefix reaches no predicted
        // checkpoint. The dense worker keeps its predicted blocks.
        let scores = indexer.find_matches(blocks(&[11, 12, 99])).await.unwrap();
        assert!(!scores.scores.contains_key(&hybrid), "{:?}", scores.scores);
        assert_eq!(scores.scores.get(&dense).copied(), Some(2));
    }

    /// A prediction lifts a confirmed, shallower checkpoint, and nothing else
    /// does: without the routing decision the worker stays at its checkpoint.
    #[tokio::test]
    async fn predicted_checkpoint_lifts_a_worker_above_its_confirmed_checkpoint() {
        let (indexer, side) = predicting_indexer(Duration::from_secs(60));
        let hybrid = WorkerWithDpRank::new(10, 0);
        let local = [11_u64, 12, 13];
        let prompt = blocks(&local);
        let chain = compute_seq_hash_for_block(&prompt);
        indexer
            .try_apply_event(store_event(10, 0, 1, &[], &local, StorageTier::Device))
            .await
            .unwrap();
        indexer
            .try_apply_event(checkpoint(hybrid, StorageTier::Device, chain[0]))
            .await
            .unwrap();
        flush_indexer(&indexer).await;
        let scores = indexer.find_matches(prompt.clone()).await.unwrap();
        assert_eq!(scores.scores.get(&hybrid).copied(), Some(1));

        indexer
            .record_hashed_routing_decision(hybrid, prompt.clone(), chain)
            .await
            .unwrap();
        flush_indexer(&indexer).await;
        side.flush().await;
        let scores = indexer.find_matches(prompt.clone()).await.unwrap();
        assert_eq!(scores.scores.get(&hybrid).copied(), Some(3));
        // The confirmed checkpoint still bounds a request that stops before
        // the predicted one.
        let scores = indexer.find_matches(blocks(&[11, 12])).await.unwrap();
        assert_eq!(scores.scores.get(&hybrid).copied(), Some(1));
    }

    /// A prediction that lifts the Device score over blocks a lower tier
    /// also matched moves their credit to Device: each block counts once.
    #[tokio::test]
    async fn predicted_device_blocks_are_not_credited_again_as_lower_tier_hits() {
        let (indexer, side) = predicting_indexer(Duration::from_secs(60));
        let hybrid = WorkerWithDpRank::new(10, 0);
        let local = [11_u64, 12, 13, 14, 15, 16];
        let prompt = blocks(&local);
        let chain = compute_seq_hash_for_block(&prompt);
        // Device holds blocks 1 and 2 with a checkpoint at block 2. The host
        // tier holds blocks 3 to 6 with a checkpoint at block 6.
        let (gpu, host) = local.split_at(2);
        indexer
            .try_apply_event(store_event(10, 0, 1, &[], gpu, StorageTier::Device))
            .await
            .unwrap();
        indexer
            .try_apply_event(store_event(10, 0, 2, gpu, host, StorageTier::HostPinned))
            .await
            .unwrap();
        for (tier, position) in [(StorageTier::Device, 2), (StorageTier::HostPinned, 6)] {
            indexer
                .try_apply_event(checkpoint(hybrid, tier, chain[position - 1]))
                .await
                .unwrap();
        }
        flush_indexer(&indexer).await;
        let tiered = indexer.find_matches_by_tier(prompt.clone()).await.unwrap();
        assert_eq!(
            tiered.device.overlap_scores.scores.get(&hybrid).copied(),
            Some(2)
        );
        assert_eq!(tiered.lower_tier[&StorageTier::HostPinned].hits[&hybrid], 4);

        indexer
            .record_hashed_routing_decision(hybrid, prompt.clone(), chain)
            .await
            .unwrap();
        flush_indexer(&indexer).await;
        side.flush().await;
        let tiered = indexer.find_matches_by_tier(prompt).await.unwrap();
        assert_eq!(
            tiered.device.overlap_scores.scores.get(&hybrid).copied(),
            Some(6)
        );
        assert_eq!(tiered.lower_tier[&StorageTier::HostPinned].hits[&hybrid], 0);
    }

    /// A dense worker's lower-tier walk starts where its confirmed device
    /// match ends. When a routing decision raises its device score through
    /// the side indexer, the blocks between the two count on Device only, and
    /// each lower tier keeps only its hits past the raised score.
    #[tokio::test]
    async fn predicted_device_blocks_of_a_dense_worker_are_not_credited_again_as_lower_tier_hits() {
        let (indexer, side) = predicting_indexer(Duration::from_secs(60));
        let dense = WorkerWithDpRank::new(20, 0);
        let local = [11_u64, 12, 13, 14, 15, 16];
        let prompt = blocks(&local);
        // Device holds blocks 1 and 2, the host tier blocks 3 and 4, and the
        // disk tier blocks 5 and 6.
        for (event_id, start, end, tier) in [
            (1, 0, 2, StorageTier::Device),
            (2, 2, 4, StorageTier::HostPinned),
            (3, 4, 6, StorageTier::Disk),
        ] {
            indexer
                .try_apply_event(store_event(
                    20,
                    0,
                    event_id,
                    &local[..start],
                    &local[start..end],
                    tier,
                ))
                .await
                .unwrap();
        }
        flush_indexer(&indexer).await;
        let tiered = indexer.find_matches_by_tier(prompt.clone()).await.unwrap();
        assert_eq!(
            tiered.device.overlap_scores.scores.get(&dense).copied(),
            Some(2)
        );
        assert_eq!(tiered.lower_tier[&StorageTier::HostPinned].hits[&dense], 2);
        assert_eq!(tiered.lower_tier[&StorageTier::Disk].hits[&dense], 2);

        // A routing decision for the prompt's first five blocks.
        let routed = blocks(&local[..5]);
        let chain = compute_seq_hash_for_block(&routed);
        indexer
            .record_hashed_routing_decision(dense, routed, chain)
            .await
            .unwrap();
        flush_indexer(&indexer).await;
        side.flush().await;
        let tiered = indexer.find_matches_by_tier(prompt).await.unwrap();
        assert_eq!(
            tiered.device.overlap_scores.scores.get(&dense).copied(),
            Some(5)
        );
        // Blocks 3 to 5 count on Device; the disk tier credits block 6 alone.
        assert_eq!(tiered.lower_tier[&StorageTier::HostPinned].hits[&dense], 0);
        assert_eq!(tiered.lower_tier[&StorageTier::Disk].hits[&dense], 1);
    }

    /// A prediction is given the overlay's lifetime, and goes with the
    /// worker's checkpoints. Expiry itself is tested on the table, in
    /// `kv_cache_groups`.
    #[tokio::test]
    async fn predicted_checkpoints_take_the_overlay_lifetime_and_go_with_the_worker() {
        let hybrid = WorkerWithDpRank::new(10, 0);
        let routed = blocks(&[11, 12, 13]);
        let ttl = Duration::from_secs(60);

        let (indexer, side) = predicting_indexer(ttl);
        indexer
            .try_apply_event(checkpoint(hybrid, StorageTier::Device, 0xdead_beef))
            .await
            .unwrap();
        flush_indexer(&indexer).await;
        let before = Instant::now();
        indexer
            .record_hashed_routing_decision(
                hybrid,
                routed.clone(),
                compute_seq_hash_for_block(&routed),
            )
            .await
            .unwrap();
        flush_indexer(&indexer).await;
        side.flush().await;
        let recorded = Instant::now();
        let scores = indexer.find_matches(routed.clone()).await.unwrap();
        assert_eq!(scores.scores.get(&hybrid).copied(), Some(3));

        let Indexer::Concurrent { lower_tier, .. } = &indexer else {
            unreachable!("built as a concurrent indexer");
        };
        let residency = lower_tier.group_residency();
        // The table is read at chosen instants, so the overlay's pruning
        // schedule plays no part.
        let live_at = |now: Instant| {
            let mut points = Vec::new();
            residency
                .read_view()
                .live_predictions(hybrid, 0, routed.len(), now, &mut points);
            points.len()
        };
        assert_eq!(live_at(before + ttl - Duration::from_nanos(1)), 1);
        assert_eq!(live_at(recorded + ttl), 0);

        residency.clear_worker(hybrid);
        let scores = indexer.find_matches(routed).await.unwrap();
        assert!(!scores.scores.contains_key(&hybrid), "{:?}", scores.scores);
    }

    /// A routing decision the overlay rejects predicts no checkpoint. The
    /// same decision predicts one once the overlay accepts it.
    #[tokio::test]
    async fn a_rejected_routing_decision_predicts_no_checkpoint() {
        let (indexer, side) = predicting_indexer(Duration::from_secs(60));
        let hybrid = WorkerWithDpRank::new(10, 0);
        indexer
            .try_apply_event(checkpoint(hybrid, StorageTier::Device, 0xdead_beef))
            .await
            .unwrap();
        flush_indexer(&indexer).await;
        let routed = blocks(&[11, 12, 13]);
        let chain = compute_seq_hash_for_block(&routed);
        let Indexer::Concurrent { lower_tier, .. } = &indexer else {
            unreachable!("built as a concurrent indexer");
        };
        let residency = lower_tier.group_residency();
        let predicted = || {
            let mut points = Vec::new();
            residency.read_view().live_predictions(
                hybrid,
                0,
                routed.len(),
                Instant::now(),
                &mut points,
            );
            points.len()
        };

        // Two block hashes for three sequence hashes: the overlay drops it.
        let rejected = indexer
            .record_hashed_routing_decision(hybrid, routed[..2].to_vec(), chain.clone())
            .await;
        assert!(rejected.is_err());
        assert_eq!(predicted(), 0);

        indexer
            .record_hashed_routing_decision(hybrid, routed.clone(), chain)
            .await
            .unwrap();
        flush_indexer(&indexer).await;
        side.flush().await;
        assert_eq!(predicted(), 1);
    }

    /// Every lower-tier extension needs a usable checkpoint.
    #[tokio::test]
    async fn lower_tier_cut_covers_every_tier() {
        for tier in [
            StorageTier::HostPinned,
            StorageTier::Disk,
            StorageTier::External,
        ] {
            let indexer = make_test_indexer();
            let worker = WorkerWithDpRank::new(7, 0);
            indexer
                .try_apply_event(store_event(7, 0, 1, &[], &[11, 12], StorageTier::Device))
                .await
                .unwrap();
            indexer
                .try_apply_event(store_event(7, 0, 2, &[11, 12], &[13, 14], tier))
                .await
                .unwrap();
            let sequence: Vec<LocalBlockHash> = [11_u64, 12, 13, 14]
                .into_iter()
                .map(LocalBlockHash)
                .collect();
            let chain = compute_seq_hash_for_block(&sequence);
            indexer
                .try_apply_event(checkpoint(worker, StorageTier::Device, chain[1]))
                .await
                .unwrap();
            flush_indexer(&indexer).await;

            let matches = indexer.find_matches_by_tier(sequence).await.unwrap();
            assert_eq!(
                matches.device.overlap_scores.scores.get(&worker),
                Some(&2),
                "{tier:?}: device match ends at the state"
            );
            let tier_details = matches.lower_tier.get(&tier).expect("tier queried");
            assert_eq!(
                tier_details.hits.get(&worker).copied().unwrap_or(0),
                0,
                "{tier:?}: no state past block 2, so no tier hit is credited"
            );
            assert_eq!(
                tier_details
                    .next_continuations
                    .get(&worker)
                    .map(|c| c.start_pos),
                Some(2),
                "{tier:?}: continuation cut back to the state boundary"
            );
            assert!(
                tier_details.kv_transfer_extensions.is_none(),
                "{tier:?}: extensions retained for the cut only"
            );
        }
    }

    #[tokio::test]
    async fn side_only_worker_scored_but_not_used_as_lower_tier_anchor() {
        // Build an Indexer::Concurrent with a real side indexer so
        // `record_hashed_routing_decision` populates only the side path.
        let primary = Arc::new(ThreadPoolIndexer::new(
            ConcurrentRadixTreeCompressed::new(),
            2,
            4,
        ));
        // PruneConfig is required to enable routing-decision recording on the
        // side indexer; without it the routing-decision path is a no-op.
        let side = Arc::new(ThreadPoolIndexer::new_with_pruning(
            ConcurrentRadixTreeCompressed::new(),
            1,
            4,
            PruneConfig {
                ttl: Duration::from_secs(60),
            },
        ));
        let side_for_flush = side.clone();
        let indexer = Indexer::Concurrent {
            primary,
            lower_tier: LowerTierIndexers::new(2, 4),
            approx: Some(super::SideIndexer::Concurrent(side)),
            primary_records_routing_decisions: false,
            session_updates: None,
        };
        assert!(indexer.records_routing_decisions());

        let primary_worker = WorkerWithDpRank::new(10, 0);
        let side_only_worker = WorkerWithDpRank::new(20, 0);

        // Primary sees blocks [11, 12, 13] on Device for primary_worker;
        // extension block [14] on HostPinned for primary_worker.
        indexer
            .try_apply_event(store_event(
                10,
                0,
                1,
                &[],
                &[11, 12, 13],
                StorageTier::Device,
            ))
            .await
            .unwrap();
        indexer
            .try_apply_event(store_event(
                10,
                0,
                2,
                &[11, 12, 13],
                &[14],
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();
        // Crucially, also give side_only_worker a HostPinned extension at
        // block 14 anchored on the same prefix [11, 12, 13]. If the lower
        // tier were seeded from the side-merged device score, the host walk
        // would find this and credit a hit; with the reorder it should not.
        indexer
            .try_apply_event(store_event(
                20,
                0,
                3,
                &[11, 12, 13],
                &[14],
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();

        // Side-only: route a decision so the side indexer learns
        // side_only_worker for the same device prefix. Primary never sees it.
        let block_hashes: Vec<LocalBlockHash> =
            [11, 12, 13].iter().copied().map(LocalBlockHash).collect();
        let sequence_hashes = compute_seq_hash_for_block(&block_hashes);
        indexer
            .record_hashed_routing_decision(side_only_worker, block_hashes.clone(), sequence_hashes)
            .await
            .unwrap();

        flush_indexer(&indexer).await;
        side_for_flush.flush().await;

        let matches = indexer
            .find_matches_by_tier(vec![
                LocalBlockHash(11),
                LocalBlockHash(12),
                LocalBlockHash(13),
                LocalBlockHash(14),
            ])
            .await
            .unwrap();

        // Merge worked: both workers carry device scores.
        assert_eq!(
            matches
                .device
                .overlap_scores
                .scores
                .get(&primary_worker)
                .copied(),
            Some(3)
        );
        assert_eq!(
            matches
                .device
                .overlap_scores
                .scores
                .get(&side_only_worker)
                .copied(),
            Some(3),
            "side-only worker should appear in merged device scores"
        );

        // Reorder enforced: lower-tier was seeded from primary only.
        // primary_worker still extends into HostPinned via its own device
        // anchor. side_only_worker's HostPinned extension exists in the
        // host tier, but because the side score wasn't used as a device
        // anchor, the host walk does not start for it and its host hit is
        // not credited.
        let host = matches
            .lower_tier
            .get(&StorageTier::HostPinned)
            .expect("host-pinned tier should have been allocated");
        assert_eq!(host.hits.get(&primary_worker).copied(), Some(1));
        assert_eq!(
            host.hits.get(&side_only_worker).copied().unwrap_or(0),
            0,
            "side-only worker's host extension must not be credited \
             when lower-tier seeding is primary-only"
        );
        assert!(
            !host.next_continuations.contains_key(&side_only_worker),
            "side-only worker must not appear in lower-tier continuations"
        );
    }

    #[tokio::test]
    async fn borrowed_tiered_lookup_matches_owned_with_lower_tier_and_side_overlay() {
        let primary = Arc::new(ThreadPoolIndexer::new(
            ConcurrentRadixTreeCompressed::new(),
            2,
            4,
        ));
        let side = Arc::new(ThreadPoolIndexer::new_with_pruning(
            ConcurrentRadixTreeCompressed::new(),
            1,
            4,
            PruneConfig {
                ttl: Duration::from_secs(60),
            },
        ));
        let side_for_flush = side.clone();
        let indexer = Indexer::Concurrent {
            primary,
            lower_tier: LowerTierIndexers::new(2, 4),
            approx: Some(super::SideIndexer::Concurrent(side)),
            primary_records_routing_decisions: false,
            session_updates: None,
        };

        let primary_worker = WorkerWithDpRank::new(10, 0);
        let side_worker = WorkerWithDpRank::new(20, 0);
        indexer
            .try_apply_event(store_event(10, 0, 1, &[], &[11, 12], StorageTier::Device))
            .await
            .unwrap();
        indexer
            .try_apply_event(store_event(
                10,
                0,
                2,
                &[11, 12],
                &[13],
                StorageTier::HostPinned,
            ))
            .await
            .unwrap();

        let side_hashes = vec![LocalBlockHash(11), LocalBlockHash(12), LocalBlockHash(13)];
        indexer
            .record_routing_decision_hashes(
                side_worker,
                RoutingDecisionHashes {
                    local_hashes: side_hashes.clone(),
                    sequence_hashes: compute_seq_hash_for_block(&side_hashes),
                },
            )
            .await
            .unwrap();
        flush_indexer(&indexer).await;
        side_for_flush.flush().await;

        let query = vec![LocalBlockHash(11), LocalBlockHash(12), LocalBlockHash(13)];
        let borrowed = indexer
            .find_matches_by_tier_ref_with_options(&query, LowerTierQueryOptions::default())
            .await
            .unwrap();
        let owned = indexer.find_matches_by_tier(query).await.unwrap();

        assert_eq!(
            borrowed.device.overlap_scores.scores,
            owned.device.overlap_scores.scores
        );
        assert_eq!(
            borrowed
                .lower_tier
                .get(&StorageTier::HostPinned)
                .map(|tier| &tier.hits),
            owned
                .lower_tier
                .get(&StorageTier::HostPinned)
                .map(|tier| &tier.hits)
        );
        assert_eq!(
            borrowed
                .device
                .overlap_scores
                .scores
                .get(&primary_worker)
                .copied(),
            Some(2)
        );
        assert_eq!(
            borrowed
                .device
                .overlap_scores
                .scores
                .get(&side_worker)
                .copied(),
            Some(3)
        );
    }

    #[tokio::test]
    async fn declared_hybrid_workers_keep_a_remote_primary_s_score_through_the_side_merge() {
        use super::super::backend::{RemotePrimary, SideIndexer};
        use crate::prelude::ResidencyOwner;
        use crate::{
            KvCacheGroupResidency, LowerTierMatchDetails, MatchDetails, TieredMatchDetails,
            WireTieredMatchDetails,
        };

        type QueryLimit = (bool, Option<usize>);

        struct WireRemote {
            wire: WireTieredMatchDetails,
            limits: Arc<std::sync::Mutex<Vec<QueryLimit>>>,
        }

        #[async_trait::async_trait]
        impl RemotePrimary for WireRemote {
            async fn find_matches_by_tier(
                &self,
                _hashes: Vec<LocalBlockHash>,
                device_only: bool,
            ) -> anyhow::Result<TieredMatchDetails> {
                // Exercise the transport representation rather than passing the
                // native details directly from the server to the caller.
                let encoded = serde_json::to_vec(&self.wire)?;
                let wire: WireTieredMatchDetails = serde_json::from_slice(&encoded)?;
                let mut details: TieredMatchDetails = wire.into();
                if device_only {
                    details.lower_tier.clear();
                }
                Ok(details)
            }

            async fn find_matches_by_tier_with_limit(
                &self,
                hashes: Vec<LocalBlockHash>,
                device_only: bool,
                max_reusable_blocks: Option<usize>,
            ) -> anyhow::Result<TieredMatchDetails> {
                self.limits
                    .lock()
                    .unwrap()
                    .push((device_only, max_reusable_blocks));
                self.find_matches_by_tier(hashes, device_only).await
            }

            async fn record_routing_decision(
                &self,
                _worker: WorkerWithDpRank,
                _hashes: RoutingDecisionHashes,
            ) -> anyhow::Result<()> {
                anyhow::bail!("predictions belong in the caller's side indexer")
            }

            fn use_kv_events(&self) -> bool {
                true
            }
        }

        let capped = WorkerWithDpRank::new(7, 0);
        let zero = WorkerWithDpRank::new(8, 0);
        let dense = WorkerWithDpRank::new(9, 0);
        let mut device = MatchDetails::default();
        // The served indexer credits one hybrid worker one block and the
        // other none: neither holds a deeper checkpoint.
        device.overlap_scores.scores.insert(capped, 1);
        let mut host = LowerTierMatchDetails::default();
        host.hits.extend([(capped, 2), (zero, 3)]);
        let served = TieredMatchDetails {
            device,
            lower_tier: [(StorageTier::HostPinned, host)].into_iter().collect(),
        };
        let remote_wire = WireTieredMatchDetails::from(&served);
        // The frontend learns which workers are hybrid from the layouts their
        // runtime configuration declares; the served indexer does not repeat
        // it on each response.
        let local_layouts = Arc::new(KvCacheGroupResidency::new());
        for worker in [capped, zero] {
            local_layouts.declare_layout(ResidencyOwner::worker(worker));
        }
        let limits = Arc::new(std::sync::Mutex::new(Vec::new()));
        let indexer = Indexer::Remote {
            primary: Arc::new(WireRemote {
                wire: remote_wire,
                limits: limits.clone(),
            }),
            approx: Some(SideIndexer::new(
                Duration::from_secs(60),
                4,
                1,
                Arc::new(KvIndexerMetrics::new_unregistered()),
                CancellationToken::new(),
            )),
            primary_records_routing_decisions: false,
            recurrent_layouts: local_layouts,
        };
        let sequence = vec![LocalBlockHash(11), LocalBlockHash(12), LocalBlockHash(13)];
        for worker in [capped, zero, dense] {
            indexer
                .record_routing_decision_hashes(
                    worker,
                    RoutingDecisionHashes::from_local_hashes(sequence.clone()),
                )
                .await
                .unwrap();
        }
        if let Indexer::Remote {
            approx: Some(SideIndexer::KvIndexer(side)),
            ..
        } = &indexer
        {
            side.flush().await;
        }

        let result = indexer
            .find_matches_by_tier(sequence.clone())
            .await
            .unwrap();
        assert_eq!(result.device.overlap_scores.scores.get(&capped), Some(&1));
        assert!(!result.device.overlap_scores.scores.contains_key(&zero));
        assert_eq!(result.device.overlap_scores.scores.get(&dense), Some(&3));
        assert_eq!(
            result.lower_tier[&StorageTier::HostPinned]
                .hits
                .get(&capped),
            Some(&2)
        );
        assert_eq!(
            result.lower_tier[&StorageTier::HostPinned].hits.get(&zero),
            Some(&3)
        );

        let device_only = indexer.find_match_details(sequence.clone()).await.unwrap();
        assert_eq!(device_only.overlap_scores.scores.get(&capped), Some(&1));
        assert!(!device_only.overlap_scores.scores.contains_key(&zero));
        assert_eq!(device_only.overlap_scores.scores.get(&dense), Some(&3));

        let limited_device = indexer
            .find_primary_match_details_with_limit(sequence.clone(), Some(2))
            .await
            .unwrap();
        assert_eq!(limited_device.overlap_scores.scores.get(&capped), Some(&1));
        let limited_tiers = indexer
            .find_matches_by_tier_with_limit(sequence, LowerTierQueryOptions::default(), Some(3))
            .await
            .unwrap();
        assert_eq!(
            limited_tiers.lower_tier[&StorageTier::HostPinned]
                .hits
                .get(&capped),
            Some(&2)
        );
        assert_eq!(
            *limits.lock().unwrap(),
            [
                (false, None),
                (true, None),
                (true, Some(2)),
                (false, Some(3))
            ]
        );
    }

    /// Without a side indexer nothing reads the hashes after the primary's
    /// query, so a remote primary gets the caller's vector, not a copy of it.
    #[tokio::test]
    async fn a_remote_primary_takes_the_caller_s_hashes_when_no_side_indexer_reads_them() {
        use super::super::backend::RemotePrimary;
        use crate::prelude::ResidencyOwner;
        use crate::{KvCacheGroupResidency, TieredMatchDetails};

        #[derive(Default)]
        struct Received(std::sync::Mutex<Vec<usize>>);

        #[async_trait::async_trait]
        impl RemotePrimary for Received {
            async fn find_matches_by_tier(
                &self,
                hashes: Vec<LocalBlockHash>,
                _device_only: bool,
            ) -> anyhow::Result<TieredMatchDetails> {
                self.0.lock().unwrap().push(hashes.as_ptr() as usize);
                Ok(TieredMatchDetails::default())
            }

            async fn record_routing_decision(
                &self,
                _worker: WorkerWithDpRank,
                _hashes: RoutingDecisionHashes,
            ) -> anyhow::Result<()> {
                Ok(())
            }

            fn use_kv_events(&self) -> bool {
                true
            }
        }

        // With a declared layout the device-only lookups go through
        // `primary_device`, not the plain path, which always moved the hashes.
        let layouts = Arc::new(KvCacheGroupResidency::new());
        layouts.declare_layout(ResidencyOwner::worker(WorkerWithDpRank::new(7, 0)));
        let remote = Arc::new(Received::default());
        let indexer = Indexer::Remote {
            primary: remote.clone(),
            approx: None,
            primary_records_routing_decisions: false,
            recurrent_layouts: layouts,
        };

        let mut sent = Vec::new();
        let mut hashes = || {
            let hashes = vec![LocalBlockHash(11), LocalBlockHash(12), LocalBlockHash(13)];
            sent.push(hashes.as_ptr() as usize);
            hashes
        };
        indexer.find_matches_by_tier(hashes()).await.unwrap();
        indexer.find_match_details(hashes()).await.unwrap();
        indexer.find_primary_match_details(hashes()).await.unwrap();
        indexer
            .find_primary_match_details_with_limit(hashes(), Some(2))
            .await
            .unwrap();
        assert_eq!(*remote.0.lock().unwrap(), sent);
    }

    /// A worker whose layout the frontend has not reconciled yet is not
    /// known to it as hybrid, so for that window the side indexer's score
    /// counts for it as for a dense worker.
    #[test]
    fn a_side_score_counts_for_a_worker_whose_layout_is_not_declared_yet() {
        use crate::KvCacheGroupResidency;
        use crate::prelude::ResidencyOwner;

        let declared = WorkerWithDpRank::new(7, 0);
        let pending = WorkerWithDpRank::new(8, 0);
        let layouts = KvCacheGroupResidency::new();
        layouts.declare_layout(ResidencyOwner::worker(declared));
        let known = layouts.known_worker_read();
        let mut primary = super::MatchDetails::default();
        primary.overlap_scores.scores.insert(declared, 1);
        let mut side = super::OverlapScores::default();
        side.scores.extend([(declared, 3), (pending, 3)]);

        let merged = super::merge_overlap_scores(
            primary,
            side,
            |worker| known.device_summary(worker).is_some(),
            None,
        );
        assert_eq!(merged.overlap_scores.scores.get(&declared), Some(&1));
        assert_eq!(merged.overlap_scores.scores.get(&pending), Some(&3));
    }
}
