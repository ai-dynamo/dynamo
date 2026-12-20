// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Re-query overlap scores before a queued request dispatches.
//!
//! When a request has been parked in the scheduler queue, the KV cache state on each worker
//! may have changed significantly while it waited. The `tier_overlap_blocks` and
//! `effective_overlap_blocks` computed at enqueue time can be stale enough to pick the
//! wrong worker on dispatch.
//!
//! [`SchedulerQueue`](super::queue::SchedulerQueue) holds an optional refresher. When set,
//! the queue calls [`OverlapScoresRefresh::refresh_with_limit`] for a request that is about
//! to dispatch on scores older than the configured threshold, replacing the per-tier and
//! effective-overlap fields on the request with a fresh read from the indexer. The limit is
//! the most blocks the request's engine can reuse, and it caps hybrid workers only.
//!
//! The scope of refresh is intentionally narrow: it updates dispatch-time worker
//! selection/load inputs after an entry reaches the front of the queue, but it does not
//! re-key or reinsert that entry in the priority queue. Queue ordering therefore remains
//! based on the enqueue-time key, even when refreshed overlap data changes the eventual
//! worker chosen for dispatch.
//!
//! Refresh failures are non-fatal: an implementation can return `None` and the queue will
//! dispatch with the (stale) original scores rather than dropping the request. A refresh that
//! outlasts [`OVERLAP_REFRESH_TIMEOUT`] ends the same way; see [`OverlapScoresRefresh`].

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;

use super::config::CacheHitWeights;
use crate::disk_hint_diagnostics::{self, Rejection};
use crate::kv_hints::KvTransferCandidates;
use dynamo_kv_hashing::LocalBlockHash;
use dynamo_kv_indexer::{LowerTierQueryOptions, ResidencyRoutingSnapshot, TieredMatchProvider};

use super::overlap::{OverlapAnalysis, OverlapSignals};

/// Result of a successful overlap refresh.
///
/// Carries everything required to overwrite the overlap-related fields on a
/// [`SchedulingRequest`](super::types::SchedulingRequest) at dequeue time.
#[derive(Debug, Clone, Default)]
pub struct RefreshedOverlap {
    pub overlap: OverlapSignals,
    pub kv_transfer_candidates: Option<KvTransferCandidates>,
}

/// Re-query overlap scores for a request that has been waiting in the scheduler queue.
///
/// Implementations are expected to be cheap to clone (typically `Arc`-wrapped) and to never
/// panic. Returning `None` indicates the refresh failed; the request then keeps the scores it
/// has.
///
/// The queue runs the returned future on its own task while the request stays queued, one
/// refresh at a time, for at most [`OVERLAP_REFRESH_TIMEOUT`] (250 ms), and dispatches nothing
/// else from the queue meanwhile. At the timeout the queue drops the future unfinished and
/// the request keeps the scores it has, as for `None`.
/// It drops the future earlier when the request leaves the queue first: its due time passed,
/// its lifecycle was released, or the scheduler shut down. A refresh must not depend on
/// running to completion.
#[async_trait]
pub trait OverlapScoresRefresh: Send + Sync {
    async fn refresh(
        &self,
        block_hashes: &[LocalBlockHash],
        retain_kv_transfer_chain: bool,
    ) -> Option<RefreshedOverlap>;

    /// What the queue calls. The default ignores the limit and calls
    /// [`Self::refresh`]: an implementation that scores hybrid workers
    /// overrides this method, so that a refresh credits none of them past
    /// `max_reusable_blocks`.
    async fn refresh_with_limit(
        &self,
        block_hashes: &[LocalBlockHash],
        retain_kv_transfer_chain: bool,
        _max_reusable_blocks: Option<usize>,
    ) -> Option<RefreshedOverlap> {
        self.refresh(block_hashes, retain_kv_transfer_chain).await
    }

    /// Read the current Disk publications for final copy scoring, when enabled.
    fn current_disk_snapshot(&self) -> Option<Arc<ResidencyRoutingSnapshot>> {
        None
    }
}

pub struct TieredOverlapRefresher<P> {
    provider: P,
    weights: CacheHitWeights,
    block_size: u32,
    disk_kv_transfer_hints: bool,
}

impl<P> TieredOverlapRefresher<P> {
    pub fn new(provider: P, weights: CacheHitWeights, block_size: u32) -> Self {
        Self {
            provider,
            weights,
            block_size,
            disk_kv_transfer_hints: false,
        }
    }

    pub(crate) fn with_disk_kv_transfer_hints(mut self, enabled: bool) -> Self {
        self.disk_kv_transfer_hints = enabled;
        self
    }
}

#[async_trait]
impl<P: TieredMatchProvider> OverlapScoresRefresh for TieredOverlapRefresher<P> {
    fn current_disk_snapshot(&self) -> Option<Arc<ResidencyRoutingSnapshot>> {
        self.disk_kv_transfer_hints
            .then(|| self.provider.residency_routing_snapshot())
            .flatten()
    }

    async fn refresh(
        &self,
        block_hashes: &[LocalBlockHash],
        retain_kv_transfer_chain: bool,
    ) -> Option<RefreshedOverlap> {
        self.refresh_with_limit(block_hashes, retain_kv_transfer_chain, None)
            .await
    }

    async fn refresh_with_limit(
        &self,
        block_hashes: &[LocalBlockHash],
        retain_kv_transfer_chain: bool,
        max_reusable_blocks: Option<usize>,
    ) -> Option<RefreshedOverlap> {
        if block_hashes.is_empty() {
            return None;
        }
        let tiered = match self
            .provider
            .find_tiered_matches_with_limit(
                block_hashes,
                LowerTierQueryOptions {
                    retain_kv_transfer_chain,
                    retain_disk_kv_transfer_chain: retain_kv_transfer_chain
                        && self.disk_kv_transfer_hints,
                },
                max_reusable_blocks,
            )
            .await
        {
            Ok(tiered) => tiered,
            Err(error) => {
                tracing::warn!(%error, "overlap refresh: tiered match query failed");
                return None;
            }
        };
        let overlap = OverlapAnalysis::new(&self.weights, self.block_size, &tiered).signals();
        let kv_transfer_candidates = retain_kv_transfer_chain
            .then(|| tiered.into_kv_transfer_candidates())
            .flatten();
        if disk_hint_diagnostics::enabled() {
            let blocked = if !self.disk_kv_transfer_hints {
                Some(Rejection::Disabled)
            } else if !retain_kv_transfer_chain {
                Some(Rejection::Policy)
            } else {
                None
            };
            disk_hint_diagnostics::lookup(
                "refresh",
                None,
                &overlap.tier_overlap_blocks,
                kv_transfer_candidates.as_ref(),
                blocked,
                || self.provider.residency_routing_snapshot(),
            );
        }
        Some(RefreshedOverlap {
            overlap,
            kv_transfer_candidates,
        })
    }
}

/// Default wait threshold after which a queued request gets a fresh overlap-score lookup
/// before it dispatches.
/// Override with `DYN_ROUTER_OVERLAP_REFRESH_AFTER_SECS`. A value of `0` disables refresh.
pub const DEFAULT_OVERLAP_REFRESH_AFTER_SECS: u64 = 10;

/// How long the scheduler queue waits for one overlap refresh before the request goes on with
/// the scores it has.
pub const OVERLAP_REFRESH_TIMEOUT: Duration = Duration::from_millis(250);

pub fn read_overlap_refresh_after() -> Option<Duration> {
    let raw = match std::env::var("DYN_ROUTER_OVERLAP_REFRESH_AFTER_SECS") {
        Ok(v) => v,
        Err(_) => return Some(Duration::from_secs(DEFAULT_OVERLAP_REFRESH_AFTER_SECS)),
    };
    let parsed: f64 = match raw.parse() {
        Ok(v) => v,
        Err(_) => {
            tracing::warn!(
                value = %raw,
                "invalid DYN_ROUTER_OVERLAP_REFRESH_AFTER_SECS, falling back to default {DEFAULT_OVERLAP_REFRESH_AFTER_SECS}s"
            );
            return Some(Duration::from_secs(DEFAULT_OVERLAP_REFRESH_AFTER_SECS));
        }
    };
    if !parsed.is_finite() {
        tracing::warn!(
            value = %raw,
            "non-finite DYN_ROUTER_OVERLAP_REFRESH_AFTER_SECS, disabling overlap refresh"
        );
        return None;
    }
    if parsed <= 0.0 {
        return None;
    }
    match Duration::try_from_secs_f64(parsed) {
        Ok(d) => Some(d),
        Err(err) => {
            tracing::warn!(
                value = %raw,
                error = %err,
                "DYN_ROUTER_OVERLAP_REFRESH_AFTER_SECS is out of range; disabling overlap refresh"
            );
            None
        }
    }
}

// TODO(1.10): the queue compares a request's score age itself, so this and `refresh_overlap`
// have no caller here. Delete both when `dynamo_kv_router::compat` stops re-exporting them.
pub fn should_refresh_overlap(
    has_refresher: bool,
    refresh_after: Option<Duration>,
    block_hashes: Option<&[LocalBlockHash]>,
    enqueue_at: tokio::time::Instant,
    now: tokio::time::Instant,
) -> bool {
    let Some(refresh_after) = refresh_after else {
        return false;
    };
    if !has_refresher {
        return false;
    }
    let Some(block_hashes) = block_hashes else {
        return false;
    };
    if block_hashes.is_empty() {
        return false;
    }
    now.saturating_duration_since(enqueue_at) >= refresh_after
}

pub async fn refresh_overlap<RF: OverlapScoresRefresh + ?Sized>(
    refresher: Option<&RF>,
    refresh_after: Option<Duration>,
    block_hashes: Option<&[LocalBlockHash]>,
    retain_kv_transfer_chain: bool,
    enqueue_at: tokio::time::Instant,
    now: tokio::time::Instant,
) -> Option<RefreshedOverlap> {
    if !should_refresh_overlap(
        refresher.is_some(),
        refresh_after,
        block_hashes,
        enqueue_at,
        now,
    ) {
        return None;
    }
    refresher?
        .refresh(block_hashes?, retain_kv_transfer_chain)
        .await
}

/// Default no-op refresher used when no overlap refresh is configured.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopOverlapScoresRefresh;

#[async_trait]
impl OverlapScoresRefresh for NoopOverlapScoresRefresh {
    async fn refresh(
        &self,
        _block_hashes: &[LocalBlockHash],
        _retain_kv_transfer_chain: bool,
    ) -> Option<RefreshedOverlap> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_kv_indexer::OverlapScores;
    use dynamo_kv_indexer::{KvRouterError, MatchDetails, TieredMatchDetails};
    use dynamo_router_protocol::worker::WorkerWithDpRank;
    use std::{
        collections::HashMap,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::Duration,
    };

    struct FakeProvider {
        calls: Arc<AtomicUsize>,
        fail: bool,
    }

    #[async_trait]
    impl TieredMatchProvider for FakeProvider {
        async fn find_tiered_matches(
            &self,
            _sequence: &[LocalBlockHash],
        ) -> Result<TieredMatchDetails, KvRouterError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if self.fail {
                return Err(KvRouterError::IndexerOffline);
            }
            let worker = WorkerWithDpRank::new(4, 0);
            let mut scores = OverlapScores::new();
            scores.scores.insert(worker, 2);
            Ok(TieredMatchDetails {
                device: MatchDetails {
                    overlap_scores: scores,
                    ..Default::default()
                },
                lower_tier: HashMap::new(),
            })
        }
    }

    #[test]
    fn should_refresh_only_after_threshold_with_hashes() {
        let enqueue_at = tokio::time::Instant::now();
        let now = enqueue_at + Duration::from_secs(5);
        let hashes = [LocalBlockHash(1)];
        assert!(!should_refresh_overlap(
            true,
            Some(Duration::from_secs(10)),
            Some(&hashes),
            enqueue_at,
            now,
        ));
        assert!(should_refresh_overlap(
            true,
            Some(Duration::from_secs(1)),
            Some(&hashes),
            enqueue_at,
            now,
        ));
    }

    #[tokio::test]
    async fn refresh_overlap_is_side_effect_free_when_not_eligible() {
        let refresher = TieredOverlapRefresher::new(
            FakeProvider {
                calls: Arc::new(AtomicUsize::new(0)),
                fail: false,
            },
            CacheHitWeights::default(),
            16,
        );
        let enqueue_at = tokio::time::Instant::now();
        let now = enqueue_at + Duration::from_secs(1);
        let hashes = [LocalBlockHash(1)];
        assert!(
            refresh_overlap(
                Some(&refresher),
                Some(Duration::from_secs(10)),
                Some(&hashes),
                false,
                enqueue_at,
                now,
            )
            .await
            .is_none()
        );
        assert_eq!(refresher.provider.calls.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn disk_refresh_respects_both_the_partition_flag_and_request_retention() {
        #[derive(Default)]
        struct OptionsProvider(std::sync::Mutex<Vec<(bool, bool)>>);

        #[async_trait]
        impl TieredMatchProvider for OptionsProvider {
            async fn find_tiered_matches(
                &self,
                _sequence: &[LocalBlockHash],
            ) -> Result<TieredMatchDetails, KvRouterError> {
                panic!("overlap refresh must forward lookup options");
            }

            async fn find_tiered_matches_with_options(
                &self,
                _sequence: &[LocalBlockHash],
                options: LowerTierQueryOptions,
            ) -> Result<TieredMatchDetails, KvRouterError> {
                self.0.lock().unwrap().push((
                    options.retain_kv_transfer_chain,
                    options.retain_disk_kv_transfer_chain,
                ));
                Ok(TieredMatchDetails::default())
            }
        }

        for disk_enabled in [false, true] {
            let refresher = TieredOverlapRefresher::new(
                OptionsProvider::default(),
                CacheHitWeights::default(),
                16,
            )
            .with_disk_kv_transfer_hints(disk_enabled);
            for retain in [false, true] {
                assert!(
                    refresher
                        .refresh(&[LocalBlockHash(1)], retain)
                        .await
                        .is_some()
                );
            }
            assert_eq!(
                *refresher.provider.0.lock().unwrap(),
                [(false, false), (true, disk_enabled)]
            );
        }
    }

    #[tokio::test]
    async fn tiered_refresher_converts_matches_and_handles_empty_or_failed_queries() {
        let calls = Arc::new(AtomicUsize::new(0));
        let refresher = TieredOverlapRefresher::new(
            FakeProvider {
                calls: Arc::clone(&calls),
                fail: false,
            },
            CacheHitWeights::default(),
            16,
        );
        let worker = WorkerWithDpRank::new(4, 0);

        assert!(refresher.refresh(&[], false).await.is_none());
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        let refreshed = refresher
            .refresh(&[LocalBlockHash(1)], false)
            .await
            .unwrap();
        assert_eq!(refreshed.overlap.tier_overlap_blocks.device[&worker], 2);
        assert_eq!(refreshed.overlap.effective_cached_tokens[&worker], 32);

        let failing = TieredOverlapRefresher::new(
            FakeProvider { calls, fail: true },
            CacheHitWeights::default(),
            16,
        );
        assert!(failing.refresh(&[LocalBlockHash(1)], false).await.is_none());
    }
}
