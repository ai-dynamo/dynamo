// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The frontend's KV index: the shared `dynamo_kv_router` [`Indexer`] built
//! from router configuration with runtime-backed metrics and, when configured,
//! a request-plane remote primary.

use dynamo_kv_indexer::host::{
    ApproximateRetentionConfig, ConcurrentRadixTreeCompressed, KvIndexer, KvIndexerMetrics,
    LowerTierIndexers, PruneConfig, SessionPrefixIndexer, SessionUpdateSender, ThreadPoolIndexer,
};
use dynamo_kv_router::config::{ApproximateCachePolicyKind, KvRouterConfig};
mod runtime_metrics;
pub use runtime_metrics::KvIndexerMetricsExt;
use std::{sync::Arc, time::Duration};

use anyhow::Result;

pub(crate) use dynamo_kv_indexer::host::TieredMatchDetails;
pub use dynamo_kv_indexer::host::{Indexer, RemotePrimary, SideIndexer};
use dynamo_runtime::component::Component;
use dynamo_runtime::pipeline::ModeSelectors;
pub use ingress::{RuntimeIngress, RuntimeIngressArgs};
use tokio_util::sync::CancellationToken;

mod embedding_cache;
mod event_source_requirement;
mod ingress;
mod recovery;
pub mod remote;
pub(crate) mod reply;

pub use self::embedding_cache::{
    EmbeddingCacheIndexer, MULTIMODAL_EMBEDDING_CACHE_SUBJECT, MultimodalEmbeddingCacheEvent,
    MultimodalEmbeddingCacheUpdate, preprocessed_multimodal_cache_keys, try_build_cache_indexer,
};
pub use self::event_source_requirement::KvEventSourceRequirement;
use self::remote::RemoteIndexer;
pub use self::remote::{ServedIndexerHandle, ServedIndexerMode, ensure_served_indexer_service};
pub use self::reply::WorkerKvQueryReply;
pub use recovery::WorkerQueryClient;
#[cfg(feature = "ckf-diagnostics")]
pub use recovery::WorkerQueryHealthSnapshot;
#[cfg(any(test, feature = "testing"))]
pub use recovery::WorkerQueryTransport;
pub use recovery::{
    DEFAULT_RECOVERY_ATTEMPT_TIMEOUT, RecoveryResetReason, RecoverySupervisor, RecoveryTarget,
    TargetFaultDisposition, start_target_subscriber,
};
pub(crate) use recovery::{KvEventSubscriptionHandle, start_subscriber};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResolvedApproximatePrimaryPolicy {
    Ttl,
    Lru,
    TtlRemoteFallback,
}

fn resolve_approximate_primary_policy(
    config: &KvRouterConfig,
) -> Result<ResolvedApproximatePrimaryPolicy> {
    if config.use_kv_events
        && config.router_approximate_cache_policy == ApproximateCachePolicyKind::Lru
    {
        anyhow::bail!(
            "router_approximate_cache_policy=lru requires use_kv_events=false; the local side indexer is TTL-only"
        );
    }
    if config.use_kv_events
        || config.router_approximate_cache_policy == ApproximateCachePolicyKind::Ttl
    {
        return Ok(ResolvedApproximatePrimaryPolicy::Ttl);
    }
    if config.use_remote_indexer || config.serve_indexer {
        return Ok(ResolvedApproximatePrimaryPolicy::TtlRemoteFallback);
    }
    Ok(ResolvedApproximatePrimaryPolicy::Lru)
}

/// Build the frontend router's index for `kv_router_config`.
pub async fn build(
    component: &Component,
    kv_router_config: &KvRouterConfig,
    block_size: u32,
    model_name: Option<&str>,
    cancellation_token: CancellationToken,
    session_prefix_index: Option<Arc<SessionPrefixIndexer>>,
    remote_indexer_selectors: ModeSelectors,
) -> Result<Indexer> {
    let approximate_policy = resolve_approximate_primary_policy(kv_router_config)?;
    if approximate_policy == ResolvedApproximatePrimaryPolicy::TtlRemoteFallback {
        tracing::warn!(
            use_remote_indexer = kv_router_config.use_remote_indexer,
            serve_indexer = kv_router_config.serve_indexer,
            "Approximate LRU requires a router-local primary indexer; falling back to TTL"
        );
    }

    if kv_router_config.router_predicted_ttl_secs.is_some() && !kv_router_config.use_kv_events {
        anyhow::bail!(
            "router_predicted_ttl_secs requires use_kv_events=true; \
             do not combine a primary approximate indexer with a side approximate indexer"
        );
    }
    if kv_router_config.use_remote_indexer {
        let model_name = model_name
            .ok_or_else(|| {
                anyhow::anyhow!("model_name is required when use_remote_indexer is configured")
            })?
            .to_string();
        let indexer_component_name = component.name();
        tracing::info!(
            indexer_component = %indexer_component_name,
            model_name,
            "Using remote KV indexer"
        );
        let remote = RemoteIndexer::new(
            component,
            model_name,
            kv_router_config.use_kv_events,
            remote_indexer_selectors,
        )
        .await?;
        let approx = predict_on_route_side_indexer(
            component,
            kv_router_config,
            block_size,
            cancellation_token.child_token(),
        );
        return Ok(Indexer::Remote {
            recurrent_layouts: Arc::new(dynamo_kv_indexer::KvCacheGroupResidency::new()),
            primary: Arc::new(remote),
            approx,
            primary_records_routing_decisions: !kv_router_config.use_kv_events,
        });
    }

    if !kv_router_config.use_kv_events {
        let kv_indexer_metrics = KvIndexerMetrics::from_component(component);
        let prune_config = PruneConfig {
            ttl: Duration::from_secs_f64(kv_router_config.router_ttl_secs),
        };
        let retention = if approximate_policy == ResolvedApproximatePrimaryPolicy::Lru {
            tracing::info!(
                "Starting local primary approximate indexer with capacity-bounded LRU retention"
            );
            ApproximateRetentionConfig::Lru {
                fallback_ttl: prune_config,
            }
        } else {
            ApproximateRetentionConfig::Ttl(prune_config)
        };
        if kv_router_config.router_event_threads > 1 {
            let primary = Arc::new(
                ThreadPoolIndexer::new_with_metrics_and_approximate_retention(
                    ConcurrentRadixTreeCompressed::new(),
                    kv_router_config.router_event_threads as usize,
                    block_size,
                    Some(kv_indexer_metrics.clone()),
                    Some(retention),
                ),
            );
            let lower_tier = LowerTierIndexers::new_with_metrics(
                kv_router_config.router_event_threads as usize,
                block_size,
                Some(kv_indexer_metrics),
            );
            let session_updates = session_prefix_index.map(|index| {
                SessionUpdateSender::for_concurrent(index, Arc::clone(&primary), lower_tier.clone())
            });
            return Ok(Indexer::Concurrent {
                primary,
                lower_tier,
                approx: None,
                primary_records_routing_decisions: true,
                session_updates,
            });
        }

        let primary = KvIndexer::new_with_approximate_retention(
            cancellation_token.child_token(),
            block_size,
            kv_indexer_metrics.clone(),
            Some(retention),
        );
        let lower_tier =
            LowerTierIndexers::new_with_metrics(1, block_size, Some(kv_indexer_metrics));
        let session_updates = session_prefix_index.map(|index| {
            SessionUpdateSender::for_legacy(index, primary.clone(), lower_tier.clone())
        });
        return Ok(Indexer::Single {
            primary,
            lower_tier,
            approx: None,
            primary_records_routing_decisions: true,
            session_updates,
        });
    }

    let approx = predict_on_route_side_indexer(
        component,
        kv_router_config,
        block_size,
        cancellation_token.child_token(),
    );

    if kv_router_config.router_event_threads > 1 {
        let kv_indexer_metrics = KvIndexerMetrics::from_component(component);
        let primary = Arc::new(ThreadPoolIndexer::new_with_metrics(
            ConcurrentRadixTreeCompressed::new(),
            kv_router_config.router_event_threads as usize,
            block_size,
            Some(kv_indexer_metrics.clone()),
        ));
        let lower_tier = LowerTierIndexers::new_with_metrics(
            kv_router_config.router_event_threads as usize,
            block_size,
            Some(kv_indexer_metrics),
        );
        if kv_router_config.kv_index_partial_tails {
            lower_tier.enable_partial_tails();
        }
        let session_updates = session_prefix_index.map(|index| {
            SessionUpdateSender::for_concurrent(index, Arc::clone(&primary), lower_tier.clone())
        });
        return Ok(Indexer::Concurrent {
            primary,
            lower_tier,
            approx,
            primary_records_routing_decisions: false,
            session_updates,
        });
    }

    let kv_indexer_metrics = KvIndexerMetrics::from_component(component);
    let primary = KvIndexer::new_with_pruning(
        cancellation_token.child_token(),
        block_size,
        kv_indexer_metrics.clone(),
        None,
    );
    let lower_tier = LowerTierIndexers::new_with_metrics(1, block_size, Some(kv_indexer_metrics));
    if kv_router_config.kv_index_partial_tails {
        lower_tier.enable_partial_tails();
    }
    let session_updates = session_prefix_index
        .map(|index| SessionUpdateSender::for_legacy(index, primary.clone(), lower_tier.clone()));
    Ok(Indexer::Single {
        primary,
        lower_tier,
        approx,
        primary_records_routing_decisions: false,
        session_updates,
    })
}

/// Predict-on-route side indexer for `router_predicted_ttl_secs`, with the
/// component's indexer metrics.
fn predict_on_route_side_indexer(
    component: &Component,
    kv_router_config: &KvRouterConfig,
    block_size: u32,
    cancellation_token: CancellationToken,
) -> Option<SideIndexer> {
    let ttl_secs = kv_router_config.router_predicted_ttl_secs?;
    tracing::info!(
        ttl_secs,
        "Starting predict-on-route side indexer (short-TTL approximate)"
    );
    Some(SideIndexer::new(
        Duration::from_secs_f64(ttl_secs),
        block_size,
        kv_router_config.router_event_threads as usize,
        KvIndexerMetrics::from_component(component),
        cancellation_token,
    ))
}

#[cfg(any(test, feature = "testing"))]
pub mod test_util {
    use dynamo_kv_events::event::{
        KvCacheEvent, KvCacheEventData, KvCacheStoreData, KvCacheStoredBlockData, RouterEvent,
    };
    use dynamo_kv_events::residency::StorageTier;
    use dynamo_kv_hashing::routing::compute_seq_hash_for_block;
    use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};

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
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_kv_hashing::LocalBlockHash;
    use dynamo_kv_hashing::routing::compute_seq_hash_for_block;
    use dynamo_kv_indexer::host::KvIndexerInterface;
    use dynamo_router_protocol::worker::WorkerWithDpRank;
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

    /// `kv_index_partial_tails` must reach the index the frontend builds, for
    /// both event-driven lane counts: the ZMQ listener accepts tail stores
    /// only for an index that has a tail index.
    #[tokio::test]
    async fn built_indexer_indexes_partial_tails_when_enabled() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        for router_event_threads in [1, 2] {
            for kv_index_partial_tails in [false, true] {
                let component = drt
                    .namespace(format!(
                        "test-ns-partial-tails-{router_event_threads}-{kv_index_partial_tails}"
                    ))
                    .unwrap()
                    .component("router")
                    .unwrap();
                let config = KvRouterConfig {
                    use_kv_events: true,
                    kv_index_partial_tails,
                    router_event_threads,
                    ..Default::default()
                };
                let no_selectors: ModeSelectors = Arc::new(|_| None);
                let indexer = build(
                    &component,
                    &config,
                    4,
                    None,
                    CancellationToken::new(),
                    None,
                    no_selectors,
                )
                .await
                .unwrap();
                assert_eq!(
                    indexer.indexes_partial_tails(),
                    kv_index_partial_tails,
                    "threads={router_event_threads}"
                );
            }
        }
    }

    /// With `router_predicted_ttl_secs` set, a routing decision must predict
    /// the routed hybrid worker's checkpoint on the index the frontend builds
    /// here. Without the prediction the worker's predicted blocks are cut
    /// back to its confirmed checkpoint and predict-on-route gives it nothing.
    #[tokio::test]
    async fn built_indexer_predicts_the_checkpoint_of_a_routed_hybrid_worker() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        for router_event_threads in [1, 2] {
            let component = drt
                .namespace(format!(
                    "test-ns-predicted-checkpoint-{router_event_threads}"
                ))
                .unwrap()
                .component("router")
                .unwrap();
            let config = KvRouterConfig {
                use_kv_events: true,
                router_predicted_ttl_secs: Some(60.0),
                router_event_threads,
                ..Default::default()
            };
            // The index built here has no remote primary, so no selector is asked for.
            let no_selectors: ModeSelectors = Arc::new(|_| None);
            let indexer = build(
                &component,
                &config,
                4,
                None,
                CancellationToken::new(),
                None,
                no_selectors,
            )
            .await
            .unwrap();
            let hybrid = WorkerWithDpRank::new(10, 0);
            let dense = WorkerWithDpRank::new(20, 0);
            indexer.declare_recurrent_layout(hybrid);
            // The declaration is queued on the worker's checkpoint lane, and
            // a prediction is taken only for a declared worker. A dump waits
            // for the lanes.
            indexer.dump_events().await.unwrap();

            let routed: Vec<_> = [11, 12, 13].into_iter().map(LocalBlockHash).collect();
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
            let (Indexer::Single { approx, .. } | Indexer::Concurrent { approx, .. }) = &indexer
            else {
                panic!("the frontend builds a local index here");
            };
            match approx.as_ref().expect("predict-on-route side indexer") {
                SideIndexer::KvIndexer(side) => {
                    let _ = side.flush().await;
                }
                SideIndexer::Concurrent(side) => {
                    let _ = side.flush().await;
                }
            }

            let scores = indexer.find_matches(routed.clone()).await.unwrap();
            assert_eq!(
                scores.scores.get(&dense).copied(),
                Some(3),
                "threads={router_event_threads}"
            );
            assert_eq!(
                scores.scores.get(&hybrid).copied(),
                Some(3),
                "threads={router_event_threads}"
            );
        }
    }
}
