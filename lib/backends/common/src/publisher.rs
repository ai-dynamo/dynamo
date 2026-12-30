// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-side wiring for KV-aware-routing publishers.
//!
//! Two surfaces, both event-driven (no polling, no GIL on framework side):
//!
//! - [`KvEventPublisher`] (per dp_rank) — wired from the engine's
//!   [`KvEventSource`] declarations. Engine pushes stored/removed events
//!   to the publisher; framework relays to NATS.
//! - [`SnapshotPublisher`] — single per-worker handle for per-rank
//!   `ComponentSnapshot` writes. Engine pushes; publisher atomically
//!   updates the Rust `ComponentGauges` (for /metrics) AND the
//!   per-rank `WorkerMetricsPublisher` (for KV router NATS signal)
//!   inline.

use std::collections::HashMap;
use std::sync::Arc;

use dynamo_runtime::component::Endpoint;
use dynamo_runtime::protocols::EndpointId;

use crate::engine::KvEventSource;
use crate::error::{BackendError, DynamoError, ErrorType, invalid_argument};
use crate::first_token::FirstTokenSource;
use crate::kv_publisher::{KvEventPublisher, KvEventSourceConfig, WorkerMetricsPublisher};
use crate::metrics::{ComponentGauges, EngineMetrics};
use crate::snapshot_publisher::SnapshotPublisher;

/// Live publisher handles owned by `Worker` for the lifetime of serving.
/// They keep the underlying publishers alive; there is no task to join during cleanup.
pub(crate) struct PublisherHandles {
    #[allow(dead_code)]
    kv_publishers: Vec<Arc<KvEventPublisher>>,
    /// Stashed so the engine's `Arc<SnapshotPublisher>` reference stays
    /// valid for the worker's lifetime. Engines drop their copy when
    /// they shut down; we keep ours so the `WorkerMetricsPublisher`s
    /// inside don't drop their NATS endpoints prematurely.
    #[allow(dead_code)]
    snapshot_publisher: Option<Arc<SnapshotPublisher>>,
    first_token_source: Option<FirstTokenSource>,
    /// Set only when KV publishers were built for sources declaring it.
    recurrent_groups: Option<Vec<u32>>,
}

impl PublisherHandles {
    pub(crate) fn first_token_source(&self) -> Option<FirstTokenSource> {
        self.first_token_source.clone()
    }

    /// Recurrent cache groups whose checkpoints the KV publishers publish.
    pub(crate) fn recurrent_groups(&self) -> Option<&[u32]> {
        self.recurrent_groups.as_deref()
    }

    pub(crate) fn lifecycle_only(first_token_source: Option<FirstTokenSource>) -> Self {
        Self {
            kv_publishers: Vec::new(),
            snapshot_publisher: None,
            first_token_source,
            recurrent_groups: None,
        }
    }
}

/// The recurrent groups the sources declare. One layout covers the whole
/// worker, so every source must declare the same list or none.
fn declared_recurrent_groups(sources: &[KvEventSource]) -> Result<Option<Vec<u32>>, DynamoError> {
    let mut declared = sources.iter().map(|source| match source {
        KvEventSource::Zmq {
            recurrent_groups, ..
        } => recurrent_groups.as_ref(),
        KvEventSource::Push { .. } => None,
    });
    let Some(first) = declared.next() else {
        return Ok(None);
    };
    if declared.any(|groups| groups != first) {
        return Err(invalid_argument(
            "KV event sources declare different recurrent groups; every source must declare the same list or none",
        ));
    }
    Ok(first.cloned())
}

// Sync — `KvEventPublisher::new_with_local_indexer` doesn't await. The
// snapshot router-publisher construction below is async because
// `create_endpoint` does.
fn setup_kv_publishers(
    endpoint: &Endpoint,
    kv_state_endpoint: &EndpointId,
    sources: Vec<KvEventSource>,
    kv_cache_block_size: u32,
    enable_local_indexer: bool,
) -> Result<Vec<Arc<KvEventPublisher>>, DynamoError> {
    let mut publishers = Vec::with_capacity(sources.len());
    for source in sources {
        let dp_rank = source.dp_rank();
        let (source_config, on_ready) = match source {
            KvEventSource::Zmq {
                endpoint,
                topic,
                image_token_id,
                heartbeat_timeout,
                idempotent_stores,
                recurrent_groups,
                ..
            } => (
                Some(KvEventSourceConfig::Zmq {
                    endpoint,
                    topic,
                    image_token_id,
                    video_token_id: None,
                    expected_rank: Some(dp_rank),
                    liveness: heartbeat_timeout.map(|timeout| (dp_rank, timeout)),
                    engine_owned_mm_identity: false,
                    mm_request_cache_scope: false,
                    idempotent_stores,
                    recurrent_groups,
                    // The registration names only `enable_eagle`, which cannot
                    // describe a wider lookahead, so nothing is checked here.
                    hash_lookahead_tokens: None,
                    recovery: None,
                }),
                None,
            ),
            KvEventSource::Push { on_ready, .. } => (None, Some(on_ready)),
        };
        let publisher = KvEventPublisher::new_with_local_indexer_at(
            endpoint.clone(),
            kv_state_endpoint.clone(),
            kv_cache_block_size,
            source_config,
            enable_local_indexer,
            dp_rank,
            None,
        )
        .map_err(|e| publisher_err(format!("kv publisher setup (dp_rank={dp_rank}): {e}")))?;
        let publisher = Arc::new(publisher);
        if let Some(on_ready) = on_ready {
            // Partial-success: engines whose on_ready ran before this failure
            // have already started threads. The unwind path runs
            // `engine.cleanup` (see `Worker::cleanup_once`), which is the
            // sole hook for joining them.
            on_ready(publisher.clone()).map_err(|e| {
                publisher_err(format!("kv publisher on_ready (dp_rank={dp_rank}): {e}"))
            })?;
        }
        publishers.push(publisher);
    }
    Ok(publishers)
}

/// Build one `WorkerMetricsPublisher` per declared dp_rank. Each owns a
/// NATS endpoint advertising the rank's `kv_used_blocks` signal to the
/// KV router. Constructed eagerly so the `SnapshotPublisher` can route
/// per-rank writes inline.
async fn build_router_publishers(
    endpoint: &Endpoint,
    dp_ranks: &[u32],
) -> Result<HashMap<u32, Arc<WorkerMetricsPublisher>>, DynamoError> {
    let mut out = HashMap::with_capacity(dp_ranks.len());
    for &dp_rank in dp_ranks {
        let publisher = WorkerMetricsPublisher::new().map_err(|e| {
            publisher_err(format!("metrics publisher new (dp_rank={dp_rank}): {e}"))
        })?;
        publisher
            .create_endpoint(endpoint.clone())
            .await
            .map_err(|e| {
                publisher_err(format!(
                    "metrics publisher endpoint (dp_rank={dp_rank}): {e}"
                ))
            })?;
        out.insert(dp_rank, Arc::new(publisher));
    }
    Ok(out)
}

fn publisher_err(message: String) -> DynamoError {
    // Publisher construction errors are almost always NATS-reach related.
    DynamoError::builder()
        .error_type(ErrorType::Backend(BackendError::CannotConnect))
        .message(message)
        .build()
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn setup_publishers(
    endpoint: &Endpoint,
    kv_state_endpoint: &EndpointId,
    engine_metrics: &EngineMetrics,
    kv_sources: Vec<KvEventSource>,
    dp_ranks: Vec<u32>,
    on_publisher_ready: Option<crate::engine::OnSnapshotPublisherReady>,
    kv_cache_block_size: Option<u32>,
    enable_local_indexer: bool,
    first_token_source: Option<FirstTokenSource>,
) -> Result<PublisherHandles, DynamoError> {
    // KV event publishers require the engine's block size; without it, the
    // router can't translate token IDs into cache blocks. Snapshot publisher
    // is independent — load reporting works regardless of cache structure.
    let (kv_publishers, recurrent_groups) = if let Some(block_size) = kv_cache_block_size {
        let recurrent_groups = declared_recurrent_groups(&kv_sources)?;
        let publishers = setup_kv_publishers(
            endpoint,
            kv_state_endpoint,
            kv_sources,
            block_size,
            enable_local_indexer,
        )?;
        (publishers, recurrent_groups)
    } else {
        if !kv_sources.is_empty() {
            tracing::warn!(
                "engine declared {} kv_event_sources but kv_cache_block_size is None; skipping KV event publishers",
                kv_sources.len()
            );
        }
        (Vec::new(), None)
    };

    let snapshot_publisher = if dp_ranks.is_empty() {
        None
    } else {
        let router_publishers = build_router_publishers(endpoint, &dp_ranks).await?;
        let gauges = Arc::new(ComponentGauges::new(engine_metrics, &dp_ranks)?);
        let publisher = Arc::new(SnapshotPublisher::new(gauges, router_publishers));
        if let Some(on_ready) = on_publisher_ready {
            on_ready(publisher.clone())
                .map_err(|e| publisher_err(format!("snapshot publisher on_ready: {e}")))?;
        }
        Some(publisher)
    };

    Ok(PublisherHandles {
        kv_publishers,
        snapshot_publisher,
        first_token_source,
        recurrent_groups,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zmq_source(dp_rank: u32, recurrent_groups: Option<Vec<u32>>) -> KvEventSource {
        KvEventSource::Zmq {
            endpoint: format!("tcp://127.0.0.1:{}", 5557 + dp_rank),
            topic: String::new(),
            dp_rank,
            image_token_id: None,
            heartbeat_timeout: None,
            idempotent_stores: false,
            recurrent_groups,
        }
    }

    #[test]
    fn sources_declare_one_recurrent_layout_or_none() {
        let declared = |groups: [Option<Vec<u32>>; 2]| {
            let [first, second] = groups;
            declared_recurrent_groups(&[zmq_source(0, first), zmq_source(1, second)])
        };
        assert_eq!(declared([None, None]).unwrap(), None);
        assert_eq!(
            declared([Some(vec![1, 2]), Some(vec![1, 2])]).unwrap(),
            Some(vec![1, 2])
        );
        for mismatched in [
            [Some(vec![1, 2]), None],
            [None, Some(vec![1, 2])],
            [Some(vec![1, 2]), Some(vec![1])],
        ] {
            assert_eq!(
                declared(mismatched).unwrap_err().error_type(),
                ErrorType::Backend(BackendError::InvalidArgument)
            );
        }
        let push = KvEventSource::Push {
            on_ready: Box::new(|_| Ok(())),
            dp_rank: 1,
        };
        assert!(declared_recurrent_groups(&[zmq_source(0, Some(vec![1])), push]).is_err());
        assert_eq!(declared_recurrent_groups(&[]).unwrap(), None);
    }

    #[tokio::test]
    async fn kv_publishers_carry_the_declared_recurrent_layout() {
        let runtime = dynamo_runtime::Runtime::from_current().unwrap();
        let drt = dynamo_runtime::DistributedRuntime::new(
            runtime,
            dynamo_runtime::distributed::DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let endpoint = drt
            .namespace("recurrent_layout_ns")
            .unwrap()
            .component("worker")
            .unwrap()
            .endpoint("generate");
        let metrics = EngineMetrics::from_hierarchy(endpoint.clone());
        let kv_state_endpoint = endpoint.id();
        let setup = |groups: Option<Vec<u32>>, block_size, enable_local_indexer| {
            setup_publishers(
                &endpoint,
                &kv_state_endpoint,
                &metrics,
                vec![zmq_source(0, groups.clone()), zmq_source(1, groups)],
                Vec::new(),
                None,
                block_size,
                enable_local_indexer,
                None,
            )
        };

        let handles = setup(Some(vec![1, 2]), Some(16), true).await.unwrap();
        assert_eq!(handles.kv_publishers.len(), 2);
        assert_eq!(handles.recurrent_groups(), Some([1, 2].as_slice()));
        drop(handles);
        let handles = setup(None, Some(16), true).await.unwrap();
        assert_eq!(handles.recurrent_groups(), None);
        drop(handles);
        // Without a block size no KV publisher is built, so nothing is advertised.
        let handles = setup(Some(vec![1, 2]), None, true).await.unwrap();
        assert_eq!(handles.recurrent_groups(), None);
        // The publisher's guard sees the layout: without the local indexer a
        // restarted router could not recover the checkpoints.
        assert!(setup(Some(vec![1, 2]), Some(16), false).await.is_err());
        drt.shutdown();
    }
}
