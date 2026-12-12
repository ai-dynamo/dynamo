// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The ZMQ-direct ingress: workers publish KV events to endpoints the catalog
//! record names, and the worker registry runs a listener per data-parallel rank.

use std::sync::{Arc, OnceLock};

use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

use crate::services::indexer::backend::Indexer;
use crate::services::indexer::registry::{IndexRegistry, WorkerRegistry};
use dynamo_router_protocol::identity::RoutingPartitionId;
use dynamo_scheduler::host::{KvEventIngress, SelectionError, WorkerCatalogRecord};

/// One ZMQ SUB socket per worker rank on the engine's KV-event publisher, with
/// gap replay from the engine's replay endpoint when it advertises one.
#[derive(Default)]
pub struct ZmqDirectIngress {
    /// The listener registry, created at `attach` over the core's index registry.
    listeners: OnceLock<Arc<WorkerRegistry>>,
}

impl std::fmt::Debug for ZmqDirectIngress {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ZmqDirectIngress")
            .field("attached", &self.listeners.get().is_some())
            .finish()
    }
}

impl ZmqDirectIngress {
    /// The listener registry; `None` until the core attaches this ingress.
    #[cfg(any(test, feature = "http", feature = "peer-recovery"))]
    pub(crate) fn listeners(&self) -> Option<&Arc<WorkerRegistry>> {
        self.listeners.get()
    }

    fn registry(&self) -> &WorkerRegistry {
        self.listeners
            .get()
            .expect("ZmqDirectIngress used before the selection core attached it")
    }

    /// Release listeners created by this ingress from their buffering phase.
    pub(crate) fn start_listeners(&self) {
        self.registry().start_listeners();
    }

    pub(crate) fn listeners_started(&self) -> bool {
        self.registry().listeners_started()
    }

    pub(crate) async fn wait_for_listeners_buffering(&self) -> anyhow::Result<()> {
        self.registry().wait_for_listeners_buffering().await
    }

    pub(crate) async fn wait_for_listeners_active(&self) -> anyhow::Result<()> {
        self.registry().wait_for_listeners_active().await
    }
}

#[async_trait]
impl KvEventIngress for ZmqDirectIngress {
    fn attach(&self, index: &Arc<IndexRegistry>, cancel_token: CancellationToken) {
        let _ = self.listeners.set(Arc::new(WorkerRegistry::with_index(
            index.clone(),
            cancel_token,
        )));
    }

    fn open(&self, index: &IndexRegistry, key: &RoutingPartitionId, block_size: u32) -> Indexer {
        index.get_or_create_indexer(key.clone(), block_size)
    }

    fn missing_metadata(&self, record: &WorkerCatalogRecord) -> Vec<String> {
        let endpoints = record.listener_endpoints();
        let mut missing: Vec<String> = record
            .dp_ranks()
            .filter(|rank| {
                endpoints
                    .get(rank)
                    .is_none_or(|endpoint| endpoint.is_empty())
            })
            .map(|rank| format!("kv_events endpoint is required for dp_rank {rank}"))
            .collect();
        // The replay protocol carries no rank, and each rank opens its own socket.
        if record.dp_size() > 1 && record.replay_endpoint.is_some() {
            missing.push("replay_endpoint is supported only for data_parallel_size 1".to_string());
        }
        missing
    }

    async fn reconcile(
        &self,
        previous: Option<&WorkerCatalogRecord>,
        record: &WorkerCatalogRecord,
    ) -> Result<(), SelectionError> {
        let registry = self.registry();
        let block_size = record
            .block_size
            .ok_or_else(|| SelectionError::BadRequest("block_size is required".to_string()))?;
        let endpoints = record.listener_endpoints();
        for (rank, endpoint) in &endpoints {
            crate::services::common::zmq::validate_endpoint(endpoint).map_err(|error| {
                SelectionError::BadRequest(format!(
                    "invalid kv_events endpoint for worker {} dp_rank {rank}: {error}",
                    record.worker_id
                ))
            })?;
        }
        if let Some(endpoint) = record.replay_endpoint.as_deref() {
            crate::services::common::zmq::validate_endpoint(endpoint).map_err(|error| {
                SelectionError::BadRequest(format!(
                    "invalid replay endpoint for worker {}: {error}",
                    record.worker_id
                ))
            })?;
        }
        let ranks: std::collections::HashSet<_> = record.dp_ranks().collect();
        let mut retained = std::collections::HashSet::new();
        if let Some(previous) = previous {
            let old_endpoints = previous.listener_endpoints();
            for rank in previous.dp_ranks() {
                // A schedulable record can lack its listener when an earlier
                // update was cancelled mid-deregistration.
                let listener_present = registry.has_listener(record.worker_id, rank);
                if listener_present
                    && ranks.contains(&rank)
                    && old_endpoints.get(&rank) == endpoints.get(&rank)
                    && previous.replay_endpoint == record.replay_endpoint
                    && previous.engine_owned_mm_identity.unwrap_or(false)
                        == record.engine_owned_mm_identity.unwrap_or(false)
                    && previous.mm_request_cache_scope.unwrap_or(false)
                        == record.mm_request_cache_scope.unwrap_or(false)
                    && previous.idempotent_stores.unwrap_or(false)
                        == record.idempotent_stores.unwrap_or(false)
                {
                    retained.insert(rank);
                } else if listener_present {
                    registry
                        .deregister_dp_rank(
                            record.worker_id,
                            rank,
                            &previous.model_name,
                            &previous.routing_group,
                        )
                        .await
                        .map_err(|error| SelectionError::Internal(error.to_string()))?;
                } else {
                    registry
                        .remove_dp_rank_blocks(record.worker_id, rank, &previous.key())
                        .await;
                }
            }
        }
        let mut endpoints: Vec<_> = endpoints
            .into_iter()
            .filter(|(rank, _)| ranks.contains(rank) && !retained.contains(rank))
            .collect();
        endpoints.sort_by_key(|(rank, _)| *rank);
        for (dp_rank, endpoint) in endpoints {
            registry
                .register(
                    record.worker_id,
                    endpoint,
                    dp_rank,
                    record.model_name.clone(),
                    record.routing_group.clone(),
                    block_size,
                    record.replay_endpoint.clone(),
                    record.engine_owned_mm_identity.unwrap_or(false),
                    record.mm_request_cache_scope.unwrap_or(false),
                    record.idempotent_stores.unwrap_or(false),
                )
                .await
                .map_err(|error| SelectionError::BadRequest(error.to_string()))?;
        }
        Ok(())
    }

    async fn detach(&self, record: &WorkerCatalogRecord) {
        let registry = self.registry();
        if registry.has_worker(record.worker_id) {
            if let Err(error) = registry
                .deregister(record.worker_id, &record.model_name, &record.routing_group)
                .await
            {
                tracing::debug!(
                    worker_id = record.worker_id,
                    error = %error,
                    "indexer deregistration skipped or failed"
                );
            }
            return;
        }
        // No listeners for `record` (events disabled or a remote primary): drop what
        // an approximate or side index recorded for the worker.
        registry
            .remove_worker_blocks(record.worker_id, &record.key())
            .await;
    }
}
