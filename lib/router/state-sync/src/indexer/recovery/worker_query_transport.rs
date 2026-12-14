// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use dynamo_kv_indexer::host::{
    KvStateAgentIdentity, KvStateAgentStatus, WorkerKvQueryKind, WorkerKvQueryRequest,
    WorkerKvQueryResponse, WorkerSessionAffinityEntry,
};
use dynamo_router_protocol::worker::{DpRank, WorkerId};
use dynamo_runtime::{
    component::{Component, Instance},
    discovery::{DiscoveryInstance, DiscoveryQuery},
    pipeline::{AddressedPushRouter, AddressedRequest, AsyncEngine, ManyOut, SingleIn},
    protocols::maybe_error::MaybeError,
    traits::DistributedRuntimeProvider,
};
use futures::{Stream, StreamExt};

use crate::indexer::reply::WorkerKvQueryReply;

#[async_trait]
pub trait WorkerQueryTransport: Send + Sync {
    async fn query_worker(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
        target: Instance,
        start_event_id: Option<u64>,
        end_event_id: Option<u64>,
    ) -> Result<WorkerKvQueryResponse>;
}

pub(crate) struct RuntimeWorkerQueryTransport {
    addressed: Arc<AddressedPushRouter>,
}

impl RuntimeWorkerQueryTransport {
    pub(crate) async fn new(component: &Component) -> Result<Self> {
        Ok(Self {
            addressed: AddressedPushRouter::from_runtime_provider(component).await?,
        })
    }

    pub(crate) async fn query_status(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
        target: Instance,
        expected: KvStateAgentIdentity,
        expected_attachment_generation: Option<u64>,
        timeout: Duration,
    ) -> Result<KvStateAgentStatus> {
        let request = WorkerKvQueryRequest {
            worker_id,
            dp_rank,
            start_event_id: None,
            end_event_id: None,
            supports_tree_dump_failed: true,
            kind: WorkerKvQueryKind::Status {
                expected,
                expected_attachment_generation,
            },
        };
        let response = tokio::time::timeout(timeout, self.query(target, request))
            .await
            .context("KV state-agent status handshake timed out")??;
        match response {
            WorkerKvQueryResponse::Status(status) => Ok(status),
            WorkerKvQueryResponse::Error(message) => {
                anyhow::bail!("KV state-agent status query rejected: {message}")
            }
            _ => anyhow::bail!("unexpected non-status response to a KV state-agent status query"),
        }
    }

    pub(crate) async fn query_state_agent_recovery(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
        target: Instance,
        expected: KvStateAgentIdentity,
        expected_attachment_generation: Option<u64>,
        timeout: Duration,
    ) -> Result<WorkerKvQueryResponse> {
        let request = WorkerKvQueryRequest {
            worker_id,
            dp_rank,
            start_event_id: None,
            end_event_id: None,
            supports_tree_dump_failed: true,
            kind: WorkerKvQueryKind::StateAgentRecovery {
                expected,
                expected_attachment_generation,
            },
        };
        tokio::time::timeout(timeout, self.query(target, request))
            .await
            .context("KV state-agent recovery timed out")?
    }

    async fn query(
        &self,
        instance: Instance,
        request: WorkerKvQueryRequest,
    ) -> Result<WorkerKvQueryResponse> {
        let instance_id = instance.instance_id;
        let endpoint_name = instance.endpoint.clone();
        let addressed_request =
            SingleIn::new(request).map(|req| AddressedRequest::for_instance(req, instance));
        let mut stream: ManyOut<WorkerKvQueryReply> = self
            .addressed
            .generate(addressed_request)
            .await
            .with_context(|| {
                format!(
                    "Failed to send worker KV query via endpoint {endpoint_name} instance {instance_id}"
                )
            })?;
        let reply = stream
            .next()
            .await
            .context("Worker KV query returned an empty response stream")?;
        if let Some(err) = reply.err() {
            return Err(err).context("Worker KV query response error");
        }
        Ok(reply.into())
    }
}

#[async_trait]
impl WorkerQueryTransport for RuntimeWorkerQueryTransport {
    async fn query_worker(
        &self,
        worker_id: WorkerId,
        dp_rank: DpRank,
        target: Instance,
        start_event_id: Option<u64>,
        end_event_id: Option<u64>,
    ) -> Result<WorkerKvQueryResponse> {
        let request = WorkerKvQueryRequest {
            worker_id,
            dp_rank,
            start_event_id,
            end_event_id,
            supports_tree_dump_failed: true,
            kind: WorkerKvQueryKind::Recovery,
        };
        self.query(target, request).await.with_context(|| {
            format!("worker KV recovery query failed for worker {worker_id} rank {dp_rank}")
        })
    }
}

/// Name prefix of the endpoint a worker serves its local KV indexer queries on, one per KV
/// event source. The worker builds the name with [`worker_kv_query_endpoint_name`], and
/// [`recover_worker_session_affinity`] finds the endpoints by this prefix.
const WORKER_KV_QUERY_ENDPOINT_PREFIX: &str = "worker_kv_query_source_";

/// The name of the worker KV query endpoint of the event source `publisher_id`.
pub fn worker_kv_query_endpoint_name(publisher_id: u64) -> String {
    format!("{WORKER_KV_QUERY_ENDPOINT_PREFIX}{publisher_id:x}")
}

/// Session snapshot queries in flight at once. Each is one small request to a different
/// worker, and a worker that never answers holds its slot for the whole timeout.
const SESSION_SNAPSHOT_QUERY_CONCURRENCY: usize = 256;

/// Ask every `worker_kv_query_source_*` endpoint on `component` for the session-affinity
/// bindings it recorded, leaving out sessions idle for `max_idle` or longer, and yield each
/// worker's reply as it arrives.
///
/// The queries run concurrently, so one slow worker does not hold back the others. A worker
/// older than `WorkerKvQueryKind::SessionSnapshot` cannot decode the query and sends no
/// reply: it is skipped when `timeout` expires, and it logs the failed decode.
pub async fn recover_worker_session_affinity(
    component: &Component,
    max_idle: Duration,
    timeout: Duration,
) -> Result<impl Stream<Item = (WorkerId, Vec<WorkerSessionAffinityEntry>)> + Send + 'static> {
    let transport = Arc::new(RuntimeWorkerQueryTransport::new(component).await?);
    let endpoints = component
        .drt()
        .discovery()
        .list(DiscoveryQuery::ComponentEndpoints {
            namespace: component.namespace().name(),
            component: component.name().to_string(),
        })
        .await?
        .into_iter()
        .filter_map(|spec| match spec {
            DiscoveryInstance::Endpoint(instance)
                if instance
                    .endpoint
                    .starts_with(WORKER_KV_QUERY_ENDPOINT_PREFIX) =>
            {
                Some(instance)
            }
            _ => None,
        });
    let max_idle_ms = Some(max_idle.as_millis() as u64);

    let replies = futures::stream::iter(endpoints)
        .map(move |instance| {
            let transport = Arc::clone(&transport);
            async move {
                let instance_id = instance.instance_id;
                let request = WorkerKvQueryRequest {
                    worker_id: instance_id,
                    dp_rank: 0,
                    start_event_id: None,
                    end_event_id: None,
                    supports_tree_dump_failed: true,
                    kind: WorkerKvQueryKind::SessionSnapshot { max_idle_ms },
                };
                match tokio::time::timeout(timeout, transport.query(instance, request)).await {
                    Ok(Ok(WorkerKvQueryResponse::SessionSnapshot {
                        worker_id,
                        sessions,
                    })) => Some((worker_id, sessions)),
                    Ok(Ok(_)) => {
                        tracing::debug!(
                            instance_id,
                            "worker answered the session snapshot query with another response kind"
                        );
                        None
                    }
                    Ok(Err(error)) => {
                        tracing::debug!(
                            %error,
                            instance_id,
                            "skipping worker session-affinity recovery (unsupported or unavailable)"
                        );
                        None
                    }
                    Err(_) => {
                        tracing::debug!(
                            instance_id,
                            "timed out querying worker session-affinity snapshot"
                        );
                        None
                    }
                }
            }
        })
        .buffer_unordered(SESSION_SNAPSHOT_QUERY_CONCURRENCY)
        .filter_map(std::future::ready);
    Ok(replies)
}
