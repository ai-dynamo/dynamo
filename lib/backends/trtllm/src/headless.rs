// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Node-local telemetry without model registration or inference ingress.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, bail, ensure};
use dynamo_backend_common::kv_publisher::{KvEventPublisher, KvEventSourceConfig};
use dynamo_backend_common::{DynamoError, KvEventSource};
use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_runtime::config::HealthStatus;
use dynamo_runtime::distributed::DistributedRuntime;
use dynamo_state_sync::runtime_configs::{RuntimeConfigWatch, runtime_config_watch};
use futures::stream::{FuturesUnordered, StreamExt};
use tokio_util::sync::CancellationToken;

use crate::client::TrtllmClient;
use crate::engine::{RoutingSupervision, TrtllmEngineOptions};
use crate::node::{NODE_METADATA_KEY, NodeMetadata};
use crate::proto as pb;

/// A follower node of a multi-node TensorRT-LLM engine, from
/// [`TrtllmNode::connect`](crate::TrtllmNode::connect). It registers no model
/// and serves no inference: [`relay`](Self::relay) publishes the node's local
/// KV events under its leader's worker.
pub struct TrtllmFollower {
    pub(crate) options: TrtllmEngineOptions,
    pub(crate) node: NodeMetadata,
}

impl TrtllmFollower {
    /// Relay the node's local telemetry until `cancel`, or until the engine,
    /// its leader or a local publisher changes or stops.
    pub async fn relay(self, drt: DistributedRuntime, cancel: CancellationToken) -> Result<()> {
        relay(
            drt,
            self.options,
            self.node,
            cancel,
            RoutingSupervision::PRODUCTION,
        )
        .await
    }
}

pub(crate) async fn relay(
    drt: DistributedRuntime,
    options: TrtllmEngineOptions,
    node: NodeMetadata,
    cancel: CancellationToken,
    supervision: RoutingSupervision,
) -> Result<()> {
    ensure!(
        !options.worker.enable_rl,
        "Telemetry-only sidecars cannot register RL routes"
    );
    let is_encoder = options.worker.disaggregation_mode.is_encode();
    let transport = options.transport;
    let initialization = async {
        let client = TrtllmClient::connect(&options.endpoint, transport).await?;
        let info = client
            .server_info()
            .await?
            .context("Follower metadata disappeared")?;
        ensure!(
            (info.engine_role == pb::EngineRole::Encoder as i32) == is_encoder,
            "sidecar role does not match native encoder role"
        );
        if is_encoder || options.worker.route_to_encoder {
            crate::check_schema_release(&info.schema_release).map_err(anyhow::Error::msg)?;
        }
        ensure!(
            NodeMetadata::from_info(Some(&info))?.as_ref() == Some(&node),
            "Engine incarnation changed during startup"
        );
        let mut sources = if is_encoder {
            Vec::new()
        } else {
            client.kv_event_sources().await?
        };
        let block_size = info
            .capacity
            .as_ref()
            .and_then(|c| c.kv_block_size)
            .unwrap_or(0);
        let dp_size = info
            .parallelism
            .as_ref()
            .and_then(|p| p.data_parallel_size)
            .unwrap_or(1)
            .max(1);
        if !is_encoder {
            sources.retain(|source| !dynamo_openengine::is_grpc_kv_source(source));
            node.select_local_sources(&mut sources)?;
            sources.sort_by_key(|source| source.data_parallel_rank);
            validate_local_sources(&sources, dp_size)?;
            ensure!(
                sources.is_empty() || block_size > 0,
                "Local publisher has no KV block size"
            );
        }
        let common = &options.worker;
        let component = common
            .disaggregation_mode
            .registration_component(&common.component);
        let endpoint = drt
            .namespace(&common.namespace)?
            .component(component)?
            .endpoint(&common.endpoint);
        let configs = runtime_config_watch(&endpoint, cancel.clone()).await?;
        Ok::<_, anyhow::Error>((
            client, info, sources, block_size, dp_size, endpoint, configs,
        ))
    };
    let (client, info, sources, block_size, dp_size, endpoint, mut configs) = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Ok(()),
        result = tokio::time::timeout(transport.startup_deadline, initialization) => {
            result.context("Follower initialization exceeded startup deadline")??
        }
    };
    let wait = async {
        loop {
            if let Some(leader) = matching_leader(&configs.borrow(), &node)? {
                return Ok::<_, anyhow::Error>(leader);
            }
            configs.changed().await.context("Leader discovery closed")?;
        }
    };
    let monitored_sources = (!is_encoder).then_some(sources.as_slice());
    let leader = tokio::select! {
        result = tokio::time::timeout(transport.startup_deadline, wait) => result.context("Timed out waiting for engine leader")??,
        result = monitor_engine(&client, &node, monitored_sources, supervision) => { result?; unreachable!() },
        _ = cancel.cancelled() => return Ok(()),
    };
    let (worker_id, leader_config) = leader;
    ensure!(
        leader_config.data_parallel_size == dp_size && leader_config.data_parallel_start_rank == 0,
        "Leader registration does not cover the engine's DP ranks"
    );
    ensure!(
        sources.is_empty() || node.kv_block_size == block_size,
        "Leader and follower KV block sizes disagree"
    );
    let heartbeat = crate::engine::kv_heartbeat_timeout(
        info.extra
            .as_ref()
            .and_then(|extra| extra.fields.get("kv_event_heartbeat_interval_ms")),
    );
    let mut publishers: Vec<_> = sources
        .iter()
        .map(|source| {
            let KvEventSource::Zmq {
                endpoint: address,
                topic,
                dp_rank: rank,
                heartbeat_timeout,
                idempotent_stores,
                ..
            } = crate::engine::to_kv_event_source(source, heartbeat)?
            else {
                bail!("Local KV event source must use ZMQ")
            };
            KvEventPublisher::new_with_local_indexer_and_worker_id_at(
                endpoint.clone(),
                leader_config.effective_kv_state_endpoint(&endpoint.id()),
                Some(worker_id),
                block_size,
                Some(KvEventSourceConfig::Zmq {
                    endpoint: address,
                    topic,
                    image_token_id: None,
                    video_token_id: None,
                    expected_rank: Some(rank),
                    liveness: heartbeat_timeout.map(|timeout| (rank, timeout)),
                    engine_owned_mm_identity: false,
                    mm_request_cache_scope: false,
                    idempotent_stores,
                    recurrent_groups: None,
                    hash_lookahead_tokens: None,
                    recovery: None,
                }),
                leader_config.enable_local_indexer,
                rank,
                None,
            )
        })
        .collect::<Result<_>>()?;
    let initialize = async {
        futures::future::try_join_all(publishers.iter_mut().map(KvEventPublisher::ready)).await
    };
    tokio::select! {
        result = tokio::time::timeout(transport.startup_deadline, initialize) => {
            result.context("Timed out initializing local KV publishers")??;
        }
        _ = cancel.cancelled() => return Ok(()),
    }
    let mut terminations: FuturesUnordered<_> = publishers
        .iter_mut()
        .map(KvEventPublisher::terminated)
        .collect();
    drt.system_health()
        .lock()
        .set_health_status(HealthStatus::Ready);
    tracing::info!(worker_id, node = %node.node_id, sources = sources.len(), "TRTLLM node-local telemetry ready; no inference registration");
    tokio::select! {
        _ = terminations.next(), if !terminations.is_empty() => {
            bail!("Local KV event publisher stopped; restarting the telemetry sidecar is required")
        }
        result = monitor_engine(&client, &node, monitored_sources, supervision) => result,
        result = monitor_leader(&mut configs, &node, worker_id, &leader_config) => result,
        _ = cancel.cancelled() => Ok(()),
    }
}

fn matching_leader(
    configs: &HashMap<u64, ModelRuntimeConfig>,
    node: &NodeMetadata,
) -> Result<Option<(u64, ModelRuntimeConfig)>> {
    let mut matching = Vec::new();
    for (&id, config) in configs {
        let Some(value) = config.runtime_data.get(NODE_METADATA_KEY) else {
            continue;
        };
        // Unrelated engines may advertise a different metadata version.
        if value.get("engine_id").and_then(serde_json::Value::as_str)
            != Some(node.engine_id.as_str())
        {
            continue;
        }
        let leader: NodeMetadata =
            serde_json::from_value(value.clone()).context("Invalid registered node metadata")?;
        if node.matches_leader(&leader) {
            matching.push((id, config.clone()));
        }
    }
    ensure!(
        matching.len() <= 1,
        "Multiple serving leaders for this engine incarnation"
    );
    Ok(matching.pop())
}

async fn monitor_leader(
    configs: &mut RuntimeConfigWatch,
    node: &NodeMetadata,
    worker_id: u64,
    original: &ModelRuntimeConfig,
) -> Result<()> {
    loop {
        // Check before waiting: discovery may have changed while publishers started.
        let (id, current) = matching_leader(&configs.borrow_and_update(), node)?
            .context("Engine leader disappeared; restart engine and sidecars together")?;
        ensure!(
            id == worker_id
                && current.runtime_data == original.runtime_data
                && current.enable_local_indexer == original.enable_local_indexer
                && current.kv_state_endpoint == original.kv_state_endpoint
                && current.data_parallel_size == original.data_parallel_size
                && current.data_parallel_start_rank == original.data_parallel_start_rank,
            "Engine leader changed; restart engine and sidecars together"
        );
        configs.changed().await.context("Leader discovery closed")?;
    }
}

pub(crate) async fn monitor_engine(
    client: &TrtllmClient,
    node: &NodeMetadata,
    sources: Option<&[pb::KvEventSource]>,
    supervision: RoutingSupervision,
) -> Result<()> {
    let recovery_limit = supervision.metadata_recovery_limit;
    let mut ticks = tokio::time::interval(supervision.metadata_poll_interval);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut deadline = tokio::time::Instant::now() + recovery_limit;
    let mut warned = false;
    loop {
        ticks.tick().await;
        let check = async {
            let info = client
                .server_info()
                .await?
                .context("Local metadata endpoint disappeared")?;
            ensure!(
                NodeMetadata::from_info(Some(&info))?.as_ref() == Some(node),
                "Local engine changed; restart engine and sidecars together"
            );
            if let Some(sources) = sources {
                let mut current_sources = client.kv_event_sources().await?;
                current_sources.retain(|source| !dynamo_openengine::is_grpc_kv_source(source));
                node.select_local_sources(&mut current_sources)?;
                current_sources.sort_by_key(|source| source.data_parallel_rank);
                ensure!(
                    current_sources == sources,
                    "Local event sources changed; restart engine and sidecars together"
                );
            }
            Ok::<_, anyhow::Error>(())
        };
        let attempt_deadline =
            deadline.min(tokio::time::Instant::now() + supervision.metadata_poll_timeout);
        match tokio::time::timeout_at(attempt_deadline, check).await {
            Ok(Ok(())) => {
                deadline = tokio::time::Instant::now() + recovery_limit;
                warned = false;
                continue;
            }
            // Confirmed metadata changes are fatal; only RPC failures may recover.
            Ok(Err(error))
                if !error.downcast_ref::<DynamoError>().is_some_and(|error| {
                    matches!(
                        error.reason().as_str(),
                        "backend.cannot_connect"
                            | "backend.connection_timeout"
                            | "capacity.worker_overloaded"
                    )
                }) =>
            {
                return Err(error);
            }
            result => {
                if !warned {
                    tracing::warn!(
                        ?result,
                        "Native metadata poll failed; retrying for a bounded recovery period"
                    );
                    warned = true;
                }
            }
        }
        ensure!(
            tokio::time::Instant::now() < deadline,
            "Native metadata remained unavailable for {} seconds; withdrawing worker",
            recovery_limit.as_secs_f64()
        );
    }
}

fn validate_local_sources(sources: &[pb::KvEventSource], dp_size: u32) -> Result<()> {
    let mut ranks = HashSet::new();
    for source in sources {
        let rank = crate::engine::validate_kv_source(source, dp_size)?;
        ensure!(ranks.insert(rank), "Duplicate local DP rank {rank}");
    }
    Ok(())
}
