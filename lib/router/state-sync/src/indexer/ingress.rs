// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The frontend's KV-event ingress: builds the router's index and feeds it from
//! the Dynamo runtime (event plane subscription with per-rank recovery, and the
//! served-indexer endpoint when configured). Worker membership comes from the
//! KV-source membership watch, so the per-worker catalog hooks are no-ops.

use std::sync::Arc;

use anyhow::Result;
use dynamo_kv_indexer::host::{SessionPrefixIndexer, StoredBlockObserver};
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::worker_selection::WorkerInputs;
use dynamo_router_protocol::identity::RoutingPartitionId;
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_runtime::component::Endpoint;
use dynamo_runtime::pipeline::ModeSelectors;
use dynamo_scheduler::host::{IndexRegistry, KvEventIngress};
use tokio_util::sync::CancellationToken;

use super::{
    Indexer, KvEventSourceRequirement, KvEventSubscriptionHandle, ServedIndexerMode,
    ensure_served_indexer_service, start_subscriber,
};
use crate::membership::KvSourceMembershipWatch;

pub struct RuntimeIngressArgs<'a> {
    pub endpoint: &'a Endpoint,
    pub kv_router_config: &'a KvRouterConfig,
    pub block_size: u32,
    pub model_name: Option<&'a str>,
    pub worker_role: Option<WorkerType>,
    pub metric_worker_type: &'static str,
    /// Combined policy inputs. Without CACHE, no routing indexer is created.
    pub worker_inputs: WorkerInputs,
    pub kv_event_source_requirement: KvEventSourceRequirement,
    pub kv_source_membership: Option<KvSourceMembershipWatch>,
    pub cancellation_token: CancellationToken,
    pub session_prefix_index: Option<Arc<SessionPrefixIndexer>>,
    /// Told of every stored event, from the first one the index is given.
    pub stored_block_observer: Option<Arc<dyn StoredBlockObserver>>,
    /// Router-mode selectors for the remote indexer's request-plane routers.
    pub remote_indexer_selectors: ModeSelectors,
}

pub struct RuntimeIngress {
    indexer: Indexer,
    subscription: parking_lot::Mutex<Option<KvEventSubscriptionHandle>>,
    _served: Option<super::ServedIndexerHandle>,
}

impl RuntimeIngress {
    pub async fn start(args: RuntimeIngressArgs<'_>) -> Result<Arc<Self>> {
        let RuntimeIngressArgs {
            endpoint,
            kv_router_config,
            block_size,
            model_name,
            worker_role,
            metric_worker_type,
            worker_inputs,
            kv_event_source_requirement,
            kv_source_membership,
            cancellation_token,
            session_prefix_index,
            stored_block_observer,
            remote_indexer_selectors,
        } = args;
        let component = endpoint.component();
        let index_required = worker_inputs.reads_kv_index();
        let indexer = if index_required {
            super::build(
                component,
                kv_router_config,
                block_size,
                model_name,
                cancellation_token.child_token(),
                session_prefix_index,
                remote_indexer_selectors,
            )
            .await?
        } else {
            Indexer::None
        };

        // Before the subscription, which starts with the blocks the workers already hold.
        if let Some(observer) = stored_block_observer
            && !(kv_event_source_requirement.should_subscribe()
                && indexer.set_stored_observer(observer))
        {
            tracing::warn!(
                "The shared KV cache learns its blocks from KV events, which this router does not index; it will find no shared hits"
            );
        }

        let subscription = if index_required && kv_event_source_requirement.should_subscribe() {
            let membership_watch = kv_source_membership.ok_or_else(|| {
                anyhow::anyhow!(
                    "KV source membership watch is required when local KV event subscription is enabled"
                )
            })?;
            Some(
                start_subscriber(
                    endpoint.clone(),
                    indexer.clone(),
                    membership_watch,
                    block_size,
                    model_name.unwrap_or("unknown").to_string(),
                    worker_role,
                    kv_event_source_requirement,
                    metric_worker_type,
                    cancellation_token.child_token(),
                )
                .await?,
            )
        } else {
            tracing::info!(
                requirement = %kv_event_source_requirement,
                index_required = index_required,
                use_kv_events = kv_router_config.use_kv_events,
                use_remote_indexer = kv_router_config.use_remote_indexer,
                "Skipping KV event subscription"
            );
            None
        };

        let served = if kv_router_config.serve_indexer {
            let model_name = model_name.ok_or_else(|| {
                anyhow::anyhow!("model_name is required when serve_indexer is configured")
            })?;
            Some(
                ensure_served_indexer_service(
                    component.clone(),
                    ServedIndexerMode::from_use_kv_events(kv_router_config.use_kv_events),
                    model_name.to_string(),
                    indexer.clone(),
                )
                .await?,
            )
        } else {
            None
        };

        Ok(Arc::new(Self {
            indexer,
            subscription: parking_lot::Mutex::new(subscription),
            _served: served,
        }))
    }

    pub fn indexer(&self) -> &Indexer {
        &self.indexer
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn has_subscription(&self) -> bool {
        self.subscription.lock().is_some()
    }

    pub fn set_task_guard(&self, task_guard: dynamo_runtime::engine::EngineContextGuard) {
        if let Some(subscription) = self.subscription.lock().as_mut() {
            subscription.set_task_guard(task_guard);
        }
    }
}

#[async_trait::async_trait]
impl KvEventIngress for RuntimeIngress {
    fn open(&self, _index: &IndexRegistry, _key: &RoutingPartitionId, _block_size: u32) -> Indexer {
        self.indexer.clone()
    }
}
