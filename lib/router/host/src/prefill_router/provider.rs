// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the prefill hop needs from the owner of the prefill endpoint's shared state.

use std::sync::Arc;

use dynamo_kv_router::config::KvRouterConfig;
use dynamo_model_card::local_model::runtime_config::DisaggregatedEndpoint;
use dynamo_router_protocol::{worker::WorkerId, worker_type::WorkerType};
use dynamo_runtime::{
    component::{Client, Endpoint},
    pipeline::async_trait,
    protocols::EndpointId,
};
use dynamo_scheduler::host::{PrefillLoadEstimator, RoutingConstraints};
use dynamo_state_sync::{load::SchedulerLoadSender, runtime_configs::RuntimeConfigWatch};
use tokio_util::sync::CancellationToken;

use crate::{KvRouter, SelectionPolicySource};

/// What the prefill hop reads from the runtime config of the prefill worker it selected. The
/// default is the answer for an unknown worker.
#[derive(Debug, Default)]
pub struct PrefillWorkerInfo {
    /// The bootstrap endpoint this worker publishes for the prefill-to-decode handoff.
    pub disaggregated_endpoint: Option<DisaggregatedEndpoint>,
    /// The worker's `data_parallel_size`, which encodes the prefill DP rank into the bootstrap
    /// room.
    pub data_parallel_size: Option<u32>,
    /// Whether this worker advertises `DISAGG_PREFILL_CANCEL_ANYTIME_V1`.
    pub supports_cancel_anytime: bool,
    /// The topology constraints decode must satisfy to receive this prefill worker's KV.
    pub kv_transfer_constraints: Option<RoutingConstraints>,
}

/// What [`PrefillEndpointProvider::kv_chooser_for_with_policy_and_client`] needs to build the
/// `KvRouter` of one prefill worker set.
pub struct PrefillKvRouterArgs {
    pub client: Client,
    pub kv_cache_block_size: u32,
    pub policy: SelectionPolicySource,
    pub kv_router_config: Option<KvRouterConfig>,
    pub prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
    pub worker_role: Option<WorkerType>,
    pub metric_worker_type: &'static str,
    pub model_name: Option<String>,
    pub lookahead_tokens: u32,
    pub scheduler_load: SchedulerLoadSender,
    pub cancellation_token: CancellationToken,
}

/// The worker sets of a draft model, for the session order of speculative decoding.
#[derive(Clone)]
pub struct DraftModelPools {
    /// The decode endpoint of the draft model. Its workers are the adapters.
    pub adapters: Endpoint,
    /// The prefill router of the draft model. It selects the draft prefill server.
    pub prefill: Option<Arc<super::PrefillRouter>>,
}

/// The per-endpoint state a prefill worker set shares with every other router of its endpoint,
/// as far as [`PrefillRouter`](super::PrefillRouter) needs it: the runtime configs its workers
/// publish, and the `KvRouter` built on them.
///
/// The model manager owns that state (the runtime-config watch, the KV event-source membership,
/// the shared cache client, the LoRA domain) and implements this trait. The prefill hop is below
/// the model manager and reaches it only through here.
#[async_trait]
pub trait PrefillEndpointProvider: Send + Sync {
    /// Start, or reuse, the watch of the endpoint's per-worker runtime configs. The per-worker
    /// lookup below answers only for endpoints that have one.
    async fn get_or_create_runtime_config_watcher(
        &self,
        endpoint: &Endpoint,
    ) -> anyhow::Result<RuntimeConfigWatch>;

    /// What the prefill hop needs from this worker's runtime config, in one read of the
    /// endpoint's configs: the hop asks once per request. Fails when the worker's KV transfer
    /// topology is required and cannot be derived.
    fn prefill_worker_info(
        &self,
        endpoint_id: &EndpointId,
        worker_id: WorkerId,
    ) -> anyhow::Result<PrefillWorkerInfo>;

    /// Build the `KvRouter` of the worker set behind `args.client`.
    async fn kv_chooser_for_with_policy_and_client(
        &self,
        args: PrefillKvRouterArgs,
    ) -> anyhow::Result<Arc<KvRouter>>;

    /// The worker sets of the draft model `model`. `None` when the model has no decode worker
    /// set. Only the session order of speculative decoding uses this.
    fn draft_model_pools(&self, _model: &str) -> Option<DraftModelPools> {
        None
    }

    /// The value of `key` in the `runtime_data` of the card of one worker. The lookup answers
    /// only for endpoints that have a runtime-config watch.
    fn worker_runtime_data(
        &self,
        _endpoint_id: &EndpointId,
        _worker_id: WorkerId,
        _key: &str,
    ) -> Option<serde_json::Value> {
        None
    }
}

/// A test provider backed by the endpoint runtime-config watch, without shared cache or LoRA.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct TestEndpointProvider {
    pub(crate) configs:
        parking_lot::Mutex<std::collections::HashMap<EndpointId, RuntimeConfigWatch>>,
    pub(crate) draft_pools: parking_lot::Mutex<Option<DraftModelPools>>,
}

#[cfg(test)]
#[async_trait]
impl PrefillEndpointProvider for TestEndpointProvider {
    async fn get_or_create_runtime_config_watcher(
        &self,
        endpoint: &Endpoint,
    ) -> anyhow::Result<RuntimeConfigWatch> {
        use dynamo_runtime::traits::DistributedRuntimeProvider;
        if let Some(configs) = self.configs.lock().get(&endpoint.id()).cloned() {
            return Ok(configs);
        }
        let configs = dynamo_state_sync::runtime_configs::runtime_config_watch(
            endpoint,
            endpoint.drt().primary_token(),
        )
        .await?;
        Ok(self
            .configs
            .lock()
            .entry(endpoint.id())
            .or_insert(configs)
            .clone())
    }

    fn prefill_worker_info(
        &self,
        endpoint: &EndpointId,
        worker: WorkerId,
    ) -> anyhow::Result<PrefillWorkerInfo> {
        use dynamo_model_card::local_model::runtime_config::DISAGG_PREFILL_CANCEL_ANYTIME_V1;
        let configs = self.configs.lock();
        let Some(configs) = configs.get(endpoint) else {
            return Ok(PrefillWorkerInfo::default());
        };
        let configs = configs.borrow();
        Ok(configs
            .get(&worker)
            .map_or_else(PrefillWorkerInfo::default, |config| PrefillWorkerInfo {
                disaggregated_endpoint: config.disaggregated_endpoint.clone(),
                data_parallel_size: Some(config.data_parallel_size),
                supports_cancel_anytime: config
                    .supports_runtime_capability(DISAGG_PREFILL_CANCEL_ANYTIME_V1),
                kv_transfer_constraints: None,
            }))
    }

    async fn kv_chooser_for_with_policy_and_client(
        &self,
        args: PrefillKvRouterArgs,
    ) -> anyhow::Result<Arc<KvRouter>> {
        let PrefillKvRouterArgs {
            client,
            kv_cache_block_size,
            policy,
            kv_router_config,
            prefill_load_estimator,
            worker_role,
            metric_worker_type,
            model_name,
            lookahead_tokens,
            scheduler_load,
            cancellation_token,
        } = args;
        use dynamo_runtime::traits::DistributedRuntimeProvider;
        let endpoint = client.endpoint.clone();
        let runtime_configs = self.get_or_create_runtime_config_watcher(&endpoint).await?;
        let kv_source_membership =
            dynamo_state_sync::membership::KvSourceMembershipCoordinator::start(
                endpoint.id(),
                runtime_configs.clone(),
                endpoint.drt().discovery(),
            )
            .subscribe();
        let router = KvRouter::new_with_worker_role_and_scheduler_load(
            endpoint,
            client,
            runtime_configs,
            Some(kv_source_membership),
            kv_cache_block_size,
            policy,
            kv_router_config,
            prefill_load_estimator,
            worker_role,
            metric_worker_type,
            model_name,
            lookahead_tokens,
            None,
            None,
            scheduler_load,
            cancellation_token,
            false,
        )
        .await?;
        Ok(Arc::new(router))
    }

    fn draft_model_pools(&self, _model: &str) -> Option<DraftModelPools> {
        self.draft_pools.lock().clone()
    }

    fn worker_runtime_data(
        &self,
        endpoint: &EndpointId,
        worker: WorkerId,
        key: &str,
    ) -> Option<serde_json::Value> {
        let configs = self.configs.lock().get(endpoint).cloned()?;
        let configs = configs.borrow();
        configs.get(&worker)?.runtime_data.get(key).cloned()
    }
}
