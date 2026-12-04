// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the prefill hop needs from the owner of the prefill endpoint's shared state.

use std::collections::HashMap;
use std::sync::Arc;

use dynamo_kv_hints::KvTransferEnforcement;
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_model_card::local_model::runtime_config::{
    DISAGG_PREFILL_CANCEL_ANYTIME_V1, DisaggregatedEndpoint, ModelRuntimeConfig, topology_taint,
};
use dynamo_router_protocol::worker::WorkerId;
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_runtime::{
    component::{Client, Endpoint},
    pipeline::async_trait,
    protocols::EndpointId,
};
use dynamo_scheduler::host::{PrefillLoadEstimator, RoutingConstraints};
use dynamo_state_sync::{load::SchedulerLoadSender, runtime_configs::RuntimeConfigWatch};
use tokio_util::sync::CancellationToken;

#[cfg(test)]
use crate::KvRouterArgs;
use crate::{KvRouter, SelectionPolicySource};

/// What the prefill hop reads from the runtime config of the prefill worker it selected. The
/// default is the answer for an unknown worker.
#[derive(Debug, Default)]
pub(super) struct PrefillWorkerInfo {
    /// The bootstrap endpoint this worker publishes for the prefill-to-decode handoff.
    pub(super) disaggregated_endpoint: Option<DisaggregatedEndpoint>,
    /// The worker's `data_parallel_size`, which encodes the prefill DP rank into the bootstrap
    /// room.
    pub(super) data_parallel_size: Option<u32>,
    /// Whether this worker advertises `DISAGG_PREFILL_CANCEL_ANYTIME_V1`.
    pub(super) supports_cancel_anytime: bool,
    /// The topology constraints decode must satisfy to receive this prefill worker's KV.
    pub(super) kv_transfer_constraints: Option<RoutingConstraints>,
}

/// Derive what the prefill hop needs from a selected worker's runtime config. A worker missing
/// from the watch defaults, unless some worker on the endpoint requires a KV-transfer topology.
pub(super) fn prefill_worker_info(
    configs: &HashMap<WorkerId, ModelRuntimeConfig>,
    endpoint_id: &EndpointId,
    worker_id: WorkerId,
) -> anyhow::Result<PrefillWorkerInfo> {
    let Some(config) = configs.get(&worker_id) else {
        kv_transfer_constraints_for_missing_worker(endpoint_id, worker_id, configs)?;
        return Ok(PrefillWorkerInfo::default());
    };
    let kv_transfer_constraints = kv_transfer_routing_constraints(endpoint_id, worker_id, config)?;
    Ok(PrefillWorkerInfo {
        disaggregated_endpoint: config.disaggregated_endpoint.clone(),
        data_parallel_size: Some(config.data_parallel_size),
        supports_cancel_anytime: config
            .supports_runtime_capability(DISAGG_PREFILL_CANCEL_ANYTIME_V1),
        kv_transfer_constraints,
    })
}

/// A selected prefill worker that is missing from the runtime configs has no KV transfer
/// topology. That fails the request only when some worker requires one.
fn kv_transfer_constraints_for_missing_worker(
    endpoint_id: &EndpointId,
    worker_id: WorkerId,
    configs: &HashMap<WorkerId, ModelRuntimeConfig>,
) -> anyhow::Result<()> {
    tracing::debug!(
        %endpoint_id,
        worker_id,
        num_workers = configs.len(),
        worker_ids = ?configs.keys().collect::<Vec<_>>(),
        "selected prefill worker missing from runtime configs for topology routing"
    );
    if has_required_kv_transfer_policy(configs) {
        anyhow::bail!(
            "selected prefill worker {worker_id} missing from runtime configs for endpoint {endpoint_id}; \
             cannot derive KV transfer topology constraints for required policy"
        );
    }
    Ok(())
}

/// Build topology routing constraints from a selected prefill worker's metadata.
fn kv_transfer_routing_constraints(
    endpoint_id: &EndpointId,
    worker_id: WorkerId,
    config: &ModelRuntimeConfig,
) -> anyhow::Result<Option<RoutingConstraints>> {
    let Some(domain) = config.kv_transfer_domain.as_deref() else {
        tracing::debug!(
            %endpoint_id,
            worker_id,
            topology_domains = ?config.topology_domains,
            "selected prefill worker has no kv_transfer_domain"
        );
        return Ok(None);
    };
    let Some(value) = config.topology_domains.get(domain) else {
        anyhow::bail!(
            "selected prefill worker {worker_id} configured kv_transfer_domain={domain:?}, \
             but topology_domains does not contain that domain"
        );
    };

    let taint = topology_taint(domain, value);
    let mut constraints = RoutingConstraints::default();
    match config.kv_transfer_enforcement {
        Some(KvTransferEnforcement::Required) => {
            constraints.required_taints.insert(taint);
        }
        Some(KvTransferEnforcement::Preferred) => {
            let Some(weight) = config.kv_transfer_preferred_weight else {
                anyhow::bail!(
                    "selected prefill worker {worker_id} configured preferred KV transfer \
                     enforcement for domain {domain:?}, but kv_transfer_preferred_weight is missing"
                );
            };
            constraints.preferred_taints.insert(taint, weight);
        }
        None => {
            anyhow::bail!(
                "selected prefill worker {worker_id} configured kv_transfer_domain={domain:?}, \
                 but kv_transfer_enforcement is missing"
            );
        }
    };

    Ok(Some(constraints))
}

fn has_required_kv_transfer_policy(configs: &HashMap<WorkerId, ModelRuntimeConfig>) -> bool {
    configs.values().any(|config| {
        matches!(
            config.kv_transfer_enforcement,
            Some(KvTransferEnforcement::Required)
        )
    })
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
    /// Start, or reuse, the watch of the endpoint's per-worker runtime configs.
    async fn get_or_create_runtime_config_watcher(
        &self,
        endpoint: &Endpoint,
    ) -> anyhow::Result<RuntimeConfigWatch>;

    /// Build the `KvRouter` of the worker set behind `args.client`.
    async fn kv_chooser_for_with_policy_and_client(
        &self,
        args: PrefillKvRouterArgs,
    ) -> anyhow::Result<Arc<KvRouter>>;
}

/// What [`PrefillEndpointProvider::kv_chooser_for_with_policy_and_client`] needs to build the
/// `KvRouter` of one prefill worker set.
pub struct PrefillKvRouterArgs {
    /// A client for the prefill worker set's endpoint.
    pub client: Client,
    /// The engine's KV-cache block size.
    pub kv_cache_block_size: u32,
    /// Where the worker-selection policy comes from.
    pub policy: SelectionPolicySource,
    /// Router tuning; the default configuration when `None`.
    pub kv_router_config: Option<KvRouterConfig>,
    /// Estimates the load a prefill worker already carries.
    pub prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
    /// The role of the workers this router selects among.
    pub worker_role: Option<WorkerType>,
    /// The Prometheus label for this router's worker role.
    pub metric_worker_type: &'static str,
    /// The model name this router serves.
    pub model_name: Option<String>,
    /// Whether the workers run EAGLE speculative decoding.
    pub is_eagle: bool,
    /// Publishes this router's scheduler load.
    pub scheduler_load: SchedulerLoadSender,
    /// Bounds the router's background tasks.
    pub cancellation_token: CancellationToken,
}

/// A test provider backed by the endpoint runtime-config watch, without shared cache or LoRA.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct TestEndpointProvider {
    configs: parking_lot::Mutex<std::collections::HashMap<EndpointId, RuntimeConfigWatch>>,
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
            is_eagle,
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
            KvRouterArgs::new(
                endpoint,
                client,
                runtime_configs,
                kv_cache_block_size,
                policy,
                metric_worker_type,
            )
            .with_kv_source_membership(Some(kv_source_membership))
            .with_kv_router_config(kv_router_config)
            .with_prefill_load_estimator(prefill_load_estimator)
            .with_worker_role(worker_role)
            .with_model_name(model_name)
            .with_is_eagle(is_eagle)
            .with_scheduler_load(scheduler_load)
            .with_parent_token(cancellation_token),
        )
        .await?;
        Ok(Arc::new(router))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn topology_runtime_config(
        enforcement: KvTransferEnforcement,
        preferred_weight: Option<f32>,
    ) -> ModelRuntimeConfig {
        let mut config = ModelRuntimeConfig {
            kv_transfer_domain: Some("zone".to_string()),
            kv_transfer_enforcement: Some(enforcement),
            kv_transfer_preferred_weight: preferred_weight,
            ..Default::default()
        };
        config
            .topology_domains
            .insert("zone".to_string(), "us-east-1a".to_string());
        config
    }

    #[test]
    fn prefill_worker_info_reads_the_selected_worker_and_defaults_for_an_unknown_one() {
        let endpoint_id = EndpointId::from("test.prefill.generate");
        let config = ModelRuntimeConfig {
            data_parallel_size: 4,
            disaggregated_endpoint: Some(DisaggregatedEndpoint {
                bootstrap_host: Some("10.0.0.7".to_string()),
                bootstrap_port: Some(9001),
            }),
            ..Default::default()
        };
        let configs = HashMap::from([(7, config)]);

        let info = prefill_worker_info(&configs, &endpoint_id, 7).unwrap();
        assert_eq!(info.data_parallel_size, Some(4));
        assert_eq!(
            info.disaggregated_endpoint,
            Some(DisaggregatedEndpoint {
                bootstrap_host: Some("10.0.0.7".to_string()),
                bootstrap_port: Some(9001),
            })
        );
        assert!(!info.supports_cancel_anytime);
        assert!(info.kv_transfer_constraints.is_none());

        let unknown = prefill_worker_info(&configs, &endpoint_id, 8).unwrap();
        assert_eq!(unknown.data_parallel_size, None);
        assert_eq!(unknown.disaggregated_endpoint, None);
    }

    #[test]
    fn runtime_capability_lookup_is_worker_specific() {
        let endpoint_id = EndpointId::from("test.prefill.generate");
        let mut enabled = ModelRuntimeConfig::default();
        enabled.runtime_data.insert(
            DISAGG_PREFILL_CANCEL_ANYTIME_V1.to_string(),
            serde_json::Value::Bool(true),
        );
        let mut disabled = ModelRuntimeConfig::default();
        disabled.runtime_data.insert(
            DISAGG_PREFILL_CANCEL_ANYTIME_V1.to_string(),
            serde_json::Value::Bool(false),
        );
        let configs = HashMap::from([(7, enabled), (8, disabled)]);

        assert!(
            prefill_worker_info(&configs, &endpoint_id, 7)
                .unwrap()
                .supports_cancel_anytime
        );
        for worker_id in [8, 9] {
            assert!(
                !prefill_worker_info(&configs, &endpoint_id, worker_id)
                    .unwrap()
                    .supports_cancel_anytime
            );
        }
    }

    #[test]
    fn kv_transfer_constraints_build_required_and_preferred_constraints() {
        let endpoint_id = EndpointId::from("test.prefill.generate");

        for (worker_id, config) in [
            (
                7,
                topology_runtime_config(KvTransferEnforcement::Required, None),
            ),
            (
                8,
                topology_runtime_config(KvTransferEnforcement::Preferred, Some(0.85)),
            ),
        ] {
            let configs = HashMap::from([(worker_id, config)]);
            let constraints = prefill_worker_info(&configs, &endpoint_id, worker_id)
                .unwrap()
                .kv_transfer_constraints
                .unwrap();

            match worker_id {
                7 => {
                    assert!(
                        constraints
                            .required_taints
                            .contains("dynamo.topology/zone=us-east-1a")
                    );
                    assert!(constraints.preferred_taints.is_empty());
                }
                8 => {
                    assert!(constraints.required_taints.is_empty());
                    assert_eq!(
                        constraints.preferred_taints["dynamo.topology/zone=us-east-1a"],
                        0.85
                    );
                }
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn kv_transfer_constraints_missing_selected_worker_fails_closed_for_required_policy() {
        let endpoint_id = EndpointId::from("test.prefill.generate");
        let missing_worker_id = 99;

        let preferred = HashMap::from([(
            7,
            topology_runtime_config(KvTransferEnforcement::Preferred, Some(0.85)),
        )]);
        assert!(
            prefill_worker_info(&preferred, &endpoint_id, missing_worker_id)
                .unwrap()
                .kv_transfer_constraints
                .is_none()
        );

        let required = HashMap::from([(
            7,
            topology_runtime_config(KvTransferEnforcement::Required, None),
        )]);
        let err = prefill_worker_info(&required, &endpoint_id, missing_worker_id)
            .unwrap_err()
            .to_string();
        assert!(err.contains("selected prefill worker 99 missing from runtime configs"));
        assert!(err.contains("required policy"));
    }
}
