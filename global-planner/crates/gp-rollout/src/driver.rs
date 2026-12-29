// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pluggable physical DGD deployment drivers, including an engine-neutral
//! open-source `DynamoGraphDeployment` manifest builder, a dry-run Kubernetes
//! driver, and a deterministic mock driver for tests.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_global_common::PoolKey;
use gp_schema::{PoolSpec, PoolTopology, ServingBackend, WorkerGroupSpec};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::capacity::{PoolCapacity, ReplicaBound};
use crate::error::RolloutError;

/// Specification for deploying a physical DynamoGraphDeployment (DGD) backing
/// a logical [`gp_schema::PoolSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DgdDeploymentSpec {
    /// Logical pool specification (model, backend, aggregated/disaggregated topology).
    pub pool_spec: PoolSpec,
    /// Target cluster identifier (`PoolKey` cluster segment).
    pub cluster_id: String,
    /// Target Kubernetes namespace (`PoolKey` namespace segment).
    pub namespace: String,
    /// Physical DynamoGraphDeployment name (`PoolKey` dgd segment).
    pub dgd_name: String,
    /// Optional container image override for the rendered manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    /// Optional extra Kubernetes labels attached to `metadata.labels`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_labels: BTreeMap<String, String>,
    /// Optional extra Kubernetes annotations attached to `metadata.annotations`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_annotations: BTreeMap<String, String>,
}

impl DgdDeploymentSpec {
    /// Validates the spec and constructs the canonical [`PoolKey`]
    /// (`<cluster_id>/<namespace>/<dgd_name>`).
    pub fn pool_key(&self) -> Result<PoolKey, RolloutError> {
        self.pool_spec.validate()?;
        PoolKey::new(&self.cluster_id, &self.namespace, &self.dgd_name).map_err(|err| {
            RolloutError::InvalidSpec {
                reason: err.to_string(),
            }
        })
    }
}

/// Pluggable lifecycle driver for physical DynamoGraphDeployment (DGD) pools.
///
/// Decouples the rollout orchestrator from any specific cluster control plane
/// so rolling replacements can run against Kubernetes, a dry-run manifest
/// renderer, or an in-memory mock driver.
#[async_trait]
pub trait DeploymentDriver: Send + Sync {
    /// Provisions a physical DGD for `spec` and returns its canonical [`PoolKey`].
    async fn deploy_dgd(&self, spec: &DgdDeploymentSpec) -> Result<PoolKey, RolloutError>;

    /// Waits until the physical DGD is healthy and ready to serve canary traffic.
    async fn wait_ready(&self, pool: &PoolKey, timeout: Duration) -> Result<(), RolloutError>;

    /// Returns the number of active sticky sessions currently served by `pool`.
    /// Used during session-safe drain before decommissioning an outgoing DGD.
    async fn active_session_count(&self, pool: &PoolKey) -> Result<u64, RolloutError>;

    /// Tears down a fully drained or aborted physical DGD.
    async fn teardown_dgd(&self, pool: &PoolKey) -> Result<(), RolloutError>;

    /// Capacity of `pool` as the GPU allocator sees it. Capacity-aware steps
    /// (`RolloutConfig::capacity`) need it for both pools; drivers that do not
    /// manage GPU capacity keep the default, `Ok(None)`.
    async fn pool_capacity(&self, _pool: &PoolKey) -> Result<Option<PoolCapacity>, RolloutError> {
        Ok(None)
    }

    /// Places, or releases with `None`, the rollout's bound on `pool`'s
    /// replica count. The allocator applies it on top of the pool's own
    /// demand: a floor is requested at the pool's priority (surge), a cap
    /// gives the difference back for the model's other version (swap).
    /// The orchestrator calls this only when the bound changes, so an
    /// allocator must keep reporting `capacity_blocked` for a standing refusal.
    async fn set_replica_bound(
        &self,
        pool: &PoolKey,
        _bound: Option<ReplicaBound>,
    ) -> Result<(), RolloutError> {
        Err(RolloutError::Deployment {
            pool: pool.to_string(),
            action: "set_replica_bound",
            reason: "driver does not manage GPU capacity".to_string(),
        })
    }
}

/// Engine-neutral, open-source renderer producing `DynamoGraphDeployment`
/// (`nvidia.com/v1alpha1`) Kubernetes manifests from a [`DgdDeploymentSpec`].
#[derive(Clone, Debug, Default)]
pub struct DynamoDgdManifestBuilder;

impl DynamoDgdManifestBuilder {
    /// Renders a valid `DynamoGraphDeployment` manifest as a JSON [`Value`]
    /// (directly serializable as Kubernetes YAML or JSON).
    pub fn build(spec: &DgdDeploymentSpec) -> Result<Value, RolloutError> {
        let pool_key = spec.pool_key()?;
        let backend_framework = backend_framework_name(spec.pool_spec.backend);

        let mut labels = BTreeMap::new();
        labels.insert(
            "dynamo.nvidia.com/virtual-pool".to_string(),
            spec.pool_spec.virtual_pool_id.as_str().to_string(),
        );
        labels.insert(
            "dynamo.nvidia.com/cluster".to_string(),
            spec.cluster_id.clone(),
        );
        labels.insert(
            "dynamo.nvidia.com/backend".to_string(),
            backend_framework.to_string(),
        );
        if let Some(region) = &spec.pool_spec.region {
            labels.insert("dynamo.nvidia.com/region".to_string(), region.clone());
        }
        for (k, v) in &spec.extra_labels {
            labels.insert(k.clone(), v.clone());
        }

        let mut annotations = BTreeMap::new();
        annotations.insert(
            "dynamo.nvidia.com/pool-key".to_string(),
            pool_key.to_string(),
        );
        annotations.insert(
            "dynamo.nvidia.com/model".to_string(),
            spec.pool_spec.model.clone(),
        );
        if let Some(desc) = &spec.pool_spec.description {
            annotations.insert("dynamo.nvidia.com/description".to_string(), desc.clone());
        }
        for (k, v) in &spec.extra_annotations {
            annotations.insert(k.clone(), v.clone());
        }

        let mut services = Map::new();
        services.insert(
            "Frontend".to_string(),
            json!({
                "componentType": "frontend",
                "replicas": 1,
                "extraPodSpec": {
                    "mainContainer": {
                        "image": spec.image.as_deref().unwrap_or("nvcr.io/nvidia/ai-dynamo/dynamo-frontend:latest"),
                    }
                }
            }),
        );

        match &spec.pool_spec.topology {
            PoolTopology::Aggregated { sku, workers } => {
                services.insert(
                    "Worker".to_string(),
                    render_worker_service(
                        "worker",
                        "aggregated",
                        &spec.pool_spec.model,
                        backend_framework,
                        sku.as_str(),
                        workers,
                        spec.image.as_deref(),
                    )?,
                );
            }
            PoolTopology::Disaggregated {
                prefill_sku,
                prefill,
                decode_sku,
                decode,
                kv_transfer_bandwidth_gbps,
            } => {
                let mut prefill_svc = render_worker_service(
                    "worker",
                    "prefill",
                    &spec.pool_spec.model,
                    backend_framework,
                    prefill_sku.as_str(),
                    prefill,
                    spec.image.as_deref(),
                )?;
                if let Some(bw) = kv_transfer_bandwidth_gbps
                    && let Some(obj) = prefill_svc.as_object_mut()
                {
                    obj.insert("kvTransferBandwidthGbps".to_string(), json!(bw));
                }
                services.insert("PrefillWorker".to_string(), prefill_svc);
                services.insert(
                    "DecodeWorker".to_string(),
                    render_worker_service(
                        "worker",
                        "decode",
                        &spec.pool_spec.model,
                        backend_framework,
                        decode_sku.as_str(),
                        decode,
                        spec.image.as_deref(),
                    )?,
                );
            }
        }

        Ok(json!({
            "apiVersion": "nvidia.com/v1alpha1",
            "kind": "DynamoGraphDeployment",
            "metadata": {
                "name": spec.dgd_name,
                "namespace": spec.namespace,
                "labels": labels,
                "annotations": annotations,
            },
            "spec": {
                "backendFramework": backend_framework,
                "model": spec.pool_spec.model,
                "services": services,
            }
        }))
    }
}

fn backend_framework_name(backend: ServingBackend) -> &'static str {
    match backend {
        ServingBackend::Generic => "generic",
        ServingBackend::Vllm => "vllm",
        ServingBackend::Sglang => "sglang",
        ServingBackend::Trtllm => "trtllm",
    }
}

fn render_worker_service(
    component_type: &str,
    sub_component_type: &str,
    model: &str,
    backend_framework: &str,
    gpu_sku: &str,
    workers: &WorkerGroupSpec,
    image: Option<&str>,
) -> Result<Value, RolloutError> {
    let gpus_per_replica = workers
        .gpus_per_replica()
        .ok_or_else(|| RolloutError::InvalidSpec {
            reason: "GPU count per replica overflowed u64".to_string(),
        })?;

    let mut env = vec![
        json!({ "name": "DYNAMO_MODEL", "value": model }),
        json!({ "name": "DYNAMO_WORKER_ROLE", "value": sub_component_type }),
        json!({ "name": "DYNAMO_TP_SIZE", "value": workers.tensor_parallel_size.to_string() }),
        json!({ "name": "DYNAMO_PP_SIZE", "value": workers.pipeline_parallel_size.to_string() }),
        json!({ "name": "DYNAMO_DP_SIZE", "value": workers.data_parallel_size.to_string() }),
        json!({
            "name": "DYNAMO_ENABLE_PREFIX_CACHING",
            "value": workers.enable_prefix_caching.to_string()
        }),
    ];
    if let Some(ep) = workers.expert_parallel_size {
        env.push(json!({ "name": "DYNAMO_EP_SIZE", "value": ep.to_string() }));
    }
    if let Some(seqs) = workers.max_num_seqs {
        env.push(json!({ "name": "DYNAMO_MAX_NUM_SEQS", "value": seqs.to_string() }));
    }
    if let Some(tokens) = workers.max_num_batched_tokens {
        env.push(json!({ "name": "DYNAMO_MAX_NUM_BATCHED_TOKENS", "value": tokens.to_string() }));
    }
    if let Some(block_size) = workers.kv_block_size {
        env.push(json!({ "name": "DYNAMO_KV_BLOCK_SIZE", "value": block_size.to_string() }));
    }
    if let Some(util) = workers.gpu_memory_utilization {
        env.push(json!({ "name": "DYNAMO_GPU_MEMORY_UTILIZATION", "value": util.to_string() }));
    }
    if let Some(precision) = &workers.precision {
        env.push(json!({ "name": "DYNAMO_PRECISION", "value": precision }));
    }

    let default_image = format!("nvcr.io/nvidia/ai-dynamo/{backend_framework}-runtime:latest");
    Ok(json!({
        "componentType": component_type,
        "subComponentType": sub_component_type,
        "replicas": workers.replicas,
        "resources": {
            "limits": {
                "gpu": gpus_per_replica.to_string(),
                "nvidia.com/gpu": gpus_per_replica.to_string(),
            }
        },
        "extraPodSpec": {
            "nodeSelector": {
                "nvidia.com/gpu.product": gpu_sku,
            },
            "mainContainer": {
                "image": image.unwrap_or(&default_image),
                "env": env,
            }
        }
    }))
}

/// Open-source dry-run Kubernetes [`DeploymentDriver`] that validates and
/// renders `DynamoGraphDeployment` manifests via [`DynamoDgdManifestBuilder`]
/// without requiring a live Kubernetes cluster.
#[derive(Clone, Debug, Default)]
pub struct DryRunK8sDeploymentDriver {
    state: Arc<Mutex<DryRunK8sState>>,
}

#[derive(Debug, Default)]
struct DryRunK8sState {
    manifests: BTreeMap<PoolKey, Value>,
    ready: BTreeSet<PoolKey>,
    torn_down: BTreeSet<PoolKey>,
    session_counts: BTreeMap<PoolKey, VecDeque<u64>>,
}

impl DryRunK8sDeploymentDriver {
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures a deterministic sequence of active session counts returned by
    /// consecutive [`DeploymentDriver::active_session_count`] calls for `pool`.
    pub fn set_session_drain_sequence(&self, pool: PoolKey, counts: impl IntoIterator<Item = u64>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .session_counts
            .insert(pool, counts.into_iter().collect());
    }

    /// Returns the rendered `DynamoGraphDeployment` manifest for `pool`, if deployed.
    pub fn manifest_for(&self, pool: &PoolKey) -> Option<Value> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.manifests.get(pool).cloned()
    }

    /// Returns all rendered manifests keyed by [`PoolKey`].
    pub fn rendered_manifests(&self) -> BTreeMap<PoolKey, Value> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.manifests.clone()
    }

    /// Returns whether `pool` has been torn down.
    pub fn is_torn_down(&self, pool: &PoolKey) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.torn_down.contains(pool)
    }
}

#[async_trait]
impl DeploymentDriver for DryRunK8sDeploymentDriver {
    async fn deploy_dgd(&self, spec: &DgdDeploymentSpec) -> Result<PoolKey, RolloutError> {
        let pool_key = spec.pool_key()?;
        let manifest = DynamoDgdManifestBuilder::build(spec)?;
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.torn_down.remove(&pool_key);
        guard.manifests.insert(pool_key.clone(), manifest);
        Ok(pool_key)
    }

    async fn wait_ready(&self, pool: &PoolKey, _timeout: Duration) -> Result<(), RolloutError> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.manifests.contains_key(pool) {
            return Err(RolloutError::Deployment {
                pool: pool.to_string(),
                action: "wait_ready",
                reason: "pool has not been deployed".to_string(),
            });
        }
        guard.ready.insert(pool.clone());
        Ok(())
    }

    async fn active_session_count(&self, pool: &PoolKey) -> Result<u64, RolloutError> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let count = guard
            .session_counts
            .get_mut(pool)
            .and_then(VecDeque::pop_front)
            .unwrap_or(0);
        Ok(count)
    }

    async fn teardown_dgd(&self, pool: &PoolKey) -> Result<(), RolloutError> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.ready.remove(pool);
        guard.torn_down.insert(pool.clone());
        Ok(())
    }
}

/// Recorded action executed on [`MockDeploymentDriver`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MockDriverAction {
    Deploy(PoolKey),
    WaitReady(PoolKey),
    ActiveSessionCount { pool: PoolKey, count: u64 },
    Teardown(PoolKey),
}

#[derive(Debug, Default)]
struct MockDriverState {
    deployed: BTreeSet<PoolKey>,
    ready: BTreeSet<PoolKey>,
    torn_down: BTreeSet<PoolKey>,
    ready_delays: BTreeMap<PoolKey, Duration>,
    session_sequences: BTreeMap<PoolKey, VecDeque<u64>>,
    fail_deploy: BTreeMap<PoolKey, String>,
    fail_wait_ready: BTreeMap<PoolKey, String>,
    fail_session_count: BTreeMap<PoolKey, String>,
    fail_teardown: BTreeMap<PoolKey, String>,
    actions: Vec<MockDriverAction>,
}

/// Configurable in-memory [`DeploymentDriver`] for unit and integration tests.
///
/// Supports readiness delays, draining session-count sequences, fault injection,
/// and action audit logging.
#[derive(Clone, Debug, Default)]
pub struct MockDeploymentDriver {
    state: Arc<Mutex<MockDriverState>>,
}

impl MockDeploymentDriver {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an already-deployed pool (e.g., an existing `dgd-v1`).
    pub fn register_existing_pool(&self, pool: PoolKey) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.deployed.insert(pool.clone());
        guard.ready.insert(pool);
    }

    /// Configures a readiness delay before `wait_ready` succeeds for `pool`.
    /// If `delay > timeout`, `wait_ready` returns [`RolloutError::ReadinessTimeout`].
    pub fn set_ready_delay(&self, pool: PoolKey, delay: Duration) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.ready_delays.insert(pool, delay);
    }

    /// Configures the sequence of active sticky session counts returned by
    /// consecutive `active_session_count` polls (returns `0` once exhausted).
    pub fn set_session_drain_sequence(&self, pool: PoolKey, counts: impl IntoIterator<Item = u64>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .session_sequences
            .insert(pool, counts.into_iter().collect());
    }

    /// Injects a failure into `deploy_dgd` for `pool`.
    pub fn fail_deploy(&self, pool: PoolKey, reason: impl Into<String>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.fail_deploy.insert(pool, reason.into());
    }

    /// Injects a failure into `wait_ready` for `pool`.
    pub fn fail_wait_ready(&self, pool: PoolKey, reason: impl Into<String>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.fail_wait_ready.insert(pool, reason.into());
    }

    /// Injects a failure into `active_session_count` for `pool`.
    pub fn fail_session_count(&self, pool: PoolKey, reason: impl Into<String>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.fail_session_count.insert(pool, reason.into());
    }

    /// Injects a failure into `teardown_dgd` for `pool`.
    pub fn fail_teardown(&self, pool: PoolKey, reason: impl Into<String>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.fail_teardown.insert(pool, reason.into());
    }

    /// Returns a snapshot of all recorded actions in execution order.
    pub fn actions(&self) -> Vec<MockDriverAction> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.actions.clone()
    }

    /// Returns whether `pool` is currently torn down.
    pub fn is_torn_down(&self, pool: &PoolKey) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.torn_down.contains(pool)
    }

    /// Returns whether `pool` was deployed.
    pub fn is_deployed(&self, pool: &PoolKey) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.deployed.contains(pool)
    }
}

#[async_trait]
impl DeploymentDriver for MockDeploymentDriver {
    async fn deploy_dgd(&self, spec: &DgdDeploymentSpec) -> Result<PoolKey, RolloutError> {
        let pool = spec.pool_key()?;
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(reason) = guard.fail_deploy.get(&pool).cloned() {
            return Err(RolloutError::Deployment {
                pool: pool.to_string(),
                action: "deploy_dgd",
                reason,
            });
        }
        guard.torn_down.remove(&pool);
        guard.deployed.insert(pool.clone());
        guard.actions.push(MockDriverAction::Deploy(pool.clone()));
        Ok(pool)
    }

    async fn wait_ready(&self, pool: &PoolKey, timeout: Duration) -> Result<(), RolloutError> {
        let (delay, failure, is_deployed) = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (
                guard
                    .ready_delays
                    .get(pool)
                    .copied()
                    .unwrap_or(Duration::ZERO),
                guard.fail_wait_ready.get(pool).cloned(),
                guard.deployed.contains(pool),
            )
        };
        if let Some(reason) = failure {
            return Err(RolloutError::Deployment {
                pool: pool.to_string(),
                action: "wait_ready",
                reason,
            });
        }
        if !is_deployed {
            return Err(RolloutError::Deployment {
                pool: pool.to_string(),
                action: "wait_ready",
                reason: "pool was not deployed".to_string(),
            });
        }
        if delay > timeout {
            return Err(RolloutError::ReadinessTimeout {
                pool: pool.clone(),
                timeout_ms: timeout.as_millis() as u64,
            });
        }
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.ready.insert(pool.clone());
        guard
            .actions
            .push(MockDriverAction::WaitReady(pool.clone()));
        Ok(())
    }

    async fn active_session_count(&self, pool: &PoolKey) -> Result<u64, RolloutError> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(reason) = guard.fail_session_count.get(pool).cloned() {
            return Err(RolloutError::Deployment {
                pool: pool.to_string(),
                action: "active_session_count",
                reason,
            });
        }
        let count = guard
            .session_sequences
            .get_mut(pool)
            .and_then(VecDeque::pop_front)
            .unwrap_or(0);
        guard.actions.push(MockDriverAction::ActiveSessionCount {
            pool: pool.clone(),
            count,
        });
        Ok(count)
    }

    async fn teardown_dgd(&self, pool: &PoolKey) -> Result<(), RolloutError> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(reason) = guard.fail_teardown.get(pool).cloned() {
            return Err(RolloutError::Deployment {
                pool: pool.to_string(),
                action: "teardown_dgd",
                reason,
            });
        }
        guard.ready.remove(pool);
        guard.torn_down.insert(pool.clone());
        guard.actions.push(MockDriverAction::Teardown(pool.clone()));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use dynamo_global_common::VirtualPoolId;
    use gp_schema::GpuSku;

    use super::*;

    fn test_spec(dgd_name: &str) -> DgdDeploymentSpec {
        DgdDeploymentSpec {
            pool_spec: PoolSpec {
                virtual_pool_id: VirtualPoolId::new("pool-a").unwrap(),
                model: "test-model".to_string(),
                region: None,
                backend: ServingBackend::Generic,
                topology: PoolTopology::Aggregated {
                    sku: GpuSku::new("h100").unwrap(),
                    workers: WorkerGroupSpec {
                        replicas: 2,
                        tensor_parallel_size: 2,
                        pipeline_parallel_size: 1,
                        data_parallel_size: 1,
                        expert_parallel_size: None,
                        max_num_seqs: None,
                        max_num_batched_tokens: None,
                        kv_block_size: None,
                        gpu_memory_utilization: None,
                        enable_prefix_caching: true,
                        precision: None,
                    },
                },
                description: None,
                capabilities: BTreeSet::new(),
            },
            cluster_id: "c1".to_string(),
            namespace: "ns1".to_string(),
            dgd_name: dgd_name.to_string(),
            image: None,
            extra_labels: BTreeMap::new(),
            extra_annotations: BTreeMap::new(),
        }
    }

    #[tokio::test]
    async fn mock_driver_fault_injection_and_readiness_timeout() {
        let driver = MockDeploymentDriver::new();
        let spec = test_spec("dgd-fault");
        let key = spec.pool_key().unwrap();

        driver.fail_deploy(key.clone(), "quota exceeded");
        let err = driver.deploy_dgd(&spec).await.unwrap_err();
        assert!(matches!(
            err,
            RolloutError::Deployment {
                action: "deploy_dgd",
                ..
            }
        ));

        let driver = MockDeploymentDriver::new();
        let key = driver.deploy_dgd(&spec).await.unwrap();
        driver.set_ready_delay(key.clone(), Duration::from_secs(10));
        let err = driver
            .wait_ready(&key, Duration::from_millis(20))
            .await
            .unwrap_err();
        assert!(matches!(err, RolloutError::ReadinessTimeout { .. }));
    }
}
