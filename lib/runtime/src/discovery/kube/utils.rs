// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use k8s_openapi::api::core::v1::Pod;
use k8s_openapi::api::discovery::v1::EndpointSlice;
use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::Path;

use crate::config::environment_names::discovery;

const INSTANCE_ID_MASK: u64 = 0x001F_FFFF_FFFF_FFFFu64;
const MAIN_CONTAINER_NAME: &str = "main";

/// Kube discovery mode.
///
/// - `Pod`: default. One identity per pod.
/// - `Container`: each container independently registers with the discovery plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum KubeDiscoveryMode {
    Pod,
    Container,
}

impl KubeDiscoveryMode {
    pub fn from_env() -> Result<Self> {
        match std::env::var(discovery::DYN_KUBE_DISCOVERY_MODE).as_deref() {
            Ok("container") => Ok(Self::Container),
            Ok("pod") | Err(_) => Ok(Self::Pod),
            Ok(other) => anyhow::bail!(
                "Invalid DYN_KUBE_DISCOVERY_MODE value '{}'. Valid values: 'pod', 'container'",
                other
            ),
        }
    }
}

/// A resolved discovery target identifying either a pod or a specific container within a pod.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum KubeDiscoveryTarget {
    Pod(String),
    Container(String, String),
}

impl KubeDiscoveryTarget {
    /// CR name for this target, used as the DynamoWorkerMetadata resource name.
    pub fn cr_name(&self) -> String {
        match self {
            Self::Pod(pod_name) => pod_name.clone(),
            Self::Container(pod_name, container_name) if container_name == MAIN_CONTAINER_NAME => {
                pod_name.clone()
            }
            Self::Container(pod_name, container_name) => {
                format!("{}-{}", pod_name, container_name)
            }
        }
    }

    /// Deterministic instance ID derived from cr_name.
    pub fn instance_id(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.cr_name().hash(&mut hasher);
        hasher.finish() & INSTANCE_ID_MASK
    }

    pub fn pod_name(&self) -> &str {
        match self {
            Self::Pod(pod_name) | Self::Container(pod_name, _) => pod_name,
        }
    }
}

/// Hash a pod name to get a consistent instance ID (pod-level).
///
/// Used by C bindings (EPP) for pod-level worker ID mapping.
pub fn hash_pod_name(pod_name: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    pod_name.hash(&mut hasher);
    hasher.finish() & INSTANCE_ID_MASK
}

/// Hash a (pod, container) pair to get the same per-container instance ID a
/// worker computes for itself under `DYN_KUBE_DISCOVERY_MODE=container` (see
/// `KubeDiscoveryTarget::Container`). A container named `"main"` collapses to
/// the pod-level identity (`hash_pod_name`), matching a container-mode
/// frontend's ability to discover pod-mode workers.
///
/// Used by the Rust EPP (`deploy/inference-gateway/ext-proc`) to resolve a
/// registered worker's per-container instance ID back to its pod's endpoint
/// when `DYN_KUBE_DISCOVERY_MODE=container` (e.g. intra-pod GMS failover,
/// where each engine container registers under its own container name).
pub fn hash_container_name(pod_name: &str, container_name: &str) -> u64 {
    KubeDiscoveryTarget::Container(pod_name.to_string(), container_name.to_string()).instance_id()
}

/// Extract (instance_id, cr_name, pod_uid, ready) tuples from an EndpointSlice, one for each
/// endpoint.
///
/// An EndpointSlice lists a Pod of its Service whether or not the Pod is ready, so an endpoint
/// that is not ready is returned too, with `ready == false`. An endpoint is ready when its
/// `ready` condition is true and it is neither marked as not serving nor as terminating.
///
/// Skips endpoints without a pod UID in `target_ref.uid` — never falls back to name-only
/// identity, which could match a new Pod incarnation to a previous one's metadata.
pub(super) fn extract_endpoint_info(slice: &EndpointSlice) -> Vec<(u64, String, String, bool)> {
    let mut result = Vec::new();

    for endpoint in &slice.endpoints {
        // A Service with `publishNotReadyAddresses` forces `ready` to true, so `ready` alone
        // would make a Pod routable that is not serving or is terminating. `serving` and
        // `terminating` are not forced. A producer that omits them leaves `ready` to decide.
        let conditions = endpoint.conditions.as_ref();
        let is_ready = conditions.and_then(|c| c.ready).unwrap_or(false)
            && conditions.and_then(|c| c.serving).unwrap_or(true)
            && !conditions.and_then(|c| c.terminating).unwrap_or(false);

        let target_ref = match endpoint.target_ref.as_ref() {
            Some(r) => r,
            None => continue,
        };

        let pod_name = target_ref.name.as_deref().unwrap_or("");
        if pod_name.is_empty() {
            continue;
        }

        let pod_uid = match target_ref.uid.as_deref() {
            Some(uid) if !uid.is_empty() => uid.to_string(),
            _ => {
                tracing::debug!(
                    pod_name,
                    "EndpointSlice endpoint missing target_ref.uid, skipping"
                );
                continue;
            }
        };

        let target = KubeDiscoveryTarget::Pod(pod_name.to_string());
        result.push((target.instance_id(), target.cr_name(), pod_uid, is_ready));
    }

    result
}

/// Extract (instance_id, cr_name, pod_uid, ready) tuples from a Pod, one for each container
/// that has a status. `ready` is the container's own readiness. A Pod in a terminal phase
/// lists nothing.
///
/// Skips pods without `metadata.uid` — never falls back to name-only identity.
pub(super) fn extract_containers(pod: &Pod) -> Vec<(u64, String, String, bool)> {
    let pod_name = match pod.metadata.name.as_deref() {
        Some(name) => name,
        None => return vec![],
    };

    let pod_uid = match pod.metadata.uid.as_deref() {
        Some(uid) if !uid.is_empty() => uid.to_string(),
        _ => {
            tracing::debug!(pod_name, "Pod missing metadata.uid, skipping");
            return vec![];
        }
    };

    // A Pod that has failed or succeeded runs no container again. Its statuses stay while the
    // Pod object is retained, for example after an eviction, and its CR with them.
    let phase = pod.status.as_ref().and_then(|s| s.phase.as_deref());
    if matches!(phase, Some("Failed" | "Succeeded")) {
        return vec![];
    }

    let container_statuses = match pod
        .status
        .as_ref()
        .and_then(|s| s.container_statuses.as_ref())
    {
        Some(statuses) => statuses,
        None => return vec![],
    };

    container_statuses
        .iter()
        .map(|cs| {
            let target = KubeDiscoveryTarget::Container(pod_name.to_string(), cs.name.clone());
            (
                target.instance_id(),
                target.cr_name(),
                pod_uid.clone(),
                cs.ready,
            )
        })
        .collect()
}

/// Pod information extracted from environment.
#[derive(Debug, Clone)]
pub(super) struct PodInfo {
    pub pod_name: String,
    pub pod_namespace: String,
    pub pod_uid: String,
    pub system_port: u16,
    /// Kube discovery mode for this process, read from DYN_KUBE_DISCOVERY_MODE.
    pub mode: KubeDiscoveryMode,
    /// Discovery target for this process, derived from mode + pod/container identity.
    pub target: KubeDiscoveryTarget,
}

const DEFAULT_PODINFO_PATH: &str = "/etc/podinfo";

impl PodInfo {
    fn read_from_file_or_env(file_path: &Path, env_var: &str) -> Option<String> {
        if let Ok(content) = fs::read_to_string(file_path) {
            let value = content.trim().to_string();
            if !value.is_empty() {
                return Some(value);
            }
        }
        std::env::var(env_var).ok()
    }

    pub fn from_env() -> Result<Self> {
        let podinfo_path = Path::new(DEFAULT_PODINFO_PATH);

        let pod_name = Self::read_from_file_or_env(&podinfo_path.join("pod_name"), "POD_NAME")
            .ok_or_else(|| anyhow::anyhow!("POD_NAME not available from file or environment"))?;

        let pod_uid = Self::read_from_file_or_env(&podinfo_path.join("pod_uid"), "POD_UID")
            .ok_or_else(|| anyhow::anyhow!("POD_UID not available from file or environment"))?;

        let pod_namespace =
            Self::read_from_file_or_env(&podinfo_path.join("pod_namespace"), "POD_NAMESPACE")
                .unwrap_or_else(|| {
                    tracing::warn!("POD_NAMESPACE not set, defaulting to 'default'");
                    "default".to_string()
                });

        let mode = KubeDiscoveryMode::from_env()?;

        let target = match mode {
            KubeDiscoveryMode::Pod => KubeDiscoveryTarget::Pod(pod_name.clone()),
            KubeDiscoveryMode::Container => {
                let container_name = std::env::var("CONTAINER_NAME").map_err(|_| {
                    anyhow::anyhow!(
                        "CONTAINER_NAME is required when DYN_KUBE_DISCOVERY_MODE=container"
                    )
                })?;
                KubeDiscoveryTarget::Container(pod_name.clone(), container_name)
            }
        };

        if podinfo_path.join("pod_name").exists() {
            tracing::info!(
                "Pod identity loaded from Downward API volume mount at {}",
                DEFAULT_PODINFO_PATH
            );
        } else {
            tracing::info!("Pod identity loaded from environment variables");
        }

        let config = crate::config::RuntimeConfig::from_settings().unwrap_or_default();
        let system_port = config.system_port as u16;

        Ok(Self {
            pod_name,
            pod_namespace,
            pod_uid,
            system_port,
            mode,
            target,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An EndpointSlice endpoint for `pod_name`, with the Pod UID and the `ready` condition
    /// as the slice would carry them.
    fn endpoint(
        pod_name: &str,
        pod_uid: Option<&str>,
        ready: Option<bool>,
    ) -> k8s_openapi::api::discovery::v1::Endpoint {
        use k8s_openapi::api::core::v1::ObjectReference;
        use k8s_openapi::api::discovery::v1::{Endpoint, EndpointConditions};

        Endpoint {
            addresses: vec!["10.0.0.1".to_string()],
            conditions: Some(EndpointConditions {
                ready,
                ..Default::default()
            }),
            target_ref: Some(ObjectReference {
                kind: Some("Pod".to_string()),
                name: Some(pod_name.to_string()),
                uid: pod_uid.map(str::to_string),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    /// A Pod that is not ready is still an endpoint of its Service, and discovery needs it:
    /// it is how a registered worker is told apart from one whose Pod is gone.
    #[test]
    fn extract_endpoint_info_lists_endpoints_that_are_not_ready() {
        let slice = EndpointSlice {
            address_type: "IPv4".to_string(),
            endpoints: vec![
                endpoint("worker-0", Some("U0"), Some(true)),
                endpoint("worker-1", Some("U1"), Some(false)),
                endpoint("worker-2", Some("U2"), None),
                endpoint("worker-3", None, Some(true)),
            ],
            ..Default::default()
        };

        let listed = |pod_name: &str, pod_uid: &str, ready: bool| {
            (
                hash_pod_name(pod_name),
                pod_name.to_string(),
                pod_uid.to_string(),
                ready,
            )
        };
        assert_eq!(
            extract_endpoint_info(&slice),
            vec![
                listed("worker-0", "U0", true),
                listed("worker-1", "U1", false),
                // No condition reads as not ready.
                listed("worker-2", "U2", false),
                // An endpoint without a Pod UID is never matched by name alone.
            ]
        );
    }

    /// A Service with `publishNotReadyAddresses` forces `ready` to true. An endpoint that is
    /// not serving, or that is terminating, is still not ready for routing.
    #[test]
    fn extract_endpoint_info_reads_serving_and_terminating_under_a_forced_ready() {
        use k8s_openapi::api::discovery::v1::EndpointConditions;

        let with_conditions = |pod: &str, serving: Option<bool>, terminating: Option<bool>| {
            let mut endpoint = endpoint(pod, Some("U"), Some(true));
            endpoint.conditions = Some(EndpointConditions {
                ready: Some(true),
                serving,
                terminating,
            });
            endpoint
        };
        let slice = EndpointSlice {
            address_type: "IPv4".to_string(),
            endpoints: vec![
                with_conditions("gated", Some(false), Some(false)),
                with_conditions("terminating", Some(true), Some(true)),
                with_conditions("serving", Some(true), Some(false)),
                // A producer that sets `ready` alone.
                with_conditions("ready-only", None, None),
            ],
            ..Default::default()
        };

        let readiness: Vec<(String, bool)> = extract_endpoint_info(&slice)
            .into_iter()
            .map(|(_, pod, _, ready)| (pod, ready))
            .collect();
        assert_eq!(
            readiness,
            vec![
                ("gated".to_string(), false),
                ("terminating".to_string(), false),
                ("serving".to_string(), true),
                ("ready-only".to_string(), true),
            ]
        );
    }

    #[test]
    fn extract_containers_lists_containers_that_are_not_ready() {
        use k8s_openapi::api::core::v1::{ContainerStatus, PodStatus};
        use k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta;

        let status = |name: &str, ready: bool| ContainerStatus {
            name: name.to_string(),
            ready,
            ..Default::default()
        };
        let pod = Pod {
            metadata: ObjectMeta {
                name: Some("worker-0".to_string()),
                uid: Some("U0".to_string()),
                ..Default::default()
            },
            status: Some(PodStatus {
                container_statuses: Some(vec![status("engine-0", true), status("engine-1", false)]),
                ..Default::default()
            }),
            ..Default::default()
        };

        let listed = |container: &str, ready: bool| {
            (
                hash_container_name("worker-0", container),
                format!("worker-0-{container}"),
                "U0".to_string(),
                ready,
            )
        };
        assert_eq!(
            extract_containers(&pod),
            vec![listed("engine-0", true), listed("engine-1", false)]
        );

        // A Pod in a terminal phase keeps its container statuses while the object is retained,
        // as after an eviction. Its containers never run again, so nothing is listed.
        for phase in ["Failed", "Succeeded"] {
            let mut terminal = pod.clone();
            terminal.status.as_mut().unwrap().phase = Some(phase.to_string());
            assert!(extract_containers(&terminal).is_empty(), "{phase}");
        }
        let mut running = pod.clone();
        running.status.as_mut().unwrap().phase = Some("Running".to_string());
        assert_eq!(extract_containers(&running).len(), 2);
    }

    #[test]
    fn test_pod_mode_backward_compat() {
        // Pod mode must produce the same instance_id as hash_pod_name
        // so existing deployments see no identity change on upgrade.
        let target = KubeDiscoveryTarget::Pod("worker-0".into());
        assert_eq!(target.instance_id(), hash_pod_name("worker-0"));
        assert_eq!(target.cr_name(), "worker-0");
    }

    #[test]
    fn test_container_mode_main_uses_pod_identity() {
        // A container named "main" uses pod-level identity so that
        // container-mode frontends can discover pod-mode workers.
        let target = KubeDiscoveryTarget::Container("worker-0".into(), "main".into());
        assert_eq!(target.instance_id(), hash_pod_name("worker-0"));
        assert_eq!(target.cr_name(), "worker-0");
    }

    #[test]
    fn test_container_mode_engine_gets_unique_identity() {
        // Non-main containers get per-container identity so that
        // failover engine containers are independently discoverable.
        let e0 = KubeDiscoveryTarget::Container("worker-0".into(), "engine-0".into());
        let e1 = KubeDiscoveryTarget::Container("worker-0".into(), "engine-1".into());
        assert_eq!(e0.cr_name(), "worker-0-engine-0");
        assert_eq!(e1.cr_name(), "worker-0-engine-1");
        assert_ne!(e0.instance_id(), e1.instance_id());
        assert_ne!(e0.instance_id(), hash_pod_name("worker-0"));
    }

    #[test]
    fn test_hash_container_name_matches_target_instance_id() {
        // hash_container_name is the public entry point the Rust EPP uses; it
        // must stay in lockstep with the KubeDiscoveryTarget a registering
        // worker computes for itself, including the "main" pod-identity
        // fallback and per-engine uniqueness.
        assert_eq!(
            hash_container_name("worker-0", "main"),
            hash_pod_name("worker-0")
        );
        let e0 = hash_container_name("worker-0", "engine-0");
        let e1 = hash_container_name("worker-0", "engine-1");
        assert_ne!(e0, e1);
        assert_ne!(e0, hash_pod_name("worker-0"));
        assert_eq!(
            e0,
            KubeDiscoveryTarget::Container("worker-0".into(), "engine-0".into()).instance_id()
        );
    }
}
