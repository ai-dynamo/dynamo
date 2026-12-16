// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request delivery to addressed endpoint instances.

mod drain;
pub mod nats_client;
pub mod tcp_client;
pub mod unified_client;

pub use drain::drain_inflight;

use crate::RequestPlanePayloadCodec;
use dynamo_router_protocol::endpoint::EndpointId;
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, Serialize, Deserialize, Eq, PartialEq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum TransportType {
    #[serde(rename = "nats_tcp")]
    Nats(String),
    Tcp(String),
    /// An engine this process dials itself, through the dispatch registered
    /// with `DistributedRuntime::register_direct_dispatch`;
    /// no request-plane server exists for it. The address is the engine's URL;
    /// the engine's own protocol (gRPC, HTTP, ...) is the dispatch's concern.
    Direct(String),
}

impl TransportType {
    pub fn address(&self) -> &str {
        match self {
            TransportType::Nats(address)
            | TransportType::Tcp(address)
            | TransportType::Direct(address) => address,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Eq, PartialEq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum DeviceType {
    Cpu,
    Cuda,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Instance {
    pub component: String,
    pub endpoint: String,
    pub namespace: String,
    pub instance_id: u64,
    pub transport: TransportType,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_type: Option<DeviceType>,
    /// Payload codec accepted by this worker's request-plane endpoint.
    /// Missing metadata identifies a legacy JSON-only worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_plane_codec: Option<RequestPlanePayloadCodec>,
}

impl Instance {
    pub fn id(&self) -> u64 {
        self.instance_id
    }

    pub fn endpoint_id(&self) -> EndpointId {
        EndpointId {
            namespace: self.namespace.clone(),
            component: self.component.clone(),
            name: self.endpoint.clone(),
        }
    }

    pub fn endpoint_instance_id(&self) -> crate::EndpointInstanceId {
        crate::EndpointInstanceId {
            namespace: self.namespace.clone(),
            component: self.component.clone(),
            endpoint: self.endpoint.clone(),
            instance_id: self.instance_id,
        }
    }
}

impl fmt::Display for Instance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}/{}/{}/{}",
            self.namespace, self.component, self.endpoint, self.instance_id
        )
    }
}

/// Sort by string name
impl std::cmp::Ord for Instance {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.to_string().cmp(&other.to_string())
    }
}

impl PartialOrd for Instance {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        // Since Ord is fully implemented, the comparison is always total.
        Some(self.cmp(other))
    }
}

/// Opaque TCP request path for an endpoint instance, shared by discovery and ingress.
/// Escape separators and literal percent signs so field boundaries remain unambiguous.
pub fn instance_path(endpoint: &EndpointId, instance_id: u64) -> String {
    let escape = |field: &str| field.replace('%', "%25").replace('/', "%2F");
    format!(
        "{instance_id:x}/{}/{}/{}",
        escape(&endpoint.namespace),
        escape(&endpoint.component),
        escape(&endpoint.name),
    )
}

/// The NATS subject / inbox to talk to an instance on.
/// TODO: Do we need to sanitize the names?
pub fn instance_subject(endpoint_id: &EndpointId, instance_id: u64) -> String {
    format!(
        "{}_{}.{}-{:x}",
        endpoint_id.namespace, endpoint_id.component, endpoint_id.name, instance_id,
    )
}
