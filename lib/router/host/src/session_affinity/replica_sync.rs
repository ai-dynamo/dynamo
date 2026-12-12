// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::{Context, Result};
use dynamo_runtime::component::Client;
use dynamo_session_affinity::host::{SessionAffinity, SessionAffinityReplicaHandle};
use dynamo_state_sync::replica_bus::EventPlaneSubjectBus;

pub(super) const SESSION_AFFINITY_SUBJECT: &str = "session_affinity_events";
const DIRECT_ZMQ_RCVHWM: i32 = 1_024;

pub(super) struct ReplicaSyncRuntime {
    bus: EventPlaneSubjectBus,
    handle: SessionAffinityReplicaHandle,
}

impl ReplicaSyncRuntime {
    pub(super) async fn start(client: Client, table: &SessionAffinity) -> Result<Self> {
        let bus = EventPlaneSubjectBus::start_default(
            client.endpoint.clone(),
            SESSION_AFFINITY_SUBJECT,
            DIRECT_ZMQ_RCVHWM,
        )
        .await
        .context("start session affinity replica bus")?;

        let discovered_instances = client.instance_source.as_ref().clone();
        let Some(handle) = table
            .attach_replica_bus(&bus, SESSION_AFFINITY_SUBJECT, move |worker_id| {
                discovered_instances
                    .borrow()
                    .iter()
                    .any(|instance| instance.id() == worker_id)
            })
            .context("attach session affinity table to replica bus")?
        else {
            bus.shutdown_now();
            anyhow::bail!("session affinity table already has a replica sink installed");
        };

        Ok(Self { bus, handle })
    }
}

impl Drop for ReplicaSyncRuntime {
    fn drop(&mut self) {
        self.handle.shutdown_now();
        self.bus.shutdown_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session_affinity::{AffinityCoordinator, AffinityTarget as CoordinatorTarget};
    use dynamo_frontend_protocols::nvext::SessionAffinityId;
    use dynamo_runtime::{
        DistributedRuntime, Runtime,
        component::TransportType,
        discovery::{DiscoveryQuery, DiscoverySpec, EventChannelQuery},
        distributed::DistributedConfig,
    };
    use dynamo_session_affinity::host::{AffinityTarget, Hold};
    use std::time::Duration;

    #[tokio::test]
    async fn replica_runtime_drop_unregisters_before_replacement() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let namespace_name = format!("session-affinity-replica-{}", uuid::Uuid::new_v4());
        let component_name = "workers";
        let component = drt
            .namespace(namespace_name.clone())
            .unwrap()
            .component(component_name)
            .unwrap();
        let endpoint = component.endpoint("generate");
        let query = DiscoveryQuery::EventChannels(EventChannelQuery::endpoint_topic(
            endpoint.id(),
            SESSION_AFFINITY_SUBJECT,
        ));
        let client = endpoint.client().await.unwrap();

        let original = AffinityCoordinator::new(
            Duration::from_secs(10),
            crate::session_affinity::SessionAffinityMode::Hard,
        )
        .unwrap();
        let shared = original.clone();
        let (first, second) = tokio::join!(
            original.enable_replica_sync(client.clone()),
            shared.enable_replica_sync(client.clone()),
        );
        first.unwrap();
        second.unwrap();
        wait_for_registration_count(&drt, &query, 1).await;

        drop(original);
        shared.enable_replica_sync(client.clone()).await.unwrap();
        wait_for_registration_count(&drt, &query, 1).await;
        drop(shared);
        wait_for_registration_count(&drt, &query, 0).await;

        let replacement = AffinityCoordinator::new(
            Duration::from_secs(10),
            crate::session_affinity::SessionAffinityMode::Hard,
        )
        .unwrap();
        replacement.enable_replica_sync(client).await.unwrap();
        wait_for_registration_count(&drt, &query, 1).await;

        drop(replacement);
        wait_for_registration_count(&drt, &query, 0).await;
    }

    #[tokio::test]
    async fn two_coordinators_replicate_bindings_over_event_plane_replica_bus() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let namespace_name = format!("session-affinity-e2e-{}", uuid::Uuid::new_v4());
        let component = drt
            .namespace(namespace_name)
            .unwrap()
            .component("workers")
            .unwrap();
        let endpoint = component.endpoint("generate");
        let client = endpoint.client().await.unwrap();

        let worker_id = drt.discovery().instance_id();
        let _registered = drt
            .discovery()
            .register(DiscoverySpec::Endpoint {
                namespace: endpoint.component().namespace().name(),
                component: endpoint.component().name().to_string(),
                endpoint: endpoint.name().to_string(),
                transport: TransportType::Tcp("tcp://127.0.0.1:1".to_string()),
                device_type: None,
                request_plane_codec: None,
                tcp_max_message_size: None,
            })
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while !client
                .instance_source
                .borrow()
                .iter()
                .any(|instance| instance.id() == worker_id)
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("worker instance should appear in client discovery");

        let coord_a = AffinityCoordinator::new(
            Duration::from_secs(30),
            crate::session_affinity::SessionAffinityMode::Hard,
        )
        .unwrap();
        let coord_b = AffinityCoordinator::new(
            Duration::from_secs(30),
            crate::session_affinity::SessionAffinityMode::Hard,
        )
        .unwrap();
        coord_a.enable_replica_sync(client.clone()).await.unwrap();
        coord_b.enable_replica_sync(client.clone()).await.unwrap();

        let query = DiscoveryQuery::EventChannels(EventChannelQuery::endpoint_topic(
            endpoint.id(),
            SESSION_AFFINITY_SUBJECT,
        ));
        wait_for_registration_count(&drt, &query, 2).await;

        let session = SessionAffinityId::new("e2e-session");
        let target = CoordinatorTarget::new(worker_id, Some(0));
        let hold = coord_a.acquire(&session, None).await.unwrap();
        let lease = match hold {
            Hold::Initialize(init) => init
                .commit(AffinityTarget::new(worker_id, Some(0)))
                .unwrap(),
            Hold::Bound { lease, .. } => lease,
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if coord_b.query_target(&session, None).unwrap() == Some(target) {
                    return;
                }
                let _ = coord_a.acquire(&session, None).await.unwrap();
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .expect("coord_b should receive session binding over EventPlaneSubjectBus");

        // Exercise the discovery-based worker filter on the live EventPlane path:
        // commit an unregistered worker followed by a second registered-worker session.
        let unknown_session = SessionAffinityId::new("e2e-unregistered-worker");
        let hold_unknown = coord_a.acquire(&unknown_session, None).await.unwrap();
        let lease_unknown = match hold_unknown {
            Hold::Initialize(init) => init
                .commit(AffinityTarget::new(worker_id ^ 1, Some(0)))
                .unwrap(),
            Hold::Bound { lease, .. } => lease,
        };

        let session_two = SessionAffinityId::new("e2e-session-2");
        let hold_two = coord_a.acquire(&session_two, None).await.unwrap();
        let lease_two = match hold_two {
            Hold::Initialize(init) => init
                .commit(AffinityTarget::new(worker_id, Some(0)))
                .unwrap(),
            Hold::Bound { lease, .. } => lease,
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if coord_b.query_target(&session_two, None).unwrap() == Some(target) {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("coord_b should receive second registered-worker session");
        assert_eq!(coord_b.query_target(&unknown_session, None).unwrap(), None);

        drop(lease_two);
        drop(lease_unknown);
        drop(lease);
        drop(coord_a);
        drop(coord_b);
        wait_for_registration_count(&drt, &query, 0).await;
    }

    async fn wait_for_registration_count(
        drt: &DistributedRuntime,
        query: &DiscoveryQuery,
        expected: usize,
    ) {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let registrations = drt.discovery().list(query.clone()).await.unwrap();
                if registrations.len() == expected {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("expected {expected} replica sync registrations"));
    }
}
