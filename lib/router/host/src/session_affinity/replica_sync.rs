// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use anyhow::{Context, Result};
use dynamo_runtime::component::Client;
#[cfg(test)]
pub(super) use dynamo_session_affinity::host::SessionAffinityUpdate;
#[cfg(test)]
use dynamo_session_affinity::host::{AffinityReplicaSink, AffinityTarget, AffinityVersion};
use dynamo_session_affinity::host::{
    SessionAffinity, SessionAffinityReplicaHandle, WorkerAcceptFn,
};
use dynamo_state_sync::{core::StateSyncTopic, replica_bus::EventPlaneSubjectBus};
#[cfg(test)]
use tokio::sync::mpsc;

pub(super) const SESSION_AFFINITY_SUBJECT: &str = "session_affinity_events";
const OUTBOUND_CHANNEL_CAPACITY: usize = 4_096;
const INBOUND_CHANNEL_CAPACITY: usize = 4_096;
const DIRECT_ZMQ_RCVHWM: i32 = 1_024;

#[cfg(test)]
#[derive(Clone)]
struct TestUpdateSender {
    tx: mpsc::Sender<SessionAffinityUpdate>,
}

#[cfg(test)]
impl AffinityReplicaSink for TestUpdateSender {
    fn publish(&self, session_id: &str, target: AffinityTarget, version: AffinityVersion) {
        let update = SessionAffinityUpdate {
            session_id: session_id.to_string(),
            worker_id: target.worker_id,
            dp_rank: target.dp_rank,
            sequence: version.sequence,
            writer_id: version.writer_id,
        };
        if let Err(error) = self.tx.try_send(update) {
            tracing::trace!(
                worker_id = target.worker_id,
                dp_rank = ?target.dp_rank,
                %error,
                "dropping best-effort session affinity update"
            );
        }
    }
}

pub(super) struct ReplicaSyncRuntime {
    bus: Option<EventPlaneSubjectBus>,
    handle: Option<SessionAffinityReplicaHandle>,
    #[cfg(test)]
    test_sender: Option<TestUpdateSender>,
}

impl ReplicaSyncRuntime {
    pub(super) async fn start(client: Client, table: &SessionAffinity) -> Result<Self> {
        let bus = EventPlaneSubjectBus::start(
            client.endpoint.clone(),
            SESSION_AFFINITY_SUBJECT,
            DIRECT_ZMQ_RCVHWM,
            OUTBOUND_CHANNEL_CAPACITY,
            INBOUND_CHANNEL_CAPACITY,
        )
        .await
        .context("start session affinity replica bus")?;

        let discovered_instances = client.instance_source.as_ref().clone();
        let accept_worker: WorkerAcceptFn = Arc::new(move |worker_id| {
            discovered_instances
                .borrow()
                .iter()
                .any(|instance| instance.id() == worker_id)
        });

        let Some(handle) = table
            .attach_replica_bus(
                &bus,
                StateSyncTopic::system(SESSION_AFFINITY_SUBJECT),
                accept_worker,
            )
            .context("attach session affinity table to replica bus")?
        else {
            bus.shutdown_now();
            anyhow::bail!("session affinity table already has a replica sink installed");
        };

        Ok(Self {
            bus: Some(bus),
            handle: Some(handle),
            #[cfg(test)]
            test_sender: None,
        })
    }

    #[cfg(test)]
    pub(super) fn sink(&self) -> Arc<dyn AffinityReplicaSink> {
        Arc::new(
            self.test_sender
                .clone()
                .expect("sink() is only used with ReplicaSyncRuntime::for_test"),
        )
    }

    #[cfg(test)]
    pub(super) fn publish(
        &self,
        session_id: &str,
        target: AffinityTarget,
        version: AffinityVersion,
    ) {
        self.test_sender
            .as_ref()
            .expect("publish() is only used with ReplicaSyncRuntime::for_test")
            .publish(session_id, target, version);
    }

    pub(super) fn shutdown_now(&mut self) {
        if let Some(mut handle) = self.handle.take() {
            handle.shutdown_now();
        }
        if let Some(bus) = self.bus.take() {
            bus.shutdown_now();
        }
    }

    #[cfg(test)]
    pub(super) fn for_test(capacity: usize) -> (Self, mpsc::Receiver<SessionAffinityUpdate>) {
        let (tx, rx) = mpsc::channel(capacity);
        (
            Self {
                bus: None,
                handle: None,
                test_sender: Some(TestUpdateSender { tx }),
            },
            rx,
        )
    }
}

impl Drop for ReplicaSyncRuntime {
    fn drop(&mut self) {
        self.shutdown_now();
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
        discovery::{DiscoveryQuery, DiscoverySpec, EventChannelQuery, EventTransportKind},
        distributed::DistributedConfig,
    };
    use dynamo_session_affinity::host::Hold;
    use dynamo_state_sync::{core::InMemoryReplicaCluster, replica_bus::should_use_direct_sync};
    use std::time::Duration;

    #[test]
    fn direct_sync_is_selected_only_for_unbrokered_zmq() {
        assert!(should_use_direct_sync(EventTransportKind::Zmq, true));
        assert!(!should_use_direct_sync(EventTransportKind::Zmq, false));
        assert!(!should_use_direct_sync(EventTransportKind::Nats, false));
    }

    #[tokio::test]
    async fn replica_update_backpressure_is_nonfatal() {
        let (runtime, mut rx) = ReplicaSyncRuntime::for_test(1);
        runtime.publish(
            "first",
            AffinityTarget {
                worker_id: 10,
                dp_rank: Some(0),
            },
            AffinityVersion {
                sequence: 1,
                writer_id: 7,
            },
        );
        runtime.publish(
            "second",
            AffinityTarget {
                worker_id: 11,
                dp_rank: Some(0),
            },
            AffinityVersion {
                sequence: 2,
                writer_id: 7,
            },
        );

        let update = rx.recv().await.unwrap();
        assert_eq!(update.session_id, "first");
        assert_eq!(update.writer_id, 7);
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn rejected_worker_update_still_advances_replica_clock() {
        let cluster = InMemoryReplicaCluster::new();
        let bus_a = cluster.new_replica_with_id(9);
        let bus_b = cluster.new_replica_with_id(7);

        let coord_a = AffinityCoordinator::new(
            Duration::from_secs(10),
            crate::session_affinity::SessionAffinityMode::Hard,
        )
        .unwrap();
        let coord_b = AffinityCoordinator::new(
            Duration::from_secs(10),
            crate::session_affinity::SessionAffinityMode::Hard,
        )
        .unwrap();

        let table_a = coord_a.table_for_test().upgrade().unwrap();
        let table_b = coord_b.table_for_test().upgrade().unwrap();
        let topic = StateSyncTopic::system(SESSION_AFFINITY_SUBJECT);
        let _handle_a = table_a
            .attach_replica_bus(bus_a.as_ref(), topic.clone(), Arc::new(|_| true))
            .unwrap()
            .unwrap();
        let _handle_b = table_b
            .attach_replica_bus(bus_b.as_ref(), topic, Arc::new(|_| false))
            .unwrap()
            .unwrap();

        let baseline = table_b.peek_sequence();
        let sequence = baseline.saturating_add(10_000);
        let session = SessionAffinityId::new("unknown-worker");
        table_a.observe_replica_sequence(sequence);
        let hold = coord_a.acquire(&session, None).await.unwrap();
        let _lease = match hold {
            Hold::Initialize(init) => init.commit(AffinityTarget::new(10, Some(0))).unwrap(),
            Hold::Bound { lease, .. } => lease,
        };

        tokio::time::timeout(Duration::from_secs(2), async {
            while table_b.peek_sequence() <= sequence {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("rejected worker update should still advance replica clock");
        assert!(table_b.peek_sequence() > sequence);
        assert_eq!(coord_b.query_target(&session, None).unwrap(), None);
    }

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
        .unwrap_or_else(|_| panic!("event registration count did not reach {expected}"));
    }
}
