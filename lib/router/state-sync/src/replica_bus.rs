// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo runtime event-plane implementation of [`ReplicaBus`].
//!
//! Pre-binds one `(EventPublisher, direct-ZMQ fan-in / EventSubscriber)` pair
//! asynchronously during startup so [`ReplicaBus::open_channel`] remains
//! synchronous for router stages and plugins.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{Context, Result};
use dynamo_runtime::{
    component::Endpoint,
    discovery::EventTransportKind,
    traits::DistributedRuntimeProvider,
    transports::event_plane::{
        EventPublisher, EventSubscriber, ValidatedEnvelope, uses_direct_zmq,
    },
};
use dynamo_state_sync_core::{
    BusCapabilities, ChannelSpec, EnvelopeKind, InboundItem, ReplicaBus, ReplicaBusError,
    ReplicaChannel, ReplicaEnvelope, ReplicaOp, ReplicaPublishError,
};
use parking_lot::Mutex;
use tokio::{sync::mpsc, task::JoinHandle};
use tokio_util::sync::CancellationToken;

use crate::direct_zmq_fan_in::{
    ContinuityMode, FanInEvent, FanInObservation, start_direct_zmq_fan_in,
};

struct BusTasks {
    closed: AtomicBool,
    cancel: CancellationToken,
    publisher_task: Mutex<Option<JoinHandle<()>>>,
    subscriber_task: Mutex<Option<JoinHandle<()>>>,
}

impl BusTasks {
    fn shutdown_now(&self) {
        self.closed.store(true, Ordering::Release);
        self.cancel.cancel();
        if let Some(task) = self.publisher_task.lock().take() {
            task.abort();
        }
        drop(self.subscriber_task.lock().take());
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }
}

impl Drop for BusTasks {
    fn drop(&mut self) {
        self.shutdown_now();
    }
}

/// Event-plane-backed [`ReplicaBus`] bound to one `(Endpoint, subject)`.
///
/// Uses `EventPublisher::publisher_id()` (generated fresh per incarnation with
/// `OsRng`) as [`ReplicaBus::replica_id`] so container restarts inside the same
/// Kubernetes pod never reuse a writer ID and `source_id` on received frames
/// matches `replica_id()`.
///
/// Publishes raw payload bytes directly through [`EventPublisher::publish_bytes`]
/// so wire frames remain byte-for-byte compatible with legacy typed publishers.
/// This transport is delta-only (`capabilities().supports_snapshots == false`).
pub struct EventPlaneSubjectBus {
    replica_id: u64,
    subject: &'static str,
    outbound_tx: mpsc::Sender<Vec<u8>>,
    inbound_rx: Mutex<Option<mpsc::Receiver<InboundItem>>>,
    dropped_inbound: Arc<AtomicU64>,
    tasks: Arc<BusTasks>,
}

impl EventPlaneSubjectBus {
    pub async fn start(
        endpoint: Endpoint,
        subject: &'static str,
        rcvhwm: i32,
        outbound_capacity: usize,
        inbound_capacity: usize,
    ) -> Result<Self> {
        let transport_kind = endpoint.drt().default_event_transport_kind();
        let publisher =
            EventPublisher::for_endpoint_with_transport(&endpoint, subject, transport_kind)
                .await
                .with_context(|| format!("create event publisher for subject `{subject}`"))?;
        let publisher_id = publisher.publisher_id();

        let (inbound_tx, inbound_rx) = mpsc::channel(inbound_capacity.max(1));
        let dropped_inbound = Arc::new(AtomicU64::new(0));
        let cancel = CancellationToken::new();

        let subscriber_task = if should_use_direct_sync(
            transport_kind,
            uses_direct_zmq(transport_kind),
        ) {
            let handler_tx = inbound_tx.clone();
            let handler_drops = Arc::clone(&dropped_inbound);
            let handler = move |envelope: ValidatedEnvelope| {
                let item = InboundItem::Message(ReplicaEnvelope {
                    source_id: envelope.publisher_id,
                    kind: EnvelopeKind::Delta,
                    payload: envelope.payload.to_vec(),
                });
                if let Err(error) = handler_tx.try_send(item) {
                    let total = handler_drops.fetch_add(1, Ordering::Relaxed) + 1;
                    if total == 1 || total.is_power_of_two() {
                        tracing::warn!(
                            %error,
                            subject,
                            dropped_total = total,
                            "inbound replica channel full; dropping direct-ZMQ event"
                        );
                    }
                }
                Ok(())
            };
            let gap_tx = inbound_tx;
            let gap_drops = Arc::clone(&dropped_inbound);
            let observer = move |observation: FanInObservation| match observation.event {
                FanInEvent::SequenceGap { missing } => {
                    if let Err(error) = gap_tx.try_send(InboundItem::SequenceGap {
                        source_id: observation.publisher_id,
                        missing,
                    }) {
                        let total = gap_drops.fetch_add(1, Ordering::Relaxed) + 1;
                        tracing::warn!(
                            %error,
                            subject,
                            publisher_id = observation.publisher_id,
                            missing,
                            dropped_total = total,
                            "inbound replica channel full; dropping sequence-gap notice"
                        );
                    }
                }
                FanInEvent::OutOfOrder => tracing::warn!(
                    publisher_id = observation.publisher_id,
                    generation = observation.generation,
                    subject,
                    "direct-ZMQ replica source received a non-increasing sequence"
                ),
                _ => {}
            };
            start_direct_zmq_fan_in(
                endpoint,
                subject,
                rcvhwm,
                Some(publisher_id),
                ContinuityMode::TrackFromZero,
                cancel.clone(),
                handler,
                observer,
            )
            .await
            .with_context(|| format!("start direct-ZMQ subscriber for subject `{subject}`"))?
        } else {
            let mut subscriber =
                EventSubscriber::for_endpoint_with_transport(&endpoint, subject, transport_kind)
                    .await
                    .with_context(|| format!("create event subscriber for subject `{subject}`"))?;
            let subscriber_cancel = cancel.clone();
            let sub_drops = Arc::clone(&dropped_inbound);
            tokio::spawn(async move {
                loop {
                    let event = tokio::select! {
                        _ = subscriber_cancel.cancelled() => return,
                        event = subscriber.next() => event,
                    };
                    let Some(event) = event else {
                        return;
                    };
                    match event {
                        Ok(envelope) => {
                            if envelope.publisher_id == publisher_id {
                                continue;
                            }
                            let item = InboundItem::Message(ReplicaEnvelope {
                                source_id: envelope.publisher_id,
                                kind: EnvelopeKind::Delta,
                                payload: envelope.payload.to_vec(),
                            });
                            if let Err(error) = inbound_tx.try_send(item) {
                                let total = sub_drops.fetch_add(1, Ordering::Relaxed) + 1;
                                if total == 1 || total.is_power_of_two() {
                                    tracing::warn!(
                                        %error,
                                        subject,
                                        dropped_total = total,
                                        "inbound replica channel full; dropping event-plane update"
                                    );
                                }
                            }
                        }
                        Err(error) => {
                            tracing::trace!(
                                %error,
                                subject,
                                "failed to receive best-effort replica event"
                            );
                        }
                    }
                }
            })
        };

        let (outbound_tx, mut outbound_rx) = mpsc::channel::<Vec<u8>>(outbound_capacity.max(1));
        let publisher_cancel = cancel.clone();
        let publisher_task = tokio::spawn(async move {
            loop {
                let payload = tokio::select! {
                    _ = publisher_cancel.cancelled() => return,
                    payload = outbound_rx.recv() => payload,
                };
                let Some(payload) = payload else {
                    return;
                };
                if let Err(error) = publisher.publish_bytes(payload).await {
                    tracing::trace!(
                        %error,
                        subject,
                        "failed to publish best-effort replica event"
                    );
                }
            }
        });

        Ok(Self {
            replica_id: publisher_id,
            subject,
            outbound_tx,
            inbound_rx: Mutex::new(Some(inbound_rx)),
            dropped_inbound,
            tasks: Arc::new(BusTasks {
                closed: AtomicBool::new(false),
                cancel,
                publisher_task: Mutex::new(Some(publisher_task)),
                subscriber_task: Mutex::new(Some(subscriber_task)),
            }),
        })
    }

    pub fn dropped_inbound_count(&self) -> u64 {
        self.dropped_inbound.load(Ordering::Relaxed)
    }

    pub fn shutdown_now(&self) {
        self.tasks.shutdown_now();
    }
}

impl ReplicaBus for EventPlaneSubjectBus {
    fn replica_id(&self) -> u64 {
        self.replica_id
    }

    fn capabilities(&self) -> BusCapabilities {
        BusCapabilities {
            supports_snapshots: false,
            supports_keys: false,
        }
    }

    fn open_channel(&self, spec: ChannelSpec) -> Result<ReplicaChannel, ReplicaBusError> {
        if self.tasks.is_closed() {
            return Err(ReplicaBusError::Closed);
        }
        if !spec.filter_self {
            return Err(ReplicaBusError::Unsupported(
                "EventPlaneSubjectBus always filters self-originated messages".to_string(),
            ));
        }
        if spec.topic.as_ref() != self.subject {
            return Err(ReplicaBusError::InvalidTopic(format!(
                "subject bus bound to {:?} cannot open {:?}",
                self.subject, spec.topic
            )));
        }
        let Some(inbound_rx) = self.inbound_rx.lock().take() else {
            return Err(ReplicaBusError::DuplicateTopic(spec.topic.into_owned()));
        };

        let outbound_tx = self.outbound_tx.clone();
        let publish = Arc::new(move |op: ReplicaOp| {
            outbound_tx
                .try_send(op.into_payload())
                .map_err(|err| match err {
                    mpsc::error::TrySendError::Full(_) => ReplicaPublishError::Full,
                    mpsc::error::TrySendError::Closed(_) => ReplicaPublishError::Closed,
                })
        });
        let request_snapshot = Arc::new(|| Err(ReplicaPublishError::Unsupported));
        let drop_tasks = Arc::clone(&self.tasks);

        Ok(ReplicaChannel::new(
            self.replica_id,
            spec.topic,
            self.capabilities(),
            publish,
            request_snapshot,
            inbound_rx,
            move || {
                drop_tasks.shutdown_now();
            },
        ))
    }
}

pub fn should_use_direct_sync(
    transport_kind: EventTransportKind,
    direct_zmq_topology: bool,
) -> bool {
    transport_kind == EventTransportKind::Zmq && direct_zmq_topology
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

    #[test]
    fn direct_sync_is_selected_only_for_unbrokered_zmq() {
        assert!(should_use_direct_sync(EventTransportKind::Zmq, true));
        assert!(!should_use_direct_sync(EventTransportKind::Zmq, false));
        assert!(!should_use_direct_sync(EventTransportKind::Nats, false));
    }

    #[tokio::test]
    async fn subject_bus_mints_fresh_replica_ids_reports_closed_and_rejects_unsupported_spec() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let endpoint = drt
            .namespace(format!("replica-bus-test-{}", uuid::Uuid::new_v4()))
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("generate");

        let bus_a = EventPlaneSubjectBus::start(endpoint.clone(), "test_subject", 64, 16, 16)
            .await
            .unwrap();
        let bus_b = EventPlaneSubjectBus::start(endpoint, "test_subject", 64, 16, 16)
            .await
            .unwrap();

        // Two incarnations in the same process/pod must receive distinct writer IDs.
        assert_ne!(bus_a.replica_id(), bus_b.replica_id());
        assert!(!bus_a.capabilities().supports_snapshots);
        assert!(!bus_a.capabilities().supports_keys);

        assert!(matches!(
            bus_a.open_channel(ChannelSpec::new("test_subject").with_filter_self(false)),
            Err(ReplicaBusError::Unsupported(_))
        ));

        let ch = bus_a
            .open_channel(ChannelSpec::new("test_subject"))
            .unwrap();
        assert_eq!(ch.request_snapshot(), Err(ReplicaPublishError::Unsupported));

        drop(ch);
        assert!(matches!(
            bus_a.open_channel(ChannelSpec::new("test_subject")),
            Err(ReplicaBusError::Closed)
        ));

        bus_b.shutdown_now();
    }
}
