// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-specific glue for [`ActiveSequencesMultiWorker`].
//!
//! This module provides the concrete [`SequencePublisher`] and [`SequenceSubscriber`]
//! implementations that wire the runtime-agnostic business logic (in `dynamo_kv_router`)
//! to the configured event transport and Prometheus metrics.

mod direct_zmq;

use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_slot_tracker::host::{
    ActiveSequenceEvent, ActiveSequenceEventBatch, MAX_REPLICA_BATCH_DURATION,
    MAX_REPLICA_BATCH_EVENTS,
};
pub use dynamo_slot_tracker::host::{
    ActiveSequencesMultiWorker, ReplicaRequestLeaseObserver, RequestId, SchedulerLoadSnapshot,
    SequenceError, SequencePublishQueueError, SequencePublisher, SequenceRequest,
    SequenceSubscriber,
};

use anyhow::Result;
use dynamo_runtime::component::Endpoint;
use dynamo_runtime::traits::DistributedRuntimeProvider;
use dynamo_runtime::transports::event_plane::{
    EventPublisher, EventSubscriber, EventTransportKind, TypedEventSubscriber,
};
use std::collections::VecDeque;
use std::future::Future;
#[cfg(test)]
use std::sync::Arc;
use std::task::{Context, Poll};
use tokio::sync::mpsc;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

#[cfg(test)]
use dynamo_runtime::transports::event_plane::MsgpackCodec;

// for inter-router comms
pub const ACTIVE_SEQUENCES_SUBJECT: &str = "active_sequences_events";

// Match the existing standalone replica-sync queue. Lifecycle callers enqueue without awaiting;
// if the queue is full, the newest event is dropped without blocking the local mutation.
const REPLICA_EVENT_CHANNEL_CAPACITY: usize = 100_000;

/// How active-sequence events are framed on the wire for a transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveSequenceEventWireFormat {
    Singleton,
    Batch,
}

fn active_sequence_event_wire_format(
    transport_kind: EventTransportKind,
) -> ActiveSequenceEventWireFormat {
    match transport_kind {
        EventTransportKind::Nats => ActiveSequenceEventWireFormat::Singleton,
        EventTransportKind::Zmq => ActiveSequenceEventWireFormat::Batch,
    }
}

/// Cloneable handle for bounded active-sequence event publication.
#[derive(Clone)]
pub struct ActiveSequenceEventPublisher {
    event_tx: mpsc::Sender<ActiveSequenceEvent>,
    cancellation_token: CancellationToken,
}

impl ActiveSequenceEventPublisher {
    pub fn channel(
        capacity: usize,
        cancellation_token: CancellationToken,
    ) -> (Self, mpsc::Receiver<ActiveSequenceEvent>) {
        let (event_tx, event_rx) = mpsc::channel(capacity);
        (
            Self {
                event_tx,
                cancellation_token,
            },
            event_rx,
        )
    }

    fn enqueue(&self, event: ActiveSequenceEvent) -> anyhow::Result<()> {
        match self.event_tx.try_send(event) {
            Ok(()) => Ok(()),
            Err(mpsc::error::TrySendError::Full(event)) => {
                Err(SequencePublishQueueError::full(event, self.event_tx.max_capacity()).into())
            }
            Err(mpsc::error::TrySendError::Closed(event)) => {
                Err(SequencePublishQueueError::closed(
                    event,
                    self.event_tx.max_capacity(),
                    self.cancellation_token.is_cancelled(),
                )
                .into())
            }
        }
    }

    pub async fn for_endpoint(endpoint: &Endpoint, capacity: usize) -> Result<Self> {
        anyhow::ensure!(
            capacity > 0,
            "active-sequence queue capacity must be positive"
        );
        let cancellation_token = CancellationToken::new();
        let transport_kind = endpoint.drt().default_event_transport_kind();
        let event_publisher = EventPublisher::for_endpoint_with_transport(
            endpoint,
            ACTIVE_SEQUENCES_SUBJECT,
            transport_kind,
        )
        .await?;
        let (event_sender, event_rx) = Self::channel(capacity, cancellation_token.clone());
        match active_sequence_event_wire_format(transport_kind) {
            ActiveSequenceEventWireFormat::Singleton => {
                tokio::spawn(run_replica_singleton_publisher(
                    event_publisher,
                    event_rx,
                    cancellation_token,
                ));
            }
            ActiveSequenceEventWireFormat::Batch => {
                tokio::spawn(run_replica_batch_publisher(
                    event_publisher,
                    event_rx,
                    cancellation_token,
                ));
            }
        }
        Ok(event_sender)
    }

    /// Emit a worker-origin prefill completion mark.
    pub fn mark_prefill_completed(
        &self,
        request_id: String,
        worker_id: u64,
        dp_rank: u32,
    ) -> anyhow::Result<()> {
        let worker = WorkerWithDpRank::new(worker_id, dp_rank);
        self.enqueue(ActiveSequenceEvent {
            request_id,
            worker,
            data: dynamo_slot_tracker::host::ActiveSequenceEventData::MarkPrefillCompleted,
            router_id: worker.worker_id,
            origin: dynamo_slot_tracker::host::ActiveSequenceEventOrigin::Worker,
        })
    }
}

/// One event per message, for transports that carry singletons.
trait SingletonEventPublisher: Send + Sync {
    fn publish_event(
        &self,
        event: &ActiveSequenceEvent,
    ) -> impl Future<Output = anyhow::Result<()>> + Send;
}

impl SingletonEventPublisher for EventPublisher {
    async fn publish_event(&self, event: &ActiveSequenceEvent) -> anyhow::Result<()> {
        self.publish(event).await
    }
}

async fn run_replica_singleton_publisher<P: SingletonEventPublisher>(
    publisher: P,
    mut event_rx: mpsc::Receiver<ActiveSequenceEvent>,
    cancellation_token: CancellationToken,
) {
    loop {
        let event = tokio::select! {
            _ = cancellation_token.cancelled() => break,
            event = event_rx.recv() => match event {
                Some(event) => event,
                None => break,
            },
        };
        // Replica sync is best-effort, so cancellation drops an in-flight publish rather than
        // delaying shutdown on transport backpressure.
        let publish_result = tokio::select! {
            _ = cancellation_token.cancelled() => break,
            result = publisher.publish_event(&event) => result,
        };
        if let Err(error) = publish_result {
            tracing::error!(
                request_id = %event.request_id,
                worker = ?event.worker,
                error = %error,
                "Failed to publish active-sequence replica event"
            );
        }
    }
}

async fn publish_replica_batch(publisher: &EventPublisher, events: Vec<ActiveSequenceEvent>) {
    let batch = ActiveSequenceEventBatch { events };
    let first_request_id = &batch
        .events
        .first()
        .expect("replica batch must contain an event")
        .request_id;
    let last_request_id = &batch
        .events
        .last()
        .expect("replica batch must contain an event")
        .request_id;

    if let Err(error) = publisher.publish(&batch).await {
        tracing::error!(
            event_count = batch.events.len(),
            first_request_id = %first_request_id,
            last_request_id = %last_request_id,
            error = %error,
            "Failed to publish active-sequence replica batch"
        );
    }
}

async fn collect_replica_batch(
    first_event: ActiveSequenceEvent,
    event_rx: &mut mpsc::Receiver<ActiveSequenceEvent>,
    cancellation_token: &CancellationToken,
) -> (Vec<ActiveSequenceEvent>, bool) {
    let mut events = Vec::with_capacity(MAX_REPLICA_BATCH_EVENTS);
    events.push(first_event);
    let deadline = Instant::now() + MAX_REPLICA_BATCH_DURATION;
    let flush_timer = tokio::time::sleep_until(deadline);
    tokio::pin!(flush_timer);

    while events.len() < MAX_REPLICA_BATCH_EVENTS {
        tokio::select! {
            _ = cancellation_token.cancelled() => return (events, true),
            _ = &mut flush_timer => break,
            event = event_rx.recv() => match event {
                Some(event) => events.push(event),
                None => return (events, true),
            },
        }
    }

    (events, false)
}

async fn run_replica_batch_publisher(
    publisher: EventPublisher,
    mut event_rx: mpsc::Receiver<ActiveSequenceEvent>,
    cancellation_token: CancellationToken,
) {
    loop {
        let first_event = tokio::select! {
            _ = cancellation_token.cancelled() => break,
            event = event_rx.recv() => match event {
                Some(event) => event,
                None => break,
            },
        };
        let (events, stop_after_flush) =
            collect_replica_batch(first_event, &mut event_rx, &cancellation_token).await;
        publish_replica_batch(&publisher, events).await;
        if stop_after_flush {
            break;
        }
    }
}

enum ActiveSequenceEventSubscriber {
    Nats(TypedEventSubscriber<ActiveSequenceEvent>),
    Zmq(TypedEventSubscriber<ActiveSequenceEventBatch>),
}

/// Concrete [`SequenceSubscriber`] backed by the configured runtime event transport.
pub struct RuntimeSequenceSubscriber {
    inner: ActiveSequenceEventSubscriber,
    pending: VecDeque<ActiveSequenceEvent>,
}

impl RuntimeSequenceSubscriber {
    pub async fn for_endpoint(endpoint: &Endpoint) -> Result<Self> {
        let transport_kind = endpoint.drt().default_event_transport_kind();
        let subscriber = EventSubscriber::for_endpoint_with_transport(
            endpoint,
            ACTIVE_SEQUENCES_SUBJECT,
            transport_kind,
        )
        .await?;
        let inner = match active_sequence_event_wire_format(transport_kind) {
            ActiveSequenceEventWireFormat::Singleton => {
                ActiveSequenceEventSubscriber::Nats(subscriber.typed::<ActiveSequenceEvent>())
            }
            ActiveSequenceEventWireFormat::Batch => {
                ActiveSequenceEventSubscriber::Zmq(subscriber.typed::<ActiveSequenceEventBatch>())
            }
        };
        Ok(Self {
            inner,
            pending: VecDeque::new(),
        })
    }
}

impl SequenceSubscriber for RuntimeSequenceSubscriber {
    async fn next_event(&mut self) -> Option<anyhow::Result<ActiveSequenceEvent>> {
        loop {
            if let Some(event) = self.pending.pop_front() {
                return Some(Ok(event));
            }
            match &mut self.inner {
                ActiveSequenceEventSubscriber::Nats(subscriber) => {
                    return match subscriber.next().await? {
                        Ok((_envelope, event)) => Some(Ok(event)),
                        Err(error) => Some(Err(error)),
                    };
                }
                ActiveSequenceEventSubscriber::Zmq(subscriber) => match subscriber.next().await? {
                    Ok((_envelope, batch)) => self.pending.extend(batch.events),
                    Err(error) => return Some(Err(error)),
                },
            }
        }
    }

    fn poll_next_event(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<anyhow::Result<ActiveSequenceEvent>>> {
        loop {
            if let Some(event) = self.pending.pop_front() {
                return Poll::Ready(Some(Ok(event)));
            }
            match &mut self.inner {
                ActiveSequenceEventSubscriber::Nats(subscriber) => {
                    return match subscriber.poll_next(cx) {
                        Poll::Ready(Some(Ok((_envelope, event)))) => Poll::Ready(Some(Ok(event))),
                        Poll::Ready(Some(Err(error))) => Poll::Ready(Some(Err(error))),
                        Poll::Ready(None) => Poll::Ready(None),
                        Poll::Pending => Poll::Pending,
                    };
                }
                ActiveSequenceEventSubscriber::Zmq(subscriber) => match subscriber.poll_next(cx) {
                    Poll::Ready(Some(Ok((_envelope, batch)))) => self.pending.extend(batch.events),
                    Poll::Ready(Some(Err(error))) => return Poll::Ready(Some(Err(error))),
                    Poll::Ready(None) => return Poll::Ready(None),
                    Poll::Pending => return Poll::Pending,
                },
            }
        }
    }
}

/// Replica-sync channels for an embedded selection partition over the runtime
/// event plane. Inbound events on `ACTIVE_SEQUENCES_SUBJECT` are always
/// forwarded; outbound events are published only when `publishes_outbound` is
/// set. The inbound leg runs when the returned [`ReplicaIngress`] is started,
/// so the caller can install every consumer of lifecycle events first.
pub async fn host_replica_channels(
    endpoint: &Endpoint,
    router_id: u64,
    publishes_outbound: bool,
    cancellation_token: CancellationToken,
) -> Result<(dynamo_scheduler::host::HostReplicaChannels, ReplicaIngress)> {
    let transport_kind = endpoint.drt().default_event_transport_kind();
    let (event_sender, local_publisher_id) = if publishes_outbound {
        let (event_sender, event_rx) = mpsc::channel(REPLICA_EVENT_CHANNEL_CAPACITY);
        let publisher_cancellation_token = cancellation_token.clone();
        let event_publisher = EventPublisher::for_endpoint_with_transport(
            endpoint,
            ACTIVE_SEQUENCES_SUBJECT,
            transport_kind,
        )
        .await?;
        let local_publisher_id = event_publisher.publisher_id();
        match active_sequence_event_wire_format(transport_kind) {
            ActiveSequenceEventWireFormat::Singleton => {
                tokio::spawn(run_replica_singleton_publisher(
                    event_publisher,
                    event_rx,
                    publisher_cancellation_token,
                ));
            }
            ActiveSequenceEventWireFormat::Batch => {
                tokio::spawn(run_replica_batch_publisher(
                    event_publisher,
                    event_rx,
                    publisher_cancellation_token,
                ));
            }
        }
        (Some(event_sender), Some(local_publisher_id))
    } else {
        (None, None)
    };

    let (inbound_tx, inbound_rx) = mpsc::channel(REPLICA_EVENT_CHANNEL_CAPACITY);
    let ingress = ReplicaIngress {
        endpoint: endpoint.clone(),
        inbound_tx: inbound_tx.clone(),
        local_publisher_id,
        cancellation_token,
    };
    Ok((
        dynamo_scheduler::host::HostReplicaChannels {
            outbound: event_sender,
            inbound_tx,
            inbound_rx,
            process_id: router_id,
            ingress_observer: None,
        },
        ingress,
    ))
}

/// The inbound leg of [`host_replica_channels`]: peer replica events and
/// worker-origin completion marks feed `inbound_tx` from the direct-ZMQ
/// fan-in or the runtime subscriber, whichever the transport selects.
pub struct ReplicaIngress {
    endpoint: Endpoint,
    inbound_tx: mpsc::Sender<ActiveSequenceEvent>,
    local_publisher_id: Option<u64>,
    cancellation_token: CancellationToken,
}

impl ReplicaIngress {
    pub async fn start(self) {
        let transport_kind = self.endpoint.drt().default_event_transport_kind();
        let direct = direct_zmq::DirectZmqSequenceConfig::from_env();
        let ingress_result = if direct.should_use_direct(transport_kind) {
            direct_zmq::start(
                self.endpoint,
                self.inbound_tx,
                direct.rcvhwm,
                self.local_publisher_id,
                self.cancellation_token,
            )
            .await
            .map(|_supervisor| ())
        } else {
            RuntimeSequenceSubscriber::for_endpoint(&self.endpoint)
                .await
                .map(|subscriber| {
                    tokio::spawn(forward_replica_events(
                        subscriber,
                        self.inbound_tx,
                        self.cancellation_token,
                    ));
                })
        };
        if let Err(error) = ingress_result {
            tracing::warn!(
                %error,
                "active-sequence event ingress unavailable; continuing with response-side cleanup"
            );
        }
    }
}

async fn forward_replica_events(
    mut subscriber: RuntimeSequenceSubscriber,
    forward_tx: mpsc::Sender<ActiveSequenceEvent>,
    cancellation_token: CancellationToken,
) {
    loop {
        let next = tokio::select! {
            _ = cancellation_token.cancelled() => break,
            next = subscriber.next_event() => next,
        };
        match next {
            Some(Ok(event)) => {
                if forward_tx.send(event).await.is_err() {
                    break;
                }
            }
            Some(Err(error)) => {
                tracing::warn!(%error, "replica-sync subscriber error; continuing");
            }
            None => break,
        }
    }
}

#[derive(serde::Serialize)]
struct ActiveSequenceEventBatchRef<'a> {
    events: &'a [ActiveSequenceEvent],
}

enum BusReplicaKind {
    Batch(
        dynamo_state_sync_core::BatchedStateSyncHandle<
            ActiveSequenceEvent,
            ActiveSequenceEventBatch,
        >,
    ),
    Singleton(dynamo_state_sync_core::StateSyncHandle<ActiveSequenceEvent>),
}

/// Guard owning the [`crate::replica_bus::EventPlaneSubjectBus`] and typed
/// handle created by [`host_replica_channels_via_bus`].
pub struct BusReplicaHandle {
    bus: crate::replica_bus::EventPlaneSubjectBus,
    handle: BusReplicaKind,
}

impl BusReplicaHandle {
    pub fn shutdown_now(&self) {
        match &self.handle {
            BusReplicaKind::Batch(h) => h.shutdown_now(),
            BusReplicaKind::Singleton(h) => h.shutdown_now(),
        }
        self.bus.shutdown_now();
    }
}

impl Drop for BusReplicaHandle {
    fn drop(&mut self) {
        self.shutdown_now();
    }
}

/// Active-sequence replica-sync channels over
/// [`crate::replica_bus::EventPlaneSubjectBus`] +
/// [`dynamo_state_sync_core::BatchedStateSyncHandle`] (ZMQ) /
/// [`dynamo_state_sync_core::StateSyncHandle`] (NATS), preserving exact N-2
/// wire formats, rollback env vars, `publishes_outbound == false` silence, and
/// all `ActiveSequenceZmqIngressMetrics` counters.
pub async fn host_replica_channels_via_bus(
    endpoint: &Endpoint,
    router_id: u64,
    publishes_outbound: bool,
    cancellation_token: CancellationToken,
) -> Result<(
    dynamo_scheduler::host::HostReplicaChannels,
    BusReplicaHandle,
)> {
    let transport_kind = endpoint.drt().default_event_transport_kind();
    let direct = direct_zmq::DirectZmqSequenceConfig::from_env();
    let metrics =
        crate::metrics::ActiveSequenceZmqIngressMetrics::from_component(endpoint.component());
    let obs_metrics = metrics.clone();
    let fan_in_observer: crate::replica_bus::FanInObserverFn =
        std::sync::Arc::new(move |observation| match observation.event {
            crate::direct_zmq_fan_in::FanInEvent::SourceStarted => obs_metrics.source_started(),
            crate::direct_zmq_fan_in::FanInEvent::SourceStopped => obs_metrics.source_stopped(),
            crate::direct_zmq_fan_in::FanInEvent::Disconnected
            | crate::direct_zmq_fan_in::FanInEvent::DiscoveryReset => {}
            crate::direct_zmq_fan_in::FanInEvent::Reconnect => obs_metrics.record_reconnect(),
            crate::direct_zmq_fan_in::FanInEvent::Replacement => obs_metrics.record_replacement(),
            crate::direct_zmq_fan_in::FanInEvent::EnvelopeDecodeError => {
                obs_metrics.record_envelope_decode_error()
            }
            crate::direct_zmq_fan_in::FanInEvent::IdentityMismatch => {
                obs_metrics.record_identity_error()
            }
            crate::direct_zmq_fan_in::FanInEvent::SequenceGap { missing } => {
                obs_metrics.record_gap(missing)
            }
            crate::direct_zmq_fan_in::FanInEvent::OutOfOrder => obs_metrics.record_out_of_order(),
            crate::direct_zmq_fan_in::FanInEvent::ForcedAbort => obs_metrics.record_forced_abort(),
        });

    let bus = crate::replica_bus::EventPlaneSubjectBus::start_with_config(
        endpoint.clone(),
        ACTIVE_SEQUENCES_SUBJECT,
        crate::replica_bus::EventPlaneBusConfig {
            rcvhwm: direct.rcvhwm,
            outbound_capacity: dynamo_state_sync_core::DEFAULT_CHANNEL_CAPACITY,
            inbound_capacity: dynamo_state_sync_core::DEFAULT_CHANNEL_CAPACITY,
            publishes_outbound,
            direct_zmq_enabled: direct.should_use_direct(transport_kind),
            cancel: Some(cancellation_token.clone()),
            fan_in_observer: Some(fan_in_observer),
        },
    )
    .await?;

    let (inbound_tx, inbound_rx) = mpsc::channel(REPLICA_EVENT_CHANNEL_CAPACITY);
    let forward_tx = inbound_tx.clone();

    let (outbound, handle) = match active_sequence_event_wire_format(transport_kind) {
        ActiveSequenceEventWireFormat::Batch => {
            let policy = dynamo_state_sync_core::BatchPolicy::new(
                MAX_REPLICA_BATCH_EVENTS,
                MAX_REPLICA_BATCH_DURATION,
                REPLICA_EVENT_CHANNEL_CAPACITY,
            );
            let h = dynamo_state_sync_core::BatchedStateSyncHandle::<
                ActiveSequenceEvent,
                ActiveSequenceEventBatch,
            >::open(
                &bus,
                ACTIVE_SEQUENCES_SUBJECT,
                policy,
                publishes_outbound,
                |events, buf| {
                    dynamo_state_sync_core::encode_msgpack_into(
                        buf,
                        &ActiveSequenceEventBatchRef { events },
                    )
                },
                move |event| match event {
                    dynamo_state_sync_core::BatchedStateSyncEvent::Batch { batch, .. } => {
                        if batch.events.len() > MAX_REPLICA_BATCH_EVENTS {
                            metrics.record_payload_decode_error();
                            return;
                        }
                        for item in batch.events {
                            if forward_tx.try_send(item).is_err() {
                                metrics.record_dropped_event();
                            }
                        }
                    }
                    dynamo_state_sync_core::BatchedStateSyncEvent::DecodeError { .. } => {
                        metrics.record_payload_decode_error();
                    }
                    dynamo_state_sync_core::BatchedStateSyncEvent::SequenceGap { .. } => {}
                },
            )?;
            let outbound = h.outbound_sender();
            (outbound, BusReplicaKind::Batch(h))
        }
        ActiveSequenceEventWireFormat::Singleton => {
            let h = dynamo_state_sync_core::StateSyncHandle::<ActiveSequenceEvent>::open(
                &bus,
                ACTIVE_SEQUENCES_SUBJECT,
                move |event| {
                    if let dynamo_state_sync_core::StateSyncEvent::Delta { item, .. } = event
                        && forward_tx.try_send(item).is_err()
                    {
                        metrics.record_dropped_event();
                    }
                },
            )?;
            let outbound = if publishes_outbound {
                let (tx, mut rx) =
                    mpsc::channel::<ActiveSequenceEvent>(REPLICA_EVENT_CHANNEL_CAPACITY);
                let pub_handle = h.clone();
                let pub_cancel = cancellation_token;
                tokio::spawn(async move {
                    loop {
                        let ev = tokio::select! {
                            _ = pub_cancel.cancelled() => break,
                            ev = rx.recv() => match ev {
                                Some(ev) => ev,
                                None => break,
                            },
                        };
                        let _ = pub_handle.try_emit(&ev);
                    }
                });
                Some(tx)
            } else {
                None
            };
            (outbound, BusReplicaKind::Singleton(h))
        }
    };

    Ok((
        dynamo_scheduler::host::HostReplicaChannels {
            outbound,
            inbound_tx,
            inbound_rx,
            process_id: router_id,
            ingress_observer: None,
        },
        BusReplicaHandle { bus, handle },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_slot_tracker::host::ActiveSequenceEventData;
    use tokio::time::Instant;

    fn free_event(request_id: impl Into<String>) -> ActiveSequenceEvent {
        ActiveSequenceEvent {
            request_id: request_id.into(),
            worker: WorkerWithDpRank::new(1, 0),
            data: ActiveSequenceEventData::Free,
            router_id: 7,
            origin: Default::default(),
        }
    }

    fn add_event(request_id: impl Into<String>) -> ActiveSequenceEvent {
        ActiveSequenceEvent {
            request_id: request_id.into(),
            worker: WorkerWithDpRank::new(1, 0),
            data: ActiveSequenceEventData::AddRequest {
                token_sequence: None,
                track_prefill_tokens: false,
                expected_output_tokens: None,
                prefill_load_hint: None,
            },
            router_id: 7,
            origin: Default::default(),
        }
    }

    fn mark_event(request_id: impl Into<String>) -> ActiveSequenceEvent {
        ActiveSequenceEvent {
            request_id: request_id.into(),
            worker: WorkerWithDpRank::new(1, 0),
            data: ActiveSequenceEventData::MarkPrefillCompleted,
            router_id: 7,
            origin: Default::default(),
        }
    }

    struct BlockingSingletonPublisher {
        attempted_tx: mpsc::UnboundedSender<&'static str>,
        release_add: Arc<tokio::sync::Notify>,
        active: Arc<std::sync::atomic::AtomicUsize>,
        max_active: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl SingletonEventPublisher for BlockingSingletonPublisher {
        async fn publish_event(&self, event: &ActiveSequenceEvent) -> anyhow::Result<()> {
            let event_name = match &event.data {
                ActiveSequenceEventData::AddRequest { .. } => "add",
                ActiveSequenceEventData::MarkPrefillCompleted => "mark",
                ActiveSequenceEventData::Free => "free",
            };
            let active = self
                .active
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                + 1;
            self.max_active
                .fetch_max(active, std::sync::atomic::Ordering::SeqCst);
            self.attempted_tx.send(event_name).unwrap();

            if event_name == "add" {
                self.release_add.notified().await;
            }

            self.active
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);

            if event_name == "mark" {
                anyhow::bail!("synthetic singleton publish failure");
            }
            Ok(())
        }
    }

    #[test]
    fn active_sequence_publish_sender_preserves_lifecycle_order() {
        let (sender, mut event_rx) =
            ActiveSequenceEventPublisher::channel(3, CancellationToken::new());
        sender.enqueue(add_event("ordered")).unwrap();
        sender.enqueue(mark_event("ordered")).unwrap();
        sender.enqueue(free_event("ordered")).unwrap();

        assert!(matches!(
            event_rx.try_recv().unwrap().data,
            ActiveSequenceEventData::AddRequest { .. }
        ));
        assert!(matches!(
            event_rx.try_recv().unwrap().data,
            ActiveSequenceEventData::MarkPrefillCompleted
        ));
        assert!(matches!(
            event_rx.try_recv().unwrap().data,
            ActiveSequenceEventData::Free
        ));
    }

    #[test]
    fn active_sequence_publish_sender_drops_newest_when_full() {
        let (sender, mut event_rx) =
            ActiveSequenceEventPublisher::channel(1, CancellationToken::new());
        sender.enqueue(add_event("accepted")).unwrap();

        let error = sender
            .enqueue(free_event("dropped"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("queue full"));
        assert!(error.contains("request_id=dropped"));
        assert!(error.contains("capacity=1"));
        assert_eq!(event_rx.len(), 1);
        assert_eq!(event_rx.try_recv().unwrap().request_id, "accepted");
    }

    #[test]
    fn active_sequence_publish_sender_classifies_closed_queue_by_cancellation() {
        let cancellation_token = CancellationToken::new();
        let (sender, event_rx) =
            ActiveSequenceEventPublisher::channel(1, cancellation_token.clone());
        drop(event_rx);

        let unexpected = sender.enqueue(free_event("unexpected")).unwrap_err();
        assert!(matches!(
            unexpected.downcast_ref::<SequencePublishQueueError>(),
            Some(SequencePublishQueueError::Closed {
                during_shutdown: false,
                ..
            })
        ));

        cancellation_token.cancel();
        let shutdown = sender.enqueue(free_event("shutdown")).unwrap_err();
        assert!(matches!(
            shutdown.downcast_ref::<SequencePublishQueueError>(),
            Some(SequencePublishQueueError::Closed {
                during_shutdown: true,
                ..
            })
        ));
    }

    #[tokio::test]
    async fn active_sequence_singleton_publisher_serializes_and_stops_on_cancellation() {
        let (attempted_tx, mut attempted_rx) = mpsc::unbounded_channel();
        let release_add = Arc::new(tokio::sync::Notify::new());
        let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let max_active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let publisher = BlockingSingletonPublisher {
            attempted_tx,
            release_add: Arc::clone(&release_add),
            active,
            max_active: Arc::clone(&max_active),
        };
        let (event_tx, event_rx) = mpsc::channel(3);
        event_tx.send(add_event("ordered")).await.unwrap();
        event_tx.send(mark_event("ordered")).await.unwrap();
        event_tx.send(free_event("ordered")).await.unwrap();

        let cancellation_token = CancellationToken::new();
        let task = tokio::spawn(run_replica_singleton_publisher(
            publisher,
            event_rx,
            cancellation_token.clone(),
        ));

        let first = tokio::time::timeout(std::time::Duration::from_secs(1), attempted_rx.recv())
            .await
            .expect("AddRequest publish should start")
            .expect("attempt channel should remain open");
        assert_eq!(first, "add");
        assert!(attempted_rx.try_recv().is_err());
        assert_eq!(max_active.load(std::sync::atomic::Ordering::SeqCst), 1);

        release_add.notify_one();
        let mut attempted = vec![first];
        for _ in 0..2 {
            attempted.push(
                tokio::time::timeout(std::time::Duration::from_secs(1), attempted_rx.recv())
                    .await
                    .expect("all queued publishes should be attempted")
                    .expect("attempt channel should remain open"),
            );
        }

        assert_eq!(attempted, ["add", "mark", "free"]);
        assert_eq!(max_active.load(std::sync::atomic::Ordering::SeqCst), 1);

        event_tx.send(add_event("blocked")).await.unwrap();
        let blocked = tokio::time::timeout(std::time::Duration::from_secs(1), attempted_rx.recv())
            .await
            .expect("blocked AddRequest publish should start")
            .expect("attempt channel should remain open");
        assert_eq!(blocked, "add");

        cancellation_token.cancel();
        tokio::time::timeout(std::time::Duration::from_secs(1), task)
            .await
            .expect("singleton publisher should stop after cancellation")
            .expect("singleton publisher task should not panic");
    }

    #[tokio::test(start_paused = true)]
    async fn active_sequence_batch_collection_uses_time_and_count_caps() {
        let (event_tx, mut event_rx) = mpsc::channel(MAX_REPLICA_BATCH_EVENTS + 1);
        for request_id in 0..100 {
            event_tx
                .send(free_event(format!("free-{request_id}")))
                .await
                .unwrap();
        }

        let first = event_rx.recv().await.unwrap();
        let start = Instant::now();
        let (events, stop) =
            collect_replica_batch(first, &mut event_rx, &CancellationToken::new()).await;
        assert!(!stop);
        assert_eq!(events.len(), 100);
        assert_eq!(Instant::now() - start, MAX_REPLICA_BATCH_DURATION);
        let payload = MsgpackCodec
            .encode_payload(&ActiveSequenceEventBatch { events })
            .unwrap();
        let decoded: ActiveSequenceEventBatch = MsgpackCodec.decode_payload(&payload).unwrap();
        assert_eq!(decoded.events.len(), 100);
        for (request_id, event) in decoded.events.iter().enumerate() {
            assert_eq!(event.request_id, format!("free-{request_id}"));
        }

        for request_id in 0..=MAX_REPLICA_BATCH_EVENTS {
            event_tx
                .send(free_event(format!("count-{request_id}")))
                .await
                .unwrap();
        }
        let first = event_rx.recv().await.unwrap();
        let start = Instant::now();
        let (events, stop) =
            collect_replica_batch(first, &mut event_rx, &CancellationToken::new()).await;
        assert!(!stop);
        assert_eq!(events.len(), MAX_REPLICA_BATCH_EVENTS);
        assert_eq!(Instant::now(), start);
        assert_eq!(event_rx.len(), 1);

        let last = event_rx.recv().await.unwrap();
        let start = Instant::now();
        let (remaining, stop) =
            collect_replica_batch(last, &mut event_rx, &CancellationToken::new()).await;
        assert!(!stop);
        assert_eq!(remaining.len(), 1);
        assert_eq!(Instant::now() - start, MAX_REPLICA_BATCH_DURATION);
    }

    #[test]
    fn active_sequence_wire_format_uses_singletons_only_for_nats() {
        assert_eq!(
            active_sequence_event_wire_format(EventTransportKind::Nats),
            ActiveSequenceEventWireFormat::Singleton
        );
        assert_eq!(
            active_sequence_event_wire_format(EventTransportKind::Zmq),
            ActiveSequenceEventWireFormat::Batch
        );

        let event = free_event("request");
        let singleton_payload = MsgpackCodec.encode_payload(&event).unwrap();
        let decoded_singleton: ActiveSequenceEvent =
            MsgpackCodec.decode_payload(&singleton_payload).unwrap();
        assert_eq!(decoded_singleton.request_id, "request");
        assert!(
            MsgpackCodec
                .decode_payload::<ActiveSequenceEventBatch>(&singleton_payload)
                .is_err()
        );

        let batch_payload = MsgpackCodec
            .encode_payload(&ActiveSequenceEventBatch {
                events: vec![event],
            })
            .unwrap();
        let decoded_batch: ActiveSequenceEventBatch =
            MsgpackCodec.decode_payload(&batch_payload).unwrap();
        assert_eq!(decoded_batch.events[0].request_id, "request");
        assert!(
            MsgpackCodec
                .decode_payload::<ActiveSequenceEvent>(&batch_payload)
                .is_err()
        );
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn worker_completion_ingress_runs_without_router_replica_sync() -> Result<()> {
        let runtime = dynamo_runtime::Runtime::from_current()?;
        let distributed = dynamo_runtime::DistributedRuntime::new(
            runtime,
            dynamo_runtime::distributed::DistributedConfig::process_local(),
        )
        .await?;
        let endpoint = distributed
            .namespace(format!(
                "worker-completion-ingress-{}",
                uuid::Uuid::new_v4()
            ))?
            .component("workers")?
            .endpoint("generate");
        let cancel = CancellationToken::new();
        let (mut channels, ingress) =
            host_replica_channels(&endpoint, 99, false, cancel.child_token()).await?;
        assert!(channels.outbound.is_none());
        ingress.start().await;

        let publisher = ActiveSequenceEventPublisher::for_endpoint(&endpoint, 16).await?;
        let received = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                publisher.mark_prefill_completed("worker-origin-mark".to_string(), 42, 0)?;
                tokio::select! {
                    event = channels.inbound_rx.recv() => return Ok::<_, anyhow::Error>(event),
                    _ = tokio::time::sleep(std::time::Duration::from_millis(50)) => {}
                }
            }
        })
        .await??
        .expect("inbound channel stays open");
        assert_eq!(received.request_id, "worker-origin-mark");
        assert!(matches!(
            received.data,
            ActiveSequenceEventData::MarkPrefillCompleted
        ));

        drop(publisher);
        cancel.cancel();
        distributed.shutdown();
        Ok(())
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn replica_ingress_skips_own_outbound_publisher() -> Result<()> {
        let runtime = dynamo_runtime::Runtime::from_current()?;
        let distributed = dynamo_runtime::DistributedRuntime::new(
            runtime,
            dynamo_runtime::distributed::DistributedConfig::process_local(),
        )
        .await?;
        let endpoint = distributed
            .namespace(format!("replica-ingress-self-{}", uuid::Uuid::new_v4()))?
            .component("workers")?
            .endpoint("generate");
        let cancel = CancellationToken::new();
        let (mut channels, ingress) =
            host_replica_channels(&endpoint, 1, true, cancel.child_token()).await?;
        let outbound = channels
            .outbound
            .clone()
            .expect("publishing replica has an outbound sender");
        ingress.start().await;

        let peer = ActiveSequenceEventPublisher::for_endpoint(&endpoint, 16).await?;
        let mut received = Vec::new();
        // Keep sending own events after the peer is live, so a late own
        // subscription would still surface.
        let mut rounds_after_peer = 0;
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while rounds_after_peer < 5 {
                outbound.try_send(ActiveSequenceEvent {
                    request_id: "own-event".to_string(),
                    worker: WorkerWithDpRank::new(42, 0),
                    data: ActiveSequenceEventData::MarkPrefillCompleted,
                    router_id: 1,
                    origin: Default::default(),
                })?;
                peer.mark_prefill_completed("peer-mark".to_string(), 42, 0)?;
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                while let Ok(event) = channels.inbound_rx.try_recv() {
                    received.push(event.request_id);
                }
                if received.iter().any(|id| id == "peer-mark") {
                    rounds_after_peer += 1;
                }
            }
            Ok::<_, anyhow::Error>(())
        })
        .await??;
        assert!(
            received.iter().all(|id| id == "peer-mark"),
            "replica received its own outbound events: {received:?}"
        );

        drop(peer);
        cancel.cancel();
        distributed.shutdown();
        Ok(())
    }

    /// Replica sync is scoped to the endpoint: an ingress on endpoint B never
    /// sees events published on endpoint A, even once both planes are live.
    #[tokio::test]
    #[serial_test::serial]
    async fn active_sequence_replica_sync_isolated_by_endpoint() -> Result<()> {
        let runtime = dynamo_runtime::Runtime::from_current()?;
        let distributed = dynamo_runtime::DistributedRuntime::new(
            runtime,
            dynamo_runtime::distributed::DistributedConfig::process_local(),
        )
        .await?;
        let component = distributed
            .namespace(format!(
                "active-sequence-endpoint-isolation-{}",
                uuid::Uuid::new_v4()
            ))?
            .component("workers")?;
        let endpoint_a = component.endpoint("generate-a");
        let endpoint_b = component.endpoint("generate-b");
        let cancel = CancellationToken::new();
        let (mut channels_a, ingress_a) =
            host_replica_channels(&endpoint_a, 1, false, cancel.child_token()).await?;
        let (mut channels_b, ingress_b) =
            host_replica_channels(&endpoint_b, 2, false, cancel.child_token()).await?;
        ingress_a.start().await;
        ingress_b.start().await;

        // Publish on both planes until each ingress has received something, so
        // B's silence about A cannot be blamed on B's subscription not being up.
        let publisher_a = ActiveSequenceEventPublisher::for_endpoint(&endpoint_a, 16).await?;
        let publisher_b = ActiveSequenceEventPublisher::for_endpoint(&endpoint_b, 16).await?;
        let mut received_a = Vec::new();
        let mut received_b = Vec::new();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while received_a.is_empty() || received_b.is_empty() {
                publisher_a.mark_prefill_completed("endpoint-a-mark".to_string(), 42, 0)?;
                publisher_b.mark_prefill_completed("endpoint-b-mark".to_string(), 42, 0)?;
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                while let Ok(event) = channels_a.inbound_rx.try_recv() {
                    received_a.push(event.request_id);
                }
                while let Ok(event) = channels_b.inbound_rx.try_recv() {
                    received_b.push(event.request_id);
                }
            }
            Ok::<_, anyhow::Error>(())
        })
        .await??;
        // Give late A events 250ms of silence to leak into B before judging.
        while let Ok(Some(event)) = tokio::time::timeout(
            std::time::Duration::from_millis(250),
            channels_b.inbound_rx.recv(),
        )
        .await
        {
            received_b.push(event.request_id);
        }
        assert!(
            received_a.iter().all(|id| id == "endpoint-a-mark"),
            "endpoint A received endpoint B sequence state: {received_a:?}"
        );
        assert!(
            received_b.iter().all(|id| id == "endpoint-b-mark"),
            "endpoint B received endpoint A sequence state: {received_b:?}"
        );

        drop((publisher_a, publisher_b));
        cancel.cancel();
        distributed.shutdown();
        Ok(())
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn bus_batched_interoperates_with_legacy_and_honors_receive_only_mode() -> Result<()> {
        temp_env::async_with_vars(
            [
                ("DYN_EVENT_PLANE", Some("zmq")),
                ("DYN_ZMQ_BROKER_ENABLED", None::<&str>),
                ("DYN_ZMQ_BROKER_URL", None::<&str>),
            ],
            async {
                let runtime = dynamo_runtime::Runtime::from_current()?;
                let distributed = dynamo_runtime::DistributedRuntime::new(
                    runtime,
                    dynamo_runtime::distributed::DistributedConfig::process_local(),
                )
                .await?;
                let endpoint = distributed
                    .namespace(format!("seq-interop-{}", uuid::Uuid::new_v4()))?
                    .component("workers")?
                    .endpoint("generate");
                let cancel = CancellationToken::new();

                let (mut legacy_ch, legacy_ingress) =
                    host_replica_channels(&endpoint, 1, true, cancel.clone()).await?;
                legacy_ingress.start().await;
                let (mut bus_ch, bus_handle) =
                    host_replica_channels_via_bus(&endpoint, 2, true, cancel.clone()).await?;
                let (recv_only_ch, recv_only_handle) =
                    host_replica_channels_via_bus(&endpoint, 3, false, cancel.clone()).await?;
                assert!(recv_only_ch.outbound.is_none());

                let query = dynamo_runtime::discovery::DiscoveryQuery::EventChannels(
                    dynamo_runtime::discovery::EventChannelQuery::endpoint_topic(
                        endpoint.id(),
                        ACTIVE_SEQUENCES_SUBJECT,
                    ),
                );
                let registered = distributed.discovery().list(query).await?;
                assert_eq!(
                    registered.len(),
                    2,
                    "receive-only bus must not register a publisher in discovery"
                );

                let legacy_out = legacy_ch.outbound.as_ref().unwrap();
                let bus_out = bus_ch.outbound.as_ref().unwrap();

                tokio::time::timeout(std::time::Duration::from_secs(5), async {
                    loop {
                        let _ = legacy_out.try_send(add_event("from-legacy"));
                        if let Ok(Some(ev)) = tokio::time::timeout(
                            std::time::Duration::from_millis(25),
                            bus_ch.inbound_rx.recv(),
                        )
                        .await
                        {
                            if ev.request_id == "from-legacy" {
                                break;
                            }
                        }
                    }
                })
                .await
                .expect("bus_batched should decode batches from legacy host_replica_channels");

                tokio::time::timeout(std::time::Duration::from_secs(5), async {
                    loop {
                        let _ = bus_out.try_send(mark_event("from-bus"));
                        if let Ok(Some(ev)) = tokio::time::timeout(
                            std::time::Duration::from_millis(25),
                            legacy_ch.inbound_rx.recv(),
                        )
                        .await
                        {
                            if ev.request_id == "from-bus" {
                                break;
                            }
                        }
                    }
                })
                .await
                .expect("legacy host_replica_channels should decode batches from bus_batched");

                drop(recv_only_handle);
                drop(bus_handle);
                cancel.cancel();
                distributed.shutdown();
                Ok(())
            },
        )
        .await
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    #[ignore]
    async fn bench_active_sequence_scale() -> Result<()> {
        use std::time::{Duration, Instant as StdInstant};

        let arm = std::env::var("BENCH_ARM").unwrap_or_else(|_| "baseline".to_string());
        let use_bus = match arm.as_str() {
            "baseline" => false,
            "bus_batched" => true,
            other => anyhow::bail!("unknown BENCH_ARM={other}"),
        };

        let runtime = dynamo_runtime::Runtime::from_current()?;
        let distributed = dynamo_runtime::DistributedRuntime::new(
            runtime,
            dynamo_runtime::distributed::DistributedConfig::process_local(),
        )
        .await?;
        let endpoint = distributed
            .namespace(format!("seq-bench-{}", uuid::Uuid::new_v4()))?
            .component("workers")?
            .endpoint("generate");
        let cancel = CancellationToken::new();

        let mut bus_handles = Vec::new();
        let (ch_a, mut ch_b) = if use_bus {
            let (a, ha) = host_replica_channels_via_bus(&endpoint, 1, true, cancel.clone()).await?;
            let (b, hb) =
                host_replica_channels_via_bus(&endpoint, 2, false, cancel.clone()).await?;
            bus_handles.push(ha);
            bus_handles.push(hb);
            (a, b)
        } else {
            let (a, _ia) = host_replica_channels(&endpoint, 1, true, cancel.clone()).await?;
            let (b, ib) = host_replica_channels(&endpoint, 2, false, cancel.clone()).await?;
            ib.start().await;
            (a, b)
        };

        let out_a = ch_a.outbound.clone().unwrap();

        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let _ = out_a.try_send(free_event("warmup"));
                if let Ok(Some(ev)) =
                    tokio::time::timeout(Duration::from_millis(20), ch_b.inbound_rx.recv()).await
                {
                    if ev.request_id == "warmup" {
                        break;
                    }
                }
            }
        })
        .await
        .expect("zmq link warmed");
        tokio::time::sleep(Duration::from_millis(25)).await;
        while ch_b.inbound_rx.try_recv().is_ok() {}

        fn pct(sorted: &[u64], p: f64) -> u64 {
            let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
            sorted[idx.min(sorted.len() - 1)]
        }

        // Workload 1: Sparse 1-event E2E latency (300 sequential events).
        const E2E_N: usize = 300;
        let mut e2e_ns = Vec::with_capacity(E2E_N);
        for i in 0..E2E_N {
            let rid = format!("e2e-{i}");
            let t0 = StdInstant::now();
            out_a.try_send(add_event(&rid)).unwrap();
            loop {
                let ev = tokio::time::timeout(Duration::from_secs(2), ch_b.inbound_rx.recv())
                    .await
                    .expect("e2e timeout")
                    .expect("channel open");
                if ev.request_id == rid {
                    break;
                }
            }
            e2e_ns.push(t0.elapsed().as_nanos() as u64);
        }
        e2e_ns.sort_unstable();

        // Workload 2: 100k LLM request lifecycles = 300k events with EOF sentinel.
        const LIFE_REQS: usize = 100_000;
        const LIFE_EVENTS: usize = LIFE_REQS * 3;
        let blocks_32: Vec<u64> = (0..32u64).collect();
        let recv_task = tokio::spawn(async move {
            let mut count = 0usize;
            let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
            while let Ok(Some(ev)) = tokio::time::timeout_at(deadline, ch_b.inbound_rx.recv()).await
            {
                if ev.request_id == "eof-life" {
                    break;
                }
                if ev.request_id.starts_with("req-") {
                    count += 1;
                }
            }
            (count, ch_b)
        });

        let mut enq_ns = Vec::with_capacity(LIFE_REQS);
        let life_start = StdInstant::now();
        for i in 0..LIFE_REQS {
            let rid = format!("req-{i}");
            let worker = WorkerWithDpRank::new((i % 8) as u64, 0);
            let ev_add = ActiveSequenceEvent {
                request_id: rid.clone(),
                worker,
                data: ActiveSequenceEventData::AddRequest {
                    token_sequence: Some(blocks_32.clone()),
                    track_prefill_tokens: true,
                    expected_output_tokens: Some(128),
                    prefill_load_hint: None,
                },
                router_id: 1,
                origin: Default::default(),
            };
            let ev_mark = ActiveSequenceEvent {
                request_id: rid.clone(),
                worker,
                data: ActiveSequenceEventData::MarkPrefillCompleted,
                router_id: 1,
                origin: Default::default(),
            };
            let ev_free = ActiveSequenceEvent {
                request_id: rid,
                worker,
                data: ActiveSequenceEventData::Free,
                router_id: 1,
                origin: Default::default(),
            };
            while out_a.capacity() < 8 {
                tokio::task::yield_now().await;
            }
            let t0 = StdInstant::now();
            out_a.try_send(ev_add).unwrap();
            out_a.try_send(ev_mark).unwrap();
            out_a.try_send(ev_free).unwrap();
            enq_ns.push(t0.elapsed().as_nanos() as u64);
        }
        let enq_elapsed = life_start.elapsed();
        while out_a.capacity() < 2 {
            tokio::task::yield_now().await;
        }
        out_a.try_send(free_event("eof-life")).unwrap();
        let (life_recv, mut ch_b) = recv_task.await.unwrap();
        let life_elapsed = life_start.elapsed();
        enq_ns.sort_unstable();
        let enq_ev_s = (LIFE_EVENTS as f64) / enq_elapsed.as_secs_f64();
        let life_ev_s = (life_recv as f64) / life_elapsed.as_secs_f64();

        // Workload 3: Heavy KV block stream (50,000 AddRequests x 128 blocks = ~50 MB) with EOF.
        const HEAVY_N: usize = 50_000;
        let blocks_128: Vec<u64> = (0..128u64).collect();
        let recv_heavy = tokio::spawn(async move {
            let mut count = 0usize;
            let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
            while let Ok(Some(ev)) = tokio::time::timeout_at(deadline, ch_b.inbound_rx.recv()).await
            {
                if ev.request_id == "eof-heavy" {
                    break;
                }
                if ev.request_id.starts_with("hv-") {
                    count += 1;
                }
            }
            (count, ch_b)
        });
        let heavy_start = StdInstant::now();
        for i in 0..HEAVY_N {
            let ev = ActiveSequenceEvent {
                request_id: format!("hv-{i}"),
                worker: WorkerWithDpRank::new((i % 8) as u64, 0),
                data: ActiveSequenceEventData::AddRequest {
                    token_sequence: Some(blocks_128.clone()),
                    track_prefill_tokens: true,
                    expected_output_tokens: Some(256),
                    prefill_load_hint: None,
                },
                router_id: 1,
                origin: Default::default(),
            };
            while out_a.capacity() < 4 {
                tokio::task::yield_now().await;
            }
            out_a.try_send(ev).unwrap();
        }
        while out_a.capacity() < 2 {
            tokio::task::yield_now().await;
        }
        out_a.try_send(free_event("eof-heavy")).unwrap();
        let (heavy_recv, ch_b) = recv_heavy.await.unwrap();
        let heavy_elapsed = heavy_start.elapsed();
        let heavy_ev_s = (heavy_recv as f64) / heavy_elapsed.as_secs_f64();
        let heavy_mb_s =
            ((heavy_recv * 128 * 8) as f64 / (1024.0 * 1024.0)) / heavy_elapsed.as_secs_f64();

        // Tear down W1-W3 sockets & tasks completely before W4.
        drop(out_a);
        drop(ch_a);
        drop(ch_b);
        drop(bus_handles);
        cancel.cancel();

        // Workload 4: Symmetric 4-to-1 fan-in (exact 4 pure PUBs -> 1 receive-only SUB on both arms).
        let endpoint_fan = distributed
            .namespace(format!("seq-fanin-{}", uuid::Uuid::new_v4()))?
            .component("workers")?
            .endpoint("generate");
        let cancel_fan = CancellationToken::new();
        let mut fan_bus_handles = Vec::new();
        let mut fan_senders = Vec::new();
        let mut fan_rx = if use_bus {
            let (rx_ch, h) =
                host_replica_channels_via_bus(&endpoint_fan, 100, false, cancel_fan.clone())
                    .await?;
            fan_bus_handles.push(h);
            for rid in 1..=4u64 {
                let (p_ch, hp) =
                    host_replica_channels_via_bus(&endpoint_fan, rid, true, cancel_fan.clone())
                        .await?;
                fan_senders.push(p_ch.outbound.unwrap());
                fan_bus_handles.push(hp);
            }
            rx_ch.inbound_rx
        } else {
            let (rx_ch, ing) =
                host_replica_channels(&endpoint_fan, 100, false, cancel_fan.clone()).await?;
            ing.start().await;
            for rid in 1..=4u64 {
                let (p_ch, ing_p) =
                    host_replica_channels(&endpoint_fan, rid, true, cancel_fan.clone()).await?;
                ing_p.start().await;
                fan_senders.push(p_ch.outbound.unwrap());
            }
            rx_ch.inbound_rx
        };

        let mut seen = [false; 4];
        tokio::time::timeout(Duration::from_secs(5), async {
            while !seen.iter().all(|&s| s) {
                for (idx, tx) in fan_senders.iter().enumerate() {
                    if !seen[idx] {
                        let _ = tx.try_send(free_event(format!("fw-{idx}")));
                    }
                }
                if let Ok(Some(ev)) =
                    tokio::time::timeout(Duration::from_millis(20), fan_rx.recv()).await
                {
                    if let Some(rest) = ev.request_id.strip_prefix("fw-") {
                        if let Ok(idx) = rest.parse::<usize>() {
                            if idx < 4 {
                                seen[idx] = true;
                            }
                        }
                    }
                }
            }
        })
        .await
        .expect("4-to-1 fan-in warmed");
        tokio::time::sleep(Duration::from_millis(30)).await;
        while fan_rx.try_recv().is_ok() {}

        const FAN_PER_PUB: usize = 20_000;
        const FAN_TOTAL: usize = FAN_PER_PUB * 4;
        let fan_recv_task = tokio::spawn(async move {
            let mut count = 0usize;
            let mut eofs = 0usize;
            let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
            while eofs < 4 {
                match tokio::time::timeout_at(deadline, fan_rx.recv()).await {
                    Ok(Some(ev)) if ev.request_id.starts_with("eof-f") => eofs += 1,
                    Ok(Some(ev)) if ev.request_id.starts_with('f') => count += 1,
                    Ok(Some(_)) => {}
                    _ => break,
                }
            }
            count
        });

        let fan_start = StdInstant::now();
        let mut pub_tasks = Vec::new();
        for (idx, tx) in fan_senders.into_iter().enumerate() {
            pub_tasks.push(tokio::spawn(async move {
                let blocks: Vec<u64> = (0..16u64).collect();
                for i in 0..FAN_PER_PUB {
                    while tx.capacity() < 4 {
                        tokio::task::yield_now().await;
                    }
                    tx.try_send(ActiveSequenceEvent {
                        request_id: format!("f{idx}-{i}"),
                        worker: WorkerWithDpRank::new((i % 8) as u64, 0),
                        data: ActiveSequenceEventData::AddRequest {
                            token_sequence: Some(blocks.clone()),
                            track_prefill_tokens: true,
                            expected_output_tokens: Some(64),
                            prefill_load_hint: None,
                        },
                        router_id: (idx + 1) as u64,
                        origin: Default::default(),
                    })
                    .unwrap();
                }
                while tx.capacity() < 2 {
                    tokio::task::yield_now().await;
                }
                tx.try_send(free_event(format!("eof-f{idx}"))).unwrap();
            }));
        }
        for t in pub_tasks {
            t.await.unwrap();
        }
        let fan_recv = fan_recv_task.await.unwrap();
        let fan_elapsed = fan_start.elapsed();
        let fan_ev_s = (fan_recv as f64) / fan_elapsed.as_secs_f64();

        println!(
            "SEQ_BENCH arm={arm} e2e_p50_us={:.1} e2e_p95_us={:.1} e2e_p99_us={:.1} enq3_p50_ns={} enq3_p99_ns={} enq_ev_s={:.1} life_recv={}/{} life_ev_s={:.1} heavy_recv={}/{} heavy_ev_s={:.1} heavy_mb_s={:.1} fanin_recv={}/{} fanin_ev_s={:.1}",
            pct(&e2e_ns, 0.50) as f64 / 1_000.0,
            pct(&e2e_ns, 0.95) as f64 / 1_000.0,
            pct(&e2e_ns, 0.99) as f64 / 1_000.0,
            pct(&enq_ns, 0.50),
            pct(&enq_ns, 0.99),
            enq_ev_s,
            life_recv,
            LIFE_EVENTS,
            life_ev_s,
            heavy_recv,
            HEAVY_N,
            heavy_ev_s,
            heavy_mb_s,
            fan_recv,
            FAN_TOTAL,
            fan_ev_s,
        );

        drop(fan_bus_handles);
        cancel_fan.cancel();
        distributed.shutdown();
        Ok(())
    }
}
