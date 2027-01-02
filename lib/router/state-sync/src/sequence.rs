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

fn sequence_replica_sync_v2_enabled_from(value: Option<&std::ffi::OsStr>) -> bool {
    match value {
        None => false,
        Some(raw) => {
            let text = raw.to_string_lossy();
            match dynamo_runtime::config::parse_bool_opt(&text) {
                Some(enabled) => enabled,
                None => {
                    tracing::warn!(
                        env = dynamo_env_names::router::DYN_ENABLE_SEQUENCE_REPLICA_SYNC_V2,
                        value = %text,
                        "invalid active-sequence replica sync v2 flag; defaulting to legacy path"
                    );
                    false
                }
            }
        }
    }
}

fn sequence_replica_sync_v2_enabled() -> bool {
    sequence_replica_sync_v2_enabled_from(
        std::env::var_os(dynamo_env_names::router::DYN_ENABLE_SEQUENCE_REPLICA_SYNC_V2).as_deref(),
    )
}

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

    /// Publish a confirmed worker snapshot through the bounded event queue.
    pub fn report_prefill_progress(
        &self,
        worker: WorkerWithDpRank,
        snapshot: dynamo_slot_tracker::host::PrefillProgressSnapshot,
    ) -> anyhow::Result<()> {
        self.enqueue(ActiveSequenceEvent {
            request_id: String::new(),
            worker,
            data: dynamo_slot_tracker::host::ActiveSequenceEventData::PrefillProgress(snapshot),
            router_id: worker.worker_id,
            origin: dynamo_slot_tracker::host::ActiveSequenceEventOrigin::Worker,
        })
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

fn compatible_batches(events: Vec<ActiveSequenceEvent>) -> [Option<Vec<ActiveSequenceEvent>>; 2] {
    // A legacy reader rejects the whole message on an unknown enum variant.
    // Keep progress out of lifecycle batches, preserving lifecycle FIFO order.
    let is_progress = |event: &ActiveSequenceEvent| {
        matches!(
            event.data,
            dynamo_slot_tracker::host::ActiveSequenceEventData::PrefillProgress(_)
        )
    };
    if events.iter().any(is_progress) && events.iter().any(|event| !is_progress(event)) {
        let (progress, lifecycle): (Vec<_>, Vec<_>) = events.into_iter().partition(is_progress);
        [Some(lifecycle), Some(progress)]
    } else {
        [Some(events), None]
    }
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
        for batch in compatible_batches(events).into_iter().flatten() {
            publish_replica_batch(&publisher, batch).await;
        }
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
///
/// When `DYN_ENABLE_SEQUENCE_REPLICA_SYNC_V2` is truthy, routes through
/// [`host_replica_channels_via_bus`] (`EventPlaneSubjectBus` +
/// `BatchedStateSyncHandle`); otherwise uses the legacy implementation.
pub async fn host_replica_channels(
    endpoint: &Endpoint,
    router_id: u64,
    publishes_outbound: bool,
    cancellation_token: CancellationToken,
) -> Result<(dynamo_scheduler::host::HostReplicaChannels, ReplicaIngress)> {
    if sequence_replica_sync_v2_enabled() {
        let (channels, ingress) = host_replica_channels_via_bus(
            endpoint,
            router_id,
            publishes_outbound,
            cancellation_token.clone(),
        );
        return Ok((
            channels,
            ReplicaIngress {
                inner: ReplicaIngressInner::V2 {
                    ingress,
                    cancellation_token,
                },
            },
        ));
    }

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
        inner: ReplicaIngressInner::Legacy {
            endpoint: endpoint.clone(),
            inbound_tx: inbound_tx.clone(),
            local_publisher_id,
            cancellation_token,
        },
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

enum ReplicaIngressInner {
    Legacy {
        endpoint: Endpoint,
        inbound_tx: mpsc::Sender<ActiveSequenceEvent>,
        local_publisher_id: Option<u64>,
        cancellation_token: CancellationToken,
    },
    V2 {
        ingress: BusReplicaIngress,
        cancellation_token: CancellationToken,
    },
}

/// The inbound leg of [`host_replica_channels`]: peer replica events and
/// worker-origin completion marks feed `inbound_tx` from the direct-ZMQ
/// fan-in or the runtime subscriber, whichever the transport selects.
pub struct ReplicaIngress {
    inner: ReplicaIngressInner,
}

impl ReplicaIngress {
    pub async fn start(self) -> Result<()> {
        match self.inner {
            ReplicaIngressInner::Legacy {
                endpoint,
                inbound_tx,
                local_publisher_id,
                cancellation_token,
            } => {
                let transport_kind = endpoint.drt().default_event_transport_kind();
                let direct = direct_zmq::DirectZmqSequenceConfig::from_env();
                let ingress_result = if direct.should_use_direct(transport_kind) {
                    direct_zmq::start(
                        endpoint,
                        inbound_tx,
                        direct.rcvhwm,
                        local_publisher_id,
                        cancellation_token,
                    )
                    .await
                    .map(|_supervisor| ())
                } else {
                    RuntimeSequenceSubscriber::for_endpoint(&endpoint)
                        .await
                        .map(|subscriber| {
                            tokio::spawn(forward_replica_events(
                                subscriber,
                                inbound_tx,
                                cancellation_token,
                            ));
                        })
                };
                if let Err(error) = ingress_result {
                    tracing::warn!(
                        %error,
                        "active-sequence event ingress unavailable; continuing with response-side cleanup"
                    );
                }
                Ok(())
            }
            ReplicaIngressInner::V2 {
                ingress,
                cancellation_token,
            } => {
                if let Some(handle) = ingress.start().await? {
                    tokio::spawn(async move {
                        cancellation_token.cancelled().await;
                        drop(handle);
                    });
                }
                Ok(())
            }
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
    Singleton(
        dynamo_state_sync_core::BatchedStateSyncHandle<ActiveSequenceEvent, ActiveSequenceEvent>,
    ),
}

/// Guard owning the [`crate::replica_bus::EventPlaneSubjectBus`] and typed
/// handle started by [`BusReplicaIngress::start`].
struct BusReplicaHandle {
    bus: crate::replica_bus::EventPlaneSubjectBus,
    handle: BusReplicaKind,
}

impl BusReplicaHandle {
    fn shutdown_now(&self) {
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

/// Two-phase ingress starter for [`host_replica_channels_via_bus`], matching
/// [`ReplicaIngress::start`]: callers wire all downstream consumers before
/// starting transport delivery, and receive-only startup errors warn and
/// continue with response-side cleanup.
struct BusReplicaIngress {
    endpoint: Endpoint,
    publishes_outbound: bool,
    outbound_rx: Option<mpsc::Receiver<ActiveSequenceEvent>>,
    inbound_tx: mpsc::Sender<ActiveSequenceEvent>,
    cancellation_token: CancellationToken,
}

impl BusReplicaIngress {
    async fn start(self) -> Result<Option<BusReplicaHandle>> {
        let transport_kind = self.endpoint.drt().default_event_transport_kind();
        let direct = direct_zmq::DirectZmqSequenceConfig::from_env();
        let use_direct = direct.should_use_direct(transport_kind);

        let (metrics, fan_in_observer) = if use_direct {
            let m = crate::metrics::ActiveSequenceZmqIngressMetrics::from_component(
                self.endpoint.component(),
            );
            let obs_metrics = m.clone();
            let observer: crate::replica_bus::FanInObserverFn =
                std::sync::Arc::new(move |observation| match observation.event {
                    crate::direct_zmq_fan_in::FanInEvent::SourceStarted => {
                        obs_metrics.source_started()
                    }
                    crate::direct_zmq_fan_in::FanInEvent::SourceStopped => {
                        obs_metrics.source_stopped()
                    }
                    crate::direct_zmq_fan_in::FanInEvent::Disconnected
                    | crate::direct_zmq_fan_in::FanInEvent::DiscoveryReset => {}
                    crate::direct_zmq_fan_in::FanInEvent::Reconnect => {
                        obs_metrics.record_reconnect()
                    }
                    crate::direct_zmq_fan_in::FanInEvent::Replacement => {
                        obs_metrics.record_replacement()
                    }
                    crate::direct_zmq_fan_in::FanInEvent::EnvelopeDecodeError => {
                        obs_metrics.record_envelope_decode_error()
                    }
                    crate::direct_zmq_fan_in::FanInEvent::IdentityMismatch => {
                        obs_metrics.record_identity_error()
                    }
                    crate::direct_zmq_fan_in::FanInEvent::SequenceGap { missing } => {
                        obs_metrics.record_gap(missing)
                    }
                    crate::direct_zmq_fan_in::FanInEvent::OutOfOrder => {
                        obs_metrics.record_out_of_order()
                    }
                    crate::direct_zmq_fan_in::FanInEvent::ForcedAbort => {
                        obs_metrics.record_forced_abort()
                    }
                });
            (Some(m), Some(observer))
        } else {
            (None, None)
        };

        let bus_result = crate::replica_bus::EventPlaneSubjectBus::start_with_config(
            self.endpoint,
            ACTIVE_SEQUENCES_SUBJECT,
            crate::replica_bus::EventPlaneBusConfig {
                rcvhwm: direct.rcvhwm,
                outbound_capacity: dynamo_state_sync_core::DEFAULT_CHANNEL_CAPACITY,
                inbound_capacity: dynamo_state_sync_core::DEFAULT_CHANNEL_CAPACITY,
                publishes_outbound: self.publishes_outbound,
                direct_zmq_enabled: use_direct,
                cancel: Some(self.cancellation_token),
                fan_in_observer,
            },
        )
        .await;

        let bus = match bus_result {
            Ok(bus) => bus,
            Err(error) if !self.publishes_outbound => {
                tracing::warn!(
                    %error,
                    "active-sequence event ingress unavailable; continuing with response-side cleanup"
                );
                return Ok(None);
            }
            Err(error) => return Err(error),
        };

        let forward_tx = self.inbound_tx;
        let dropped_non_direct = std::sync::atomic::AtomicU64::new(0);
        let handle = match active_sequence_event_wire_format(transport_kind) {
            ActiveSequenceEventWireFormat::Batch => {
                let policy = dynamo_state_sync_core::BatchPolicy::new(
                    MAX_REPLICA_BATCH_EVENTS,
                    MAX_REPLICA_BATCH_DURATION,
                    REPLICA_EVENT_CHANNEL_CAPACITY,
                );
                let h = dynamo_state_sync_core::BatchedStateSyncHandle::<
                    ActiveSequenceEvent,
                    ActiveSequenceEventBatch,
                >::open_with_receiver(
                    &bus,
                    ACTIVE_SEQUENCES_SUBJECT,
                    policy,
                    self.outbound_rx,
                    |events, buf| {
                        dynamo_state_sync_core::encode_msgpack_into(
                            buf,
                            &ActiveSequenceEventBatchRef { events },
                        )
                    },
                    move |event| match event {
                        dynamo_state_sync_core::BatchedStateSyncEvent::Batch { batch, .. } => {
                            if batch.events.len() > MAX_REPLICA_BATCH_EVENTS {
                                if let Some(m) = &metrics {
                                    m.record_payload_decode_error();
                                }
                                return;
                            }
                            for item in batch.events {
                                if forward_tx.try_send(item).is_err() {
                                    if let Some(m) = &metrics {
                                        m.record_dropped_event();
                                    } else {
                                        let total = dropped_non_direct
                                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                                            + 1;
                                        if total.is_power_of_two() {
                                            tracing::warn!(
                                                dropped_total = total,
                                                "active-sequence inbound channel full; dropping event"
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        dynamo_state_sync_core::BatchedStateSyncEvent::DecodeError { .. } => {
                            if let Some(m) = &metrics {
                                m.record_payload_decode_error();
                            }
                        }
                        dynamo_state_sync_core::BatchedStateSyncEvent::SequenceGap { .. } => {}
                    },
                )?;
                BusReplicaKind::Batch(h)
            }
            ActiveSequenceEventWireFormat::Singleton => {
                let policy = dynamo_state_sync_core::BatchPolicy::new(
                    1,
                    std::time::Duration::ZERO,
                    REPLICA_EVENT_CHANNEL_CAPACITY,
                );
                let h = dynamo_state_sync_core::BatchedStateSyncHandle::<
                    ActiveSequenceEvent,
                    ActiveSequenceEvent,
                >::open_with_receiver(
                    &bus,
                    ACTIVE_SEQUENCES_SUBJECT,
                    policy,
                    self.outbound_rx,
                    |events, buf| dynamo_state_sync_core::encode_msgpack_into(buf, &events[0]),
                    move |event| {
                        if let dynamo_state_sync_core::BatchedStateSyncEvent::Batch {
                            batch, ..
                        } = event
                            && forward_tx.try_send(batch).is_err()
                        {
                            let total = dropped_non_direct
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                                + 1;
                            if total.is_power_of_two() {
                                tracing::warn!(
                                    dropped_total = total,
                                    "active-sequence inbound channel full; dropping event"
                                );
                            }
                        }
                    },
                )?;
                BusReplicaKind::Singleton(h)
            }
        };

        Ok(Some(BusReplicaHandle { bus, handle }))
    }
}

/// Active-sequence replica-sync channels over
/// [`crate::replica_bus::EventPlaneSubjectBus`] +
/// [`dynamo_state_sync_core::BatchedStateSyncHandle`], preserving exact N-2
/// wire formats (ZMQ batch vs NATS singleton), two-phase deferred ingress
/// startup, non-fatal receive-only startup, `DYN_ROUTER_ACTIVE_SEQUENCE_DIRECT_ZMQ`
/// rollback, and direct-ZMQ `ActiveSequenceZmqIngressMetrics`.
fn host_replica_channels_via_bus(
    endpoint: &Endpoint,
    router_id: u64,
    publishes_outbound: bool,
    cancellation_token: CancellationToken,
) -> (
    dynamo_scheduler::host::HostReplicaChannels,
    BusReplicaIngress,
) {
    let (outbound, outbound_rx) = if publishes_outbound {
        let (tx, rx) = mpsc::channel(REPLICA_EVENT_CHANNEL_CAPACITY);
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };
    let (inbound_tx, inbound_rx) = mpsc::channel(REPLICA_EVENT_CHANNEL_CAPACITY);
    let ingress = BusReplicaIngress {
        endpoint: endpoint.clone(),
        publishes_outbound,
        outbound_rx,
        inbound_tx: inbound_tx.clone(),
        cancellation_token,
    };
    (
        dynamo_scheduler::host::HostReplicaChannels {
            outbound,
            inbound_tx,
            inbound_rx,
            process_id: router_id,
            ingress_observer: None,
        },
        ingress,
    )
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

    #[test]
    fn mixed_progress_keeps_lifecycle_in_a_separate_ordered_batch() {
        let mut update = free_event("progress");
        update.data = ActiveSequenceEventData::PrefillProgress(
            dynamo_slot_tracker::host::PrefillProgressSnapshot {
                pid: 1,
                fd: 2,
                cookie: 0,
                version: 1,
                sampled_ns: 0,
                dp_rank: 0,
                attempts: vec![],
            },
        );
        let [lifecycle, progress] =
            compatible_batches(vec![add_event("one"), update, free_event("two")]);
        let ids = |batch: Option<Vec<ActiveSequenceEvent>>| {
            batch
                .unwrap()
                .into_iter()
                .map(|event| event.request_id)
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(lifecycle), ["one", "two"]);
        assert_eq!(ids(progress), ["progress"]);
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
                ActiveSequenceEventData::PrefillProgress(_) => "progress",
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
        ingress.start().await?;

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
        ingress.start().await?;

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
        ingress_a.start().await?;
        ingress_b.start().await?;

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
                legacy_ingress.start().await?;
                let (mut bus_ch, bus_ingress) =
                    host_replica_channels_via_bus(&endpoint, 2, true, cancel.clone());
                let bus_handle = bus_ingress.start().await?.expect("publishing bus started");
                let (mut recv_only_ch, recv_only_ingress) =
                    host_replica_channels_via_bus(&endpoint, 3, false, cancel.clone());
                let recv_only_handle = recv_only_ingress
                    .start()
                    .await?
                    .expect("receive-only bus started");
                assert!(recv_only_ch.outbound.is_none());

                let query = dynamo_runtime::discovery::DiscoveryQuery::EventChannels(
                    dynamo_runtime::discovery::EventChannelQuery::endpoint_topic(
                        endpoint.id(),
                        ACTIVE_SEQUENCES_SUBJECT,
                    ),
                );
                let registered = distributed.discovery().list(query.clone()).await?;
                assert_eq!(
                    registered.len(),
                    2,
                    "receive-only bus must not register a publisher in discovery"
                );

                let legacy_out = legacy_ch.outbound.as_ref().unwrap();
                let bus_out = bus_ch.outbound.as_ref().unwrap();

                tokio::time::timeout(std::time::Duration::from_secs(5), async {
                    let mut bus_saw_legacy = false;
                    let mut recv_only_saw_legacy = false;
                    while !bus_saw_legacy || !recv_only_saw_legacy {
                        let _ = legacy_out.try_send(add_event("from-legacy"));
                        if !bus_saw_legacy
                            && let Ok(Some(ev)) = tokio::time::timeout(
                                std::time::Duration::from_millis(25),
                                bus_ch.inbound_rx.recv(),
                            )
                            .await
                            && ev.request_id == "from-legacy"
                        {
                            bus_saw_legacy = true;
                        }
                        if !recv_only_saw_legacy
                            && let Ok(Some(ev)) = tokio::time::timeout(
                                std::time::Duration::from_millis(25),
                                recv_only_ch.inbound_rx.recv(),
                            )
                            .await
                            && ev.request_id == "from-legacy"
                        {
                            recv_only_saw_legacy = true;
                        }
                    }
                })
                .await
                .expect("publishing and receive-only buses should decode legacy batches");

                tokio::time::timeout(std::time::Duration::from_secs(5), async {
                    let mut legacy_saw_bus = false;
                    let mut recv_only_saw_bus = false;
                    while !legacy_saw_bus || !recv_only_saw_bus {
                        let _ = bus_out.try_send(mark_event("from-bus"));
                        if !legacy_saw_bus
                            && let Ok(Some(ev)) = tokio::time::timeout(
                                std::time::Duration::from_millis(25),
                                legacy_ch.inbound_rx.recv(),
                            )
                            .await
                            && ev.request_id == "from-bus"
                        {
                            legacy_saw_bus = true;
                        }
                        if !recv_only_saw_bus
                            && let Ok(Some(ev)) = tokio::time::timeout(
                                std::time::Duration::from_millis(25),
                                recv_only_ch.inbound_rx.recv(),
                            )
                            .await
                            && ev.request_id == "from-bus"
                        {
                            recv_only_saw_bus = true;
                        }
                    }
                })
                .await
                .expect("legacy and receive-only channels should decode bus batches");

                // Closing the outbound sender (EOF) must unregister only the publisher
                // while keeping inbound delivery alive on the retained BusReplicaHandle.
                drop(bus_ch.outbound.take());
                tokio::time::timeout(std::time::Duration::from_secs(5), async {
                    while distributed.discovery().list(query.clone()).await?.len() != 1 {
                        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                    }
                    Ok::<_, anyhow::Error>(())
                })
                .await
                .expect("closing outbound sender must release EventPublisher on EOF")?;

                tokio::time::timeout(std::time::Duration::from_secs(5), async {
                    loop {
                        let _ = legacy_out.try_send(add_event("after-eof"));
                        if let Ok(Some(ev)) = tokio::time::timeout(
                            std::time::Duration::from_millis(25),
                            bus_ch.inbound_rx.recv(),
                        )
                        .await
                            && ev.request_id == "after-eof"
                        {
                            break;
                        }
                    }
                })
                .await
                .expect(
                    "retained BusReplicaHandle should still receive peer events after outbound EOF",
                );

                drop(bus_handle);
                drop(recv_only_handle);
                cancel.cancel();
                distributed.shutdown();
                Ok(())
            },
        )
        .await
    }

    #[test]
    fn sequence_replica_sync_v2_flag_defaults_false_and_parses_truthy_values() {
        use std::ffi::OsStr;

        assert!(!sequence_replica_sync_v2_enabled_from(None));
        for falsy in ["0", "false", "FALSE", "no", "off", "invalid", ""] {
            assert!(
                !sequence_replica_sync_v2_enabled_from(Some(OsStr::new(falsy))),
                "expected `{falsy}` to select legacy path"
            );
        }
        for truthy in ["1", "true", "TRUE", "yes", "on"] {
            assert!(
                sequence_replica_sync_v2_enabled_from(Some(OsStr::new(truthy))),
                "expected `{truthy}` to select v2 path"
            );
        }
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn host_replica_channels_routes_through_v2_when_flag_enabled() -> Result<()> {
        temp_env::async_with_vars(
            [
                ("DYN_EVENT_PLANE", Some("zmq")),
                ("DYN_ZMQ_BROKER_ENABLED", None::<&str>),
                ("DYN_ZMQ_BROKER_URL", None::<&str>),
                (
                    dynamo_env_names::router::DYN_ENABLE_SEQUENCE_REPLICA_SYNC_V2,
                    Some("1"),
                ),
            ],
            async {
                let runtime = dynamo_runtime::Runtime::from_current()?;
                let distributed = dynamo_runtime::DistributedRuntime::new(
                    runtime,
                    dynamo_runtime::distributed::DistributedConfig::process_local(),
                )
                .await?;
                let endpoint = distributed
                    .namespace(format!("seq-v2-flag-{}", uuid::Uuid::new_v4()))?
                    .component("workers")?
                    .endpoint("generate");
                let cancel = CancellationToken::new();

                let (ch_a, ingress_a) =
                    host_replica_channels(&endpoint, 1, true, cancel.clone()).await?;
                let (mut ch_b, ingress_b) =
                    host_replica_channels(&endpoint, 2, false, cancel.clone()).await?;
                assert!(matches!(ingress_a.inner, ReplicaIngressInner::V2 { .. }));
                assert!(matches!(ingress_b.inner, ReplicaIngressInner::V2 { .. }));

                ingress_a.start().await?;
                ingress_b.start().await?;

                let out_a = ch_a.outbound.as_ref().unwrap();
                tokio::time::timeout(std::time::Duration::from_secs(5), async {
                    loop {
                        let _ = out_a.try_send(add_event("v2-flag-event"));
                        if let Ok(Some(ev)) = tokio::time::timeout(
                            std::time::Duration::from_millis(25),
                            ch_b.inbound_rx.recv(),
                        )
                        .await
                            && ev.request_id == "v2-flag-event"
                        {
                            break;
                        }
                    }
                })
                .await
                .expect("v2 path enabled via env flag should deliver events");

                let query = dynamo_runtime::discovery::DiscoveryQuery::EventChannels(
                    dynamo_runtime::discovery::EventChannelQuery::endpoint_topic(
                        endpoint.id(),
                        ACTIVE_SEQUENCES_SUBJECT,
                    ),
                );
                cancel.cancel();
                tokio::time::timeout(std::time::Duration::from_secs(5), async {
                    while !distributed
                        .discovery()
                        .list(query.clone())
                        .await?
                        .is_empty()
                    {
                        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                    }
                    Ok::<_, anyhow::Error>(())
                })
                .await
                .expect("cancelling token must tear down v2 handle and unregister publisher")?;

                distributed.shutdown();
                Ok(())
            },
        )
        .await
    }
}
