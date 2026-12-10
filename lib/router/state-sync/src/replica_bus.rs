// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Event-plane [`ReplicaBus`] adapter backed by Dynamo's `EventPublisher` and
//! `start_direct_zmq_fan_in` / `EventSubscriber`.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{Context, Result, ensure};
use arc_swap::ArcSwapOption;
use dynamo_runtime::{
    component::Endpoint,
    discovery::EventTransportKind,
    traits::DistributedRuntimeProvider,
    transports::event_plane::{
        EventPublisher, EventSubscriber, ValidatedEnvelope, uses_direct_zmq,
    },
};
use dynamo_state_sync_core::{
    Bytes, DEFAULT_CHANNEL_CAPACITY, InboundHandler, InboundItem, ReplicaBus, ReplicaBusError,
    ReplicaChannel, ReplicaEnvelope, ReplicaMessageError, ReplicaPublishError, ReplicaPublisher,
    ReplicaSubscriber,
};
use parking_lot::Mutex;
use tokio::sync::{Semaphore, mpsc, mpsc::error::TrySendError};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::direct_zmq_fan_in::{
    ContinuityMode, FanInEvent, FanInObservation, start_direct_zmq_fan_in,
};

enum PreOpenState {
    Pending(VecDeque<InboundItem>),
    Attaching(VecDeque<InboundItem>),
    Attached,
    Closed,
}

struct InlineDispatch {
    closed: AtomicBool,
    attached: ArcSwapOption<InboundHandler>,
    state: Mutex<PreOpenState>,
    max_pre_open: usize,
    dropped_inbound: Arc<AtomicU64>,
    subject: &'static str,
}

impl InlineDispatch {
    fn new(subject: &'static str, max_pre_open: usize) -> Self {
        Self {
            closed: AtomicBool::new(false),
            attached: ArcSwapOption::empty(),
            state: Mutex::new(PreOpenState::Pending(VecDeque::new())),
            max_pre_open,
            dropped_inbound: Arc::new(AtomicU64::new(0)),
            subject,
        }
    }

    fn dispatch(&self, item: InboundItem) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        if let Some(handler) = self.attached.load().as_deref() {
            handler(item);
            return;
        }
        let mut guard = self.state.lock();
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        if let Some(handler) = self.attached.load().as_deref() {
            let handler = Arc::clone(handler);
            drop(guard);
            handler(item);
            return;
        }
        match &mut *guard {
            PreOpenState::Pending(buf) | PreOpenState::Attaching(buf) => {
                if buf.len() < self.max_pre_open {
                    buf.push_back(item);
                } else {
                    record_inbound_drop(&self.dropped_inbound, self.subject, "pre_open");
                }
            }
            PreOpenState::Attached | PreOpenState::Closed => {}
        }
    }

    fn attach(&self, topic: &str, handler: InboundHandler) -> Result<(), ReplicaBusError> {
        let mut drained = {
            let mut guard = self.state.lock();
            if self.closed.load(Ordering::Acquire) {
                return Err(ReplicaBusError::Closed);
            }
            match &mut *guard {
                PreOpenState::Closed => return Err(ReplicaBusError::Closed),
                PreOpenState::Attaching(_) | PreOpenState::Attached => {
                    return Err(ReplicaBusError::DuplicateTopic(topic.to_string()));
                }
                PreOpenState::Pending(buf) => {
                    if buf.is_empty() {
                        self.attached.store(Some(Arc::new(handler)));
                        *guard = PreOpenState::Attached;
                        return Ok(());
                    }
                    let items = std::mem::take(buf);
                    *guard = PreOpenState::Attaching(VecDeque::new());
                    items
                }
            }
        };

        loop {
            for item in drained {
                if self.closed.load(Ordering::Acquire) {
                    return Err(ReplicaBusError::Closed);
                }
                handler(item);
            }
            let mut guard = self.state.lock();
            if self.closed.load(Ordering::Acquire) {
                return Err(ReplicaBusError::Closed);
            }
            match &mut *guard {
                PreOpenState::Closed => return Err(ReplicaBusError::Closed),
                PreOpenState::Attaching(buf) => {
                    if buf.is_empty() {
                        self.attached.store(Some(Arc::new(handler)));
                        *guard = PreOpenState::Attached;
                        return Ok(());
                    }
                    drained = std::mem::take(buf);
                }
                PreOpenState::Pending(_) | PreOpenState::Attached => {
                    unreachable!("attaching state is owned exclusively by this call")
                }
            }
        }
    }

    fn close(&self) {
        let mut guard = self.state.lock();
        self.closed.store(true, Ordering::Release);
        *guard = PreOpenState::Closed;
        drop(guard);
        self.attached.store(None);
    }

    fn dropped_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.dropped_inbound)
    }

    fn dropped_count(&self) -> u64 {
        self.dropped_inbound.load(Ordering::Relaxed)
    }
}

struct BusTasks {
    cancel: CancellationToken,
    closed: AtomicBool,
    inbound: Arc<InlineDispatch>,
    publisher_task: Mutex<Option<JoinHandle<()>>>,
    subscriber_task: Mutex<Option<JoinHandle<()>>>,
}

impl BusTasks {
    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn shutdown_now(&self) {
        self.closed.store(true, Ordering::Release);
        self.inbound.close();
        self.cancel.cancel();
        if let Some(task) = self.publisher_task.lock().take() {
            task.abort();
        }
        drop(self.subscriber_task.lock().take());
    }
}

impl Drop for BusTasks {
    fn drop(&mut self) {
        self.shutdown_now();
    }
}

fn validate_capacity(name: &str, capacity: usize) -> Result<usize> {
    let clamped = capacity.max(1);
    ensure!(
        clamped <= Semaphore::MAX_PERMITS,
        "{name} ({capacity}) exceeds Tokio mpsc max capacity ({})",
        Semaphore::MAX_PERMITS
    );
    Ok(clamped)
}

fn record_inbound_drop(counter: &AtomicU64, subject: &'static str, kind: &'static str) {
    let total = counter.fetch_add(1, Ordering::Relaxed) + 1;
    if total.is_power_of_two() {
        tracing::warn!(
            subject,
            kind,
            dropped_total = total,
            "inbound replica channel full; dropping best-effort event"
        );
    }
}

/// Single-subject [`ReplicaBus`] over Dynamo's event plane.
///
/// Outbound publication is bounded and best-effort/lossy under backpressure,
/// reserving queue capacity before encoding so full or closed queues do no
/// serialization work. Inbound delivery via [`ReplicaBus::open_inline`] runs
/// directly on the transport reader task with no intermediate `mpsc` hop; the
/// pull-based [`ReplicaBus::open_channel`] wrapper uses a bounded lossy queue.
///
/// The bus starts its `EventPublisher` and inbound subscriber asynchronously in
/// [`Self::start`] so subsequent [`ReplicaBus::open_channel`] /
/// [`ReplicaBus::open_inline`] calls remain synchronous. `replica_id()` returns
/// the `EventPublisher`'s fresh per-incarnation `publisher_id`, matching
/// `source_id` on received frames.
pub struct EventPlaneSubjectBus {
    replica_id: u64,
    subject: &'static str,
    inbound_capacity: usize,
    outbound_tx: mpsc::Sender<Bytes>,
    inbound: Arc<InlineDispatch>,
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
        ensure!(rcvhwm > 0, "rcvhwm must be positive, got {rcvhwm}");
        let outbound_capacity = validate_capacity("outbound_capacity", outbound_capacity)?;
        let inbound_capacity = validate_capacity("inbound_capacity", inbound_capacity)?;

        let transport_kind = endpoint.drt().default_event_transport_kind();
        let publisher =
            EventPublisher::for_endpoint_with_transport(&endpoint, subject, transport_kind)
                .await
                .with_context(|| format!("create event publisher for subject `{subject}`"))?;
        let publisher_id = publisher.publisher_id();

        let inbound = Arc::new(InlineDispatch::new(subject, inbound_capacity));
        let cancel = endpoint.drt().primary_token().child_token();

        let subscriber_task =
            if should_use_direct_sync(transport_kind, uses_direct_zmq(transport_kind)) {
                let handler_inbound = Arc::clone(&inbound);
                let handler = move |envelope: ValidatedEnvelope| {
                    handler_inbound.dispatch(InboundItem::Message(ReplicaEnvelope {
                        source_id: envelope.publisher_id,
                        payload: envelope.payload,
                    }));
                    Ok(())
                };
                let gap_inbound = Arc::clone(&inbound);
                let observer = move |observation: FanInObservation| match observation.event {
                    FanInEvent::SequenceGap { missing } => {
                        gap_inbound.dispatch(InboundItem::SequenceGap {
                            source_id: observation.publisher_id,
                            missing,
                        });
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
                let mut subscriber = EventSubscriber::for_endpoint_with_transport(
                    &endpoint,
                    subject,
                    transport_kind,
                )
                .await
                .with_context(|| format!("create event subscriber for subject `{subject}`"))?;
                let subscriber_cancel = cancel.clone();
                let sub_inbound = Arc::clone(&inbound);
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
                                sub_inbound.dispatch(InboundItem::Message(ReplicaEnvelope {
                                    source_id: envelope.publisher_id,
                                    payload: envelope.payload,
                                }));
                            }
                            Err(error) => {
                                tracing::trace!(
                                    %error,
                                    subject,
                                    "ignoring malformed replica event frame"
                                );
                            }
                        }
                    }
                })
            };

        let (outbound_tx, mut outbound_rx) = mpsc::channel::<Bytes>(outbound_capacity);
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
                if let Err(error) = publisher.publish_bytes_ref(payload.as_ref()).await {
                    tracing::trace!(
                        %error,
                        subject,
                        "failed to publish best-effort replica event"
                    );
                }
            }
        });

        let tasks = Arc::new(BusTasks {
            cancel,
            closed: AtomicBool::new(false),
            inbound: Arc::clone(&inbound),
            publisher_task: Mutex::new(Some(publisher_task)),
            subscriber_task: Mutex::new(Some(subscriber_task)),
        });

        Ok(Self {
            replica_id: publisher_id,
            subject,
            inbound_capacity,
            outbound_tx,
            inbound,
            tasks,
        })
    }

    pub async fn start_default(
        endpoint: Endpoint,
        subject: &'static str,
        rcvhwm: i32,
    ) -> Result<Self> {
        Self::start(
            endpoint,
            subject,
            rcvhwm,
            DEFAULT_CHANNEL_CAPACITY,
            DEFAULT_CHANNEL_CAPACITY,
        )
        .await
    }

    pub fn dropped_inbound_count(&self) -> u64 {
        self.inbound.dropped_count()
    }

    /// Aborts the publisher task immediately so `EventPublisher` unregisters
    /// from discovery without waiting for a graceful drain, and cancels the
    /// subscriber task so direct-ZMQ fan-in can run its shutdown cleanup.
    pub fn shutdown_now(&self) {
        self.tasks.shutdown_now();
    }

    fn make_publisher(&self) -> ReplicaPublisher {
        let outbound_tx = self.outbound_tx.clone();
        let publish_tasks = Arc::clone(&self.tasks);
        ReplicaPublisher::new_with_reserve(self.replica_id, move |encode| {
            if publish_tasks.is_closed() {
                return Err(ReplicaMessageError::Publish(ReplicaPublishError::Closed));
            }
            let permit = outbound_tx.try_reserve().map_err(|err| match err {
                TrySendError::Full(()) => ReplicaMessageError::Publish(ReplicaPublishError::Full),
                TrySendError::Closed(()) => {
                    ReplicaMessageError::Publish(ReplicaPublishError::Closed)
                }
            })?;
            let payload = encode()?;
            permit.send(payload);
            Ok(())
        })
    }
}

impl ReplicaBus for EventPlaneSubjectBus {
    fn replica_id(&self) -> u64 {
        self.replica_id
    }

    fn open_inline(
        &self,
        topic: &str,
        on_item: InboundHandler,
    ) -> Result<Option<ReplicaPublisher>, ReplicaBusError> {
        if topic != self.subject {
            return Err(ReplicaBusError::UnsupportedTopic(topic.to_string()));
        }
        self.inbound.attach(topic, on_item)?;

        let close_tasks = Arc::clone(&self.tasks);
        let publisher = self.make_publisher().with_close(move || {
            close_tasks.shutdown_now();
        });
        Ok(Some(publisher))
    }

    fn open_channel(&self, topic: &str) -> Result<ReplicaChannel, ReplicaBusError> {
        if topic != self.subject {
            return Err(ReplicaBusError::UnsupportedTopic(topic.to_string()));
        }

        let (tx, rx) = mpsc::channel(self.inbound_capacity);
        let drop_counter = self.inbound.dropped_counter();
        let subject = self.subject;
        let handler: InboundHandler = Arc::new(move |item| match tx.try_send(item) {
            Ok(()) | Err(TrySendError::Closed(_)) => {}
            Err(TrySendError::Full(_)) => {
                record_inbound_drop(&drop_counter, subject, "pull_channel");
            }
        });
        self.inbound.attach(topic, handler)?;

        let close_tasks = Arc::clone(&self.tasks);
        Ok(
            ReplicaChannel::new(self.make_publisher(), ReplicaSubscriber::new(rx)).with_close(
                move || {
                    close_tasks.shutdown_now();
                },
            ),
        )
    }
}

fn should_use_direct_sync(transport_kind: EventTransportKind, uses_direct: bool) -> bool {
    matches!(transport_kind, EventTransportKind::Zmq) && uses_direct
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    use dynamo_runtime::discovery::{DiscoveryQuery, EventChannelQuery};
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
    use serde::Serialize;
    use serial_test::serial;

    use super::*;

    const TEST_SUBJECT: &str = "replica_bus_test_events";

    #[test]
    fn direct_sync_is_selected_only_for_unbrokered_zmq() {
        assert!(should_use_direct_sync(EventTransportKind::Zmq, true));
        assert!(!should_use_direct_sync(EventTransportKind::Zmq, false));
        assert!(!should_use_direct_sync(EventTransportKind::Nats, true));
        assert!(!should_use_direct_sync(EventTransportKind::Nats, false));
    }

    #[tokio::test]
    #[serial]
    async fn subject_bus_validates_inputs_mints_fresh_ids_and_skips_encode_after_close() {
        struct CountingSerialize<'a>(&'a AtomicUsize);
        impl Serialize for CountingSerialize<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                self.0.fetch_add(1, Ordering::Relaxed);
                serializer.serialize_u64(1)
            }
        }

        temp_env::async_with_vars(
            [
                ("DYN_EVENT_PLANE", Some("zmq")),
                ("DYN_ZMQ_BROKER_ENABLED", None::<&str>),
                ("DYN_ZMQ_BROKER_URL", None::<&str>),
            ],
            async {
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

                assert!(
                    EventPlaneSubjectBus::start_default(endpoint.clone(), TEST_SUBJECT, 0)
                        .await
                        .is_err()
                );
                assert!(
                    EventPlaneSubjectBus::start(endpoint.clone(), TEST_SUBJECT, 16, usize::MAX, 16)
                        .await
                        .is_err()
                );

                let bus_a = EventPlaneSubjectBus::start_default(endpoint.clone(), TEST_SUBJECT, 16)
                    .await
                    .unwrap();
                let bus_b = EventPlaneSubjectBus::start_default(endpoint.clone(), TEST_SUBJECT, 16)
                    .await
                    .unwrap();
                assert_ne!(bus_a.replica_id(), bus_b.replica_id());

                assert!(matches!(
                    bus_a.open_channel("wrong_topic"),
                    Err(ReplicaBusError::UnsupportedTopic(_))
                ));

                let mut channel = bus_a.open_channel(TEST_SUBJECT).unwrap();
                let cloned_pub = channel.publisher.clone();
                assert!(matches!(
                    bus_a.open_channel(TEST_SUBJECT),
                    Err(ReplicaBusError::DuplicateTopic(_))
                ));

                channel.publisher.close();
                assert_eq!(
                    tokio::time::timeout(Duration::from_secs(1), channel.subscriber.recv())
                        .await
                        .expect("subscriber recv must terminate immediately after close"),
                    None
                );
                let encodes = AtomicUsize::new(0);
                assert!(matches!(
                    cloned_pub.try_publish_msgpack(&CountingSerialize(&encodes)),
                    Err(ReplicaMessageError::Publish(ReplicaPublishError::Closed))
                ));
                assert_eq!(encodes.load(Ordering::Relaxed), 0);
                assert!(matches!(
                    bus_a.open_channel(TEST_SUBJECT),
                    Err(ReplicaBusError::Closed)
                ));

                bus_b.shutdown_now();
                assert!(matches!(
                    bus_b.open_channel(TEST_SUBJECT),
                    Err(ReplicaBusError::Closed)
                ));
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn two_subject_buses_round_trip_frames_and_filter_self() {
        temp_env::async_with_vars(
            [
                ("DYN_EVENT_PLANE", Some("zmq")),
                ("DYN_ZMQ_BROKER_ENABLED", None::<&str>),
                ("DYN_ZMQ_BROKER_URL", None::<&str>),
            ],
            async {
                let runtime = Runtime::from_current().unwrap();
                let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
                    .await
                    .unwrap();
                let endpoint = drt
                    .namespace(format!("replica-bus-rt-{}", uuid::Uuid::new_v4()))
                    .unwrap()
                    .component("workers")
                    .unwrap()
                    .endpoint("generate");

                let bus_a = EventPlaneSubjectBus::start_default(endpoint.clone(), TEST_SUBJECT, 64)
                    .await
                    .unwrap();
                let bus_b = EventPlaneSubjectBus::start_default(endpoint.clone(), TEST_SUBJECT, 64)
                    .await
                    .unwrap();

                let query = DiscoveryQuery::EventChannels(EventChannelQuery::endpoint_topic(
                    endpoint.id(),
                    TEST_SUBJECT,
                ));
                tokio::time::timeout(Duration::from_secs(5), async {
                    while drt.discovery().list(query.clone()).await.unwrap().len() < 2 {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                })
                .await
                .expect("both publishers should register in discovery");

                let (pub_a, mut sub_a) = bus_a.open_channel(TEST_SUBJECT).unwrap().split();
                let (_pub_b, mut sub_b) = bus_b.open_channel(TEST_SUBJECT).unwrap().split();

                // Direct-ZMQ PUB/SUB connect is asynchronous; retry until subscriber B
                // receives a frame from publisher A.
                let received = tokio::time::timeout(Duration::from_secs(5), async {
                    loop {
                        pub_a.try_publish(Bytes::from_static(b"hello")).unwrap();
                        if let Ok(Some(InboundItem::Message(env))) =
                            tokio::time::timeout(Duration::from_millis(25), sub_b.recv()).await
                        {
                            break env;
                        }
                    }
                })
                .await
                .expect("bus B should receive frame published by bus A");

                assert_eq!(received.source_id, bus_a.replica_id());
                assert_eq!(received.payload, Bytes::from_static(b"hello"));

                assert!(
                    tokio::time::timeout(Duration::from_millis(100), sub_a.recv())
                        .await
                        .is_err()
                );

                bus_a.shutdown_now();
                bus_b.shutdown_now();
            },
        )
        .await;
    }
}
