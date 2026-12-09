// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::borrow::Cow;
use std::sync::Arc;
#[cfg(any(test, feature = "testing"))]
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(any(test, feature = "testing"))]
use std::collections::{HashMap, VecDeque};

use bytes::Bytes;
#[cfg(any(test, feature = "testing"))]
use dashmap::{DashMap, mapref::entry::Entry};
use parking_lot::Mutex;
use serde::{Serialize, de::DeserializeOwned};
use thiserror::Error;
use tokio::sync::mpsc;

#[cfg(any(test, feature = "testing"))]
use super::hlc::generate_incarnation_id;

pub const DEFAULT_CHANNEL_CAPACITY: usize = 4_096;
pub(crate) const DEFAULT_MSGPACK_ENCODE_CAPACITY: usize = 128;
#[cfg(any(test, feature = "testing"))]
const MAX_RECORDED_OPS: usize = 4_096;

pub type SnapshotProvider = Arc<dyn Fn() -> Bytes + Send + Sync>;

pub(crate) fn encode_msgpack_named<T: Serialize>(
    value: &T,
) -> Result<Bytes, rmp_serde::encode::Error> {
    let mut buf = Vec::with_capacity(DEFAULT_MSGPACK_ENCODE_CAPACITY);
    rmp_serde::encode::write_named(&mut buf, value)?;
    Ok(Bytes::from(buf))
}

/// Capabilities advertised by a [`ReplicaBus`] backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BusCapabilities {
    /// Backend supports peer/store snapshot catch-up via [`ReplicaPublisher::request_snapshot`].
    pub supports_snapshots: bool,
    /// Backend consumes keyed `Upsert` / `Delete` metadata (e.g. Redis Hash).
    /// When `false`, callers may avoid allocating key buffers and emit [`ReplicaOp::Event`].
    pub supports_keys: bool,
}

/// Outbound operation published through a [`ReplicaBus`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplicaOp {
    Upsert {
        key: Vec<u8>,
        payload: Bytes,
        ttl_ms: Option<u64>,
    },
    Delete {
        key: Vec<u8>,
        payload: Bytes,
        ttl_ms: Option<u64>,
    },
    Event {
        payload: Bytes,
    },
}

impl ReplicaOp {
    pub fn payload(&self) -> &[u8] {
        match self {
            Self::Upsert { payload, .. }
            | Self::Delete { payload, .. }
            | Self::Event { payload } => payload.as_ref(),
        }
    }

    pub fn into_payload(self) -> Bytes {
        match self {
            Self::Upsert { payload, .. }
            | Self::Delete { payload, .. }
            | Self::Event { payload } => payload,
        }
    }

    pub fn key(&self) -> Option<&[u8]> {
        match self {
            Self::Upsert { key, .. } | Self::Delete { key, .. } => Some(key),
            Self::Event { .. } => None,
        }
    }

    pub fn ttl_ms(&self) -> Option<u64> {
        match self {
            Self::Upsert { ttl_ms, .. } | Self::Delete { ttl_ms, .. } => *ttl_ms,
            Self::Event { .. } => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvelopeKind {
    Delta,
    Snapshot,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplicaEnvelope {
    pub source_id: u64,
    pub kind: EnvelopeKind,
    pub payload: Bytes,
}

impl ReplicaEnvelope {
    pub fn decode_msgpack<T: DeserializeOwned>(&self) -> Result<T, rmp_serde::decode::Error> {
        rmp_serde::from_slice(&self.payload)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InboundItem {
    Message(ReplicaEnvelope),
    SequenceGap { source_id: u64, missing: u64 },
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ReplicaBusError {
    #[error("replica sync topic {0:?} is already registered")]
    DuplicateTopic(String),

    #[error("invalid replica sync topic: {0}")]
    InvalidTopic(String),

    #[error("unsupported replica sync channel configuration: {0}")]
    Unsupported(String),

    #[error("no active Tokio runtime available to spawn inbound state-sync task")]
    NoRuntime,

    #[error("replica sync bus is closed")]
    Closed,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ReplicaPublishError {
    #[error("replica sync channel is full")]
    Full,

    #[error("replica sync channel is closed")]
    Closed,

    #[error("operation is not supported by this replica bus backend")]
    Unsupported,
}

#[derive(Debug, Error)]
pub enum ReplicaMessageError {
    #[error("failed to encode replica message: {0}")]
    Encode(#[from] rmp_serde::encode::Error),

    #[error(transparent)]
    Publish(#[from] ReplicaPublishError),
}

#[derive(Clone)]
pub struct ChannelSpec {
    pub topic: Cow<'static, str>,
    pub outbound_capacity: usize,
    pub inbound_capacity: usize,
    pub filter_self: bool,
    pub snapshot_provider: Option<SnapshotProvider>,
}

impl ChannelSpec {
    pub fn new(topic: impl Into<Cow<'static, str>>) -> Self {
        Self {
            topic: topic.into(),
            outbound_capacity: DEFAULT_CHANNEL_CAPACITY,
            inbound_capacity: DEFAULT_CHANNEL_CAPACITY,
            filter_self: true,
            snapshot_provider: None,
        }
    }

    pub fn with_snapshot_provider(mut self, provider: SnapshotProvider) -> Self {
        self.snapshot_provider = Some(provider);
        self
    }

    pub fn with_capacities(mut self, outbound: usize, inbound: usize) -> Self {
        self.outbound_capacity = outbound.max(1);
        self.inbound_capacity = inbound.max(1);
        self
    }

    pub fn with_filter_self(mut self, filter_self: bool) -> Self {
        self.filter_self = filter_self;
        self
    }
}

/// Transport-independent SPI implemented by native Dynamo transports (EventPlane,
/// standalone ZMQ mesh), BYO stores (such as Redis), and in-memory test clusters.
///
/// Implementations must return a fresh incarnation [`Self::replica_id`] across
/// process or container restarts so HLC versions never collide.
/// [`Self::open_channel`] is synchronous so router stages and plugins can attach
/// during synchronous construction after the host binds its transport once.
pub trait ReplicaBus: Send + Sync {
    fn replica_id(&self) -> u64;

    fn capabilities(&self) -> BusCapabilities {
        BusCapabilities::default()
    }

    fn open_channel(&self, spec: ChannelSpec) -> Result<ReplicaChannel, ReplicaBusError>;
}

type PublishFn = Arc<dyn Fn(ReplicaOp) -> Result<(), ReplicaPublishError> + Send + Sync>;
type SnapshotRequestFn = Arc<dyn Fn() -> Result<(), ReplicaPublishError> + Send + Sync>;

struct RegistrationGuard {
    on_drop: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl RegistrationGuard {
    fn new(on_drop: impl FnOnce() + Send + 'static) -> Arc<Self> {
        Arc::new(Self {
            on_drop: Mutex::new(Some(Box::new(on_drop))),
        })
    }

    fn run_once(&self) {
        if let Some(on_drop) = self.on_drop.lock().take() {
            on_drop();
        }
    }
}

impl Drop for RegistrationGuard {
    fn drop(&mut self) {
        self.run_once();
    }
}

#[derive(Clone)]
pub struct ReplicaPublisher {
    replica_id: u64,
    topic: Cow<'static, str>,
    capabilities: BusCapabilities,
    publish: PublishFn,
    request_snapshot: SnapshotRequestFn,
    guard: Arc<RegistrationGuard>,
}

impl ReplicaPublisher {
    pub fn replica_id(&self) -> u64 {
        self.replica_id
    }

    pub fn topic(&self) -> &str {
        &self.topic
    }

    pub fn capabilities(&self) -> BusCapabilities {
        self.capabilities
    }

    pub fn try_publish_op(&self, op: ReplicaOp) -> Result<(), ReplicaPublishError> {
        (self.publish)(op)
    }

    pub fn try_publish(&self, payload: impl Into<Bytes>) -> Result<(), ReplicaPublishError> {
        self.try_publish_op(ReplicaOp::Event {
            payload: payload.into(),
        })
    }

    pub fn try_publish_msgpack<T: Serialize>(&self, value: &T) -> Result<(), ReplicaMessageError> {
        let payload = encode_msgpack_named(value)?;
        self.try_publish(payload)?;
        Ok(())
    }

    pub fn request_snapshot(&self) -> Result<(), ReplicaPublishError> {
        (self.request_snapshot)()
    }

    /// Explicitly tear down this channel registration immediately, even if other
    /// clones of `ReplicaPublisher` still exist.
    pub fn close(&self) {
        self.guard.run_once();
    }
}

pub struct ReplicaSubscriber {
    inbound_rx: mpsc::Receiver<InboundItem>,
    guard: Arc<RegistrationGuard>,
}

impl ReplicaSubscriber {
    pub async fn recv(&mut self) -> Option<InboundItem> {
        self.inbound_rx.recv().await
    }

    pub fn try_recv(&mut self) -> Result<InboundItem, mpsc::error::TryRecvError> {
        self.inbound_rx.try_recv()
    }

    pub fn close(&self) {
        self.guard.run_once();
    }
}

pub struct ReplicaChannel {
    publisher: ReplicaPublisher,
    subscriber: ReplicaSubscriber,
}

impl ReplicaChannel {
    pub fn new(
        replica_id: u64,
        topic: Cow<'static, str>,
        capabilities: BusCapabilities,
        publish: PublishFn,
        request_snapshot: SnapshotRequestFn,
        inbound_rx: mpsc::Receiver<InboundItem>,
        on_drop: impl FnOnce() + Send + 'static,
    ) -> Self {
        let guard = RegistrationGuard::new(on_drop);
        Self {
            publisher: ReplicaPublisher {
                replica_id,
                topic,
                capabilities,
                publish,
                request_snapshot,
                guard: Arc::clone(&guard),
            },
            subscriber: ReplicaSubscriber { inbound_rx, guard },
        }
    }

    pub fn replica_id(&self) -> u64 {
        self.publisher.replica_id()
    }

    pub fn topic(&self) -> &str {
        self.publisher.topic()
    }

    pub fn capabilities(&self) -> BusCapabilities {
        self.publisher.capabilities()
    }

    pub fn try_publish_op(&self, op: ReplicaOp) -> Result<(), ReplicaPublishError> {
        self.publisher.try_publish_op(op)
    }

    pub fn try_publish(&self, payload: impl Into<Bytes>) -> Result<(), ReplicaPublishError> {
        self.publisher.try_publish(payload)
    }

    pub fn request_snapshot(&self) -> Result<(), ReplicaPublishError> {
        self.publisher.request_snapshot()
    }

    pub async fn recv(&mut self) -> Option<InboundItem> {
        self.subscriber.recv().await
    }

    pub fn try_recv(&mut self) -> Result<InboundItem, mpsc::error::TryRecvError> {
        self.subscriber.try_recv()
    }

    pub fn into_parts(self) -> (ReplicaPublisher, ReplicaSubscriber) {
        (self.publisher, self.subscriber)
    }
}

#[cfg(any(test, feature = "testing"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryMode {
    Immediate,
    Manual,
}

#[cfg(any(test, feature = "testing"))]
#[derive(Clone, Debug)]
pub struct InFlightMessage {
    pub topic: String,
    pub target_replica_id: u64,
    pub envelope: ReplicaEnvelope,
}

#[cfg(any(test, feature = "testing"))]
struct RegisteredEndpoint {
    inbound_tx: mpsc::Sender<InboundItem>,
    filter_self: bool,
    snapshot_provider: Option<SnapshotProvider>,
}

#[cfg(any(test, feature = "testing"))]
struct ClusterState {
    mode: DeliveryMode,
    endpoints: DashMap<(String, u64), RegisteredEndpoint>,
    in_flight: Mutex<Vec<InFlightMessage>>,
    recorded_ops: Mutex<VecDeque<(String, u64, ReplicaOp)>>,
}

#[cfg(any(test, feature = "testing"))]
#[derive(Clone)]
pub struct InMemoryReplicaCluster {
    state: Arc<ClusterState>,
}

#[cfg(any(test, feature = "testing"))]
impl InMemoryReplicaCluster {
    pub fn new() -> Self {
        Self::with_mode(DeliveryMode::Immediate)
    }

    pub fn manual() -> Self {
        Self::with_mode(DeliveryMode::Manual)
    }

    pub fn with_mode(mode: DeliveryMode) -> Self {
        Self {
            state: Arc::new(ClusterState {
                mode,
                endpoints: DashMap::new(),
                in_flight: Mutex::new(Vec::new()),
                recorded_ops: Mutex::new(VecDeque::new()),
            }),
        }
    }

    pub fn new_replica(&self) -> Arc<InMemoryReplicaBus> {
        self.new_replica_with_id(generate_incarnation_id())
    }

    pub fn new_replica_with_id(&self, replica_id: u64) -> Arc<InMemoryReplicaBus> {
        Arc::new(InMemoryReplicaBus {
            replica_id,
            cluster: Arc::clone(&self.state),
        })
    }

    pub fn in_flight_len(&self) -> usize {
        self.state.in_flight.lock().len()
    }

    pub fn recorded_ops(&self) -> Vec<(String, u64, ReplicaOp)> {
        self.state.recorded_ops.lock().iter().cloned().collect()
    }

    pub fn deliver_index(&self, index: usize) -> bool {
        let msg = {
            let mut queue = self.state.in_flight.lock();
            if index >= queue.len() {
                return false;
            }
            queue.remove(index)
        };
        deliver_to_target(&self.state, &msg.topic, msg.target_replica_id, msg.envelope)
    }

    pub fn duplicate_index(&self, index: usize) -> bool {
        let mut queue = self.state.in_flight.lock();
        let Some(msg) = queue.get(index).cloned() else {
            return false;
        };
        queue.push(msg);
        true
    }

    pub fn drop_index(&self, index: usize) -> bool {
        let mut queue = self.state.in_flight.lock();
        if index >= queue.len() {
            return false;
        }
        queue.remove(index);
        true
    }

    pub fn deliver_all(&self) -> usize {
        let drained = {
            let mut queue = self.state.in_flight.lock();
            std::mem::take(&mut *queue)
        };
        let mut delivered = 0;
        for msg in drained {
            if deliver_to_target(&self.state, &msg.topic, msg.target_replica_id, msg.envelope) {
                delivered += 1;
            }
        }
        delivered
    }

    pub fn inject_gap(&self, topic: &str, target_replica_id: u64, source_id: u64, missing: u64) {
        if let Some(endpoint) = self
            .state
            .endpoints
            .get(&(topic.to_string(), target_replica_id))
        {
            let _ = endpoint
                .inbound_tx
                .try_send(InboundItem::SequenceGap { source_id, missing });
        }
    }

    pub fn enqueue_snapshot(&self, topic: &str, src_replica_id: u64, dst_replica_id: u64) -> bool {
        // Clone the provider and drop the DashMap shard guard before invoking it
        // so a provider that touches the cluster cannot deadlock.
        let provider = self
            .state
            .endpoints
            .get(&(topic.to_string(), src_replica_id))
            .and_then(|ep| ep.snapshot_provider.clone());
        let Some(provider) = provider else {
            return false;
        };
        let payload = provider();
        let envelope = ReplicaEnvelope {
            source_id: src_replica_id,
            kind: EnvelopeKind::Snapshot,
            payload,
        };
        match self.state.mode {
            DeliveryMode::Immediate => {
                deliver_to_target(&self.state, topic, dst_replica_id, envelope)
            }
            DeliveryMode::Manual => {
                self.state.in_flight.lock().push(InFlightMessage {
                    topic: topic.to_string(),
                    target_replica_id: dst_replica_id,
                    envelope,
                });
                true
            }
        }
    }

    pub fn registered_replicas(&self, topic: &str) -> Vec<u64> {
        let mut ids: Vec<u64> = self
            .state
            .endpoints
            .iter()
            .filter_map(|entry| (entry.key().0 == topic).then_some(entry.key().1))
            .collect();
        ids.sort_unstable();
        ids
    }
}

#[cfg(any(test, feature = "testing"))]
impl Default for InMemoryReplicaCluster {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(any(test, feature = "testing"))]
fn deliver_to_target(
    cluster: &ClusterState,
    topic: &str,
    target_replica_id: u64,
    envelope: ReplicaEnvelope,
) -> bool {
    let Some(endpoint) = cluster
        .endpoints
        .get(&(topic.to_string(), target_replica_id))
    else {
        return false;
    };
    if endpoint.filter_self && envelope.source_id == target_replica_id {
        return false;
    }
    endpoint
        .inbound_tx
        .try_send(InboundItem::Message(envelope))
        .is_ok()
}

#[cfg(any(test, feature = "testing"))]
pub struct InMemoryReplicaBus {
    replica_id: u64,
    cluster: Arc<ClusterState>,
}

#[cfg(any(test, feature = "testing"))]
impl ReplicaBus for InMemoryReplicaBus {
    fn replica_id(&self) -> u64 {
        self.replica_id
    }

    fn capabilities(&self) -> BusCapabilities {
        BusCapabilities {
            supports_snapshots: true,
            supports_keys: true,
        }
    }

    fn open_channel(&self, spec: ChannelSpec) -> Result<ReplicaChannel, ReplicaBusError> {
        let key = (spec.topic.to_string(), self.replica_id);
        let (inbound_tx, inbound_rx) = mpsc::channel(spec.inbound_capacity);
        match self.cluster.endpoints.entry(key.clone()) {
            Entry::Occupied(_) => {
                return Err(ReplicaBusError::DuplicateTopic(spec.topic.into_owned()));
            }
            Entry::Vacant(slot) => {
                slot.insert(RegisteredEndpoint {
                    inbound_tx,
                    filter_self: spec.filter_self,
                    snapshot_provider: spec.snapshot_provider,
                });
            }
        }

        let closed = Arc::new(AtomicBool::new(false));
        let topic_for_pub = spec.topic.to_string();
        let pub_cluster = Arc::clone(&self.cluster);
        let pub_closed = Arc::clone(&closed);
        let source_id = self.replica_id;
        let publish: PublishFn = Arc::new(move |op| {
            if pub_closed.load(Ordering::Acquire) {
                return Err(ReplicaPublishError::Closed);
            }
            {
                let mut ops = pub_cluster.recorded_ops.lock();
                if ops.len() >= MAX_RECORDED_OPS {
                    ops.pop_front();
                }
                ops.push_back((topic_for_pub.clone(), source_id, op.clone()));
            }
            let payload = op.into_payload();
            let targets: HashMap<u64, bool> = pub_cluster
                .endpoints
                .iter()
                .filter_map(|entry| {
                    let (entry_topic, replica_id) = entry.key();
                    (entry_topic == &topic_for_pub).then_some((*replica_id, entry.filter_self))
                })
                .collect();
            for (target_id, filter_self) in targets {
                if filter_self && target_id == source_id {
                    continue;
                }
                let envelope = ReplicaEnvelope {
                    source_id,
                    kind: EnvelopeKind::Delta,
                    payload: payload.clone(),
                };
                match pub_cluster.mode {
                    DeliveryMode::Immediate => {
                        deliver_to_target(&pub_cluster, &topic_for_pub, target_id, envelope);
                    }
                    DeliveryMode::Manual => {
                        pub_cluster.in_flight.lock().push(InFlightMessage {
                            topic: topic_for_pub.clone(),
                            target_replica_id: target_id,
                            envelope,
                        });
                    }
                }
            }
            Ok(())
        });

        let topic_for_snap = spec.topic.to_string();
        let snap_cluster = Arc::clone(&self.cluster);
        let snap_closed = Arc::clone(&closed);
        let requester_id = self.replica_id;
        let request_snapshot: SnapshotRequestFn = Arc::new(move || {
            if snap_closed.load(Ordering::Acquire) {
                return Err(ReplicaPublishError::Closed);
            }
            // Clone the provider before dropping the DashMap guard to prevent deadlocks.
            let peer_provider = snap_cluster.endpoints.iter().find_map(|entry| {
                let (entry_topic, peer_id) = entry.key();
                if entry_topic != &topic_for_snap || *peer_id == requester_id {
                    return None;
                }
                let provider = entry.snapshot_provider.clone()?;
                Some((*peer_id, provider))
            });
            let Some((peer_id, provider)) = peer_provider else {
                return Ok(());
            };
            let payload = provider();
            let envelope = ReplicaEnvelope {
                source_id: peer_id,
                kind: EnvelopeKind::Snapshot,
                payload,
            };
            match snap_cluster.mode {
                DeliveryMode::Immediate => {
                    deliver_to_target(&snap_cluster, &topic_for_snap, requester_id, envelope);
                }
                DeliveryMode::Manual => {
                    snap_cluster.in_flight.lock().push(InFlightMessage {
                        topic: topic_for_snap.clone(),
                        target_replica_id: requester_id,
                        envelope,
                    });
                }
            }
            Ok(())
        });

        let drop_cluster = Arc::clone(&self.cluster);
        let drop_key = key;
        let drop_closed = closed;
        Ok(ReplicaChannel::new(
            self.replica_id,
            spec.topic,
            self.capabilities(),
            publish,
            request_snapshot,
            inbound_rx,
            move || {
                drop_closed.store(true, Ordering::Release);
                drop_cluster.endpoints.remove(&drop_key);
            },
        ))
    }
}
