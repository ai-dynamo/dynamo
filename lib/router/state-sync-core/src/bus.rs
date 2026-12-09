// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
#[cfg(any(test, feature = "testing"))]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use bytes::Bytes;
#[cfg(any(test, feature = "testing"))]
use dashmap::{DashMap, mapref::entry::Entry};
use parking_lot::Mutex;
use serde::{Serialize, de::DeserializeOwned};
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub const DEFAULT_CHANNEL_CAPACITY: usize = 4_096;
pub(crate) const DEFAULT_MSGPACK_ENCODE_CAPACITY: usize = 128;

pub type InboundHandler = Arc<dyn Fn(InboundItem) + Send + Sync>;

pub fn encode_msgpack_into<T: Serialize>(
    buf: &mut Vec<u8>,
    value: &T,
) -> Result<(), rmp_serde::encode::Error> {
    rmp_serde::encode::write_named(buf, value)
}

pub(crate) fn encode_msgpack_named<T: Serialize>(
    value: &T,
) -> Result<Bytes, rmp_serde::encode::Error> {
    encode_msgpack_named_with_capacity(value, DEFAULT_MSGPACK_ENCODE_CAPACITY)
}

pub(crate) fn encode_msgpack_named_with_capacity<T: Serialize>(
    value: &T,
    capacity: usize,
) -> Result<Bytes, rmp_serde::encode::Error> {
    let mut buf = Vec::with_capacity(capacity);
    rmp_serde::encode::write_named(&mut buf, value)?;
    Ok(Bytes::from(buf))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplicaEnvelope {
    pub source_id: u64,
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

#[derive(Debug, Error)]
pub enum ReplicaPublishError {
    #[error("replica outbound channel is full")]
    Full,
    #[error("replica channel is closed")]
    Closed,
}

#[derive(Debug, Error)]
pub enum ReplicaMessageError {
    #[error("failed to encode replica message: {0}")]
    Encode(#[from] rmp_serde::encode::Error),
    #[error(transparent)]
    Publish(#[from] ReplicaPublishError),
}

#[derive(Debug, Error)]
pub enum ReplicaBusError {
    #[error("replica topic `{0}` is already open on this bus")]
    DuplicateTopic(String),
    #[error("replica topic `{0}` is not supported by this bus")]
    UnsupportedTopic(String),
    #[error("replica bus is closed")]
    Closed,
    #[error(
        "StateSyncHandle::open requires an active Tokio runtime; use open_with_driver otherwise"
    )]
    NoRuntime,
}

type PublishWithFn = dyn Fn(
        &mut dyn FnMut() -> Result<Bytes, rmp_serde::encode::Error>,
    ) -> Result<(), ReplicaMessageError>
    + Send
    + Sync;

struct RegistrationGuard {
    on_close: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl RegistrationGuard {
    fn new(on_close: impl FnOnce() + Send + 'static) -> Arc<Self> {
        Arc::new(Self {
            on_close: Mutex::new(Some(Box::new(on_close))),
        })
    }

    fn close(&self) {
        if let Some(on_close) = self.on_close.lock().take() {
            on_close();
        }
    }
}

impl Drop for RegistrationGuard {
    fn drop(&mut self) {
        self.close();
    }
}

#[derive(Clone)]
pub struct ReplicaPublisher {
    replica_id: u64,
    publish_with: Arc<PublishWithFn>,
    guard: Option<Arc<RegistrationGuard>>,
}

impl ReplicaPublisher {
    pub fn new<F>(replica_id: u64, publish: F) -> Self
    where
        F: Fn(Bytes) -> Result<(), ReplicaPublishError> + Send + Sync + 'static,
    {
        Self::new_with_reserve(replica_id, move |encode| {
            let payload = encode()?;
            publish(payload)?;
            Ok(())
        })
    }

    /// Creates a publisher that can reserve outbound capacity before invoking
    /// `encode`, avoiding serialization and allocation when the queue is full
    /// or closed.
    pub fn new_with_reserve<F>(replica_id: u64, publish_with: F) -> Self
    where
        F: Fn(
                &mut dyn FnMut() -> Result<Bytes, rmp_serde::encode::Error>,
            ) -> Result<(), ReplicaMessageError>
            + Send
            + Sync
            + 'static,
    {
        Self {
            replica_id,
            publish_with: Arc::new(publish_with),
            guard: None,
        }
    }

    pub fn with_close<C>(mut self, close: C) -> Self
    where
        C: FnOnce() + Send + 'static,
    {
        self.guard = Some(RegistrationGuard::new(close));
        self
    }

    pub fn replica_id(&self) -> u64 {
        self.replica_id
    }

    pub fn try_publish(&self, payload: impl Into<Bytes>) -> Result<(), ReplicaPublishError> {
        let mut payload = Some(payload.into());
        match (self.publish_with)(&mut || Ok(payload.take().unwrap_or_default())) {
            Ok(()) => Ok(()),
            Err(ReplicaMessageError::Publish(err)) => Err(err),
            Err(ReplicaMessageError::Encode(_)) => unreachable!("raw publish never encodes"),
        }
    }

    pub fn try_publish_msgpack<T: Serialize>(&self, value: &T) -> Result<(), ReplicaMessageError> {
        (self.publish_with)(&mut || encode_msgpack_named(value))
    }

    pub fn try_publish_msgpack_with_capacity<T: Serialize>(
        &self,
        value: &T,
        capacity_hint: usize,
    ) -> Result<(), ReplicaMessageError> {
        (self.publish_with)(&mut || encode_msgpack_named_with_capacity(value, capacity_hint))
    }

    /// Explicitly closes the underlying channel registration at most once, even
    /// if other publisher clones are still alive.
    pub fn close(&self) {
        if let Some(guard) = &self.guard {
            guard.close();
        }
    }
}

pub struct ReplicaSubscriber {
    rx: mpsc::Receiver<InboundItem>,
    _guard: Option<Arc<RegistrationGuard>>,
}

impl ReplicaSubscriber {
    pub fn new(rx: mpsc::Receiver<InboundItem>) -> Self {
        Self { rx, _guard: None }
    }

    pub async fn recv(&mut self) -> Option<InboundItem> {
        self.rx.recv().await
    }
}

pub struct ReplicaChannel {
    pub publisher: ReplicaPublisher,
    pub subscriber: ReplicaSubscriber,
}

impl ReplicaChannel {
    pub fn new(publisher: ReplicaPublisher, subscriber: ReplicaSubscriber) -> Self {
        Self {
            publisher,
            subscriber,
        }
    }

    /// Attaches a shared RAII registration guard run at most once on either
    /// [`ReplicaPublisher::close`] or when the last channel half drops.
    pub fn with_close<C>(mut self, on_close: C) -> Self
    where
        C: FnOnce() + Send + 'static,
    {
        let guard = RegistrationGuard::new(on_close);
        self.publisher.guard = Some(Arc::clone(&guard));
        self.subscriber._guard = Some(guard);
        self
    }

    pub fn split(self) -> (ReplicaPublisher, ReplicaSubscriber) {
        (self.publisher, self.subscriber)
    }
}

/// Direct async byte-slice publisher for async batching tasks.
///
/// Accepting `&[u8]` lets the caller reuse one scratch serialization buffer
/// across batches with natural transport backpressure.
pub trait AsyncReplicaPublisher: Send + Sync {
    fn publish_bytes<'a>(
        &'a self,
        payload: &'a [u8],
    ) -> Pin<Box<dyn Future<Output = Result<(), ReplicaPublishError>> + Send + 'a>>;

    /// Cancellation token tied to the underlying bus/runtime lifecycle so
    /// batcher tasks exit promptly on bus or runtime shutdown.
    fn cancellation_token(&self) -> CancellationToken;

    /// Closes the underlying channel registration at most once and releases
    /// transport resources synchronously.
    fn close(&self);
}

/// Synchronous topic-scoped transport SPI for multi-replica event sync.
///
/// Implementations bind transport resources during async startup so opening a
/// channel remains synchronous and returns a fresh per-incarnation `replica_id`.
pub trait ReplicaBus: Send + Sync {
    fn replica_id(&self) -> u64;

    fn open_channel(&self, topic: &str) -> Result<ReplicaChannel, ReplicaBusError>;

    /// Optional zero-queue fast path that dispatches inbound items directly on
    /// the transport's reader task without an extra `mpsc` channel or driver
    /// task. Backends that do not support non-reentrant inline dispatch return
    /// `Ok(None)`, and callers fall back to [`Self::open_channel`].
    fn open_inline(
        &self,
        _topic: &str,
        _on_item: InboundHandler,
    ) -> Result<Option<ReplicaPublisher>, ReplicaBusError> {
        Ok(None)
    }

    /// Optional single-task async publish + inline inbound fast path for
    /// [`crate::BatchedStateSyncHandle`]. Eliminates the intermediate byte
    /// channel and allows reusing one scratch encode buffer across batches.
    fn open_inline_async(
        &self,
        _topic: &str,
        _on_item: InboundHandler,
    ) -> Result<Option<Arc<dyn AsyncReplicaPublisher>>, ReplicaBusError> {
        Ok(None)
    }
}

#[cfg(any(test, feature = "testing"))]
#[derive(Default)]
pub struct InMemoryReplicaCluster {
    next_replica_id: AtomicU64,
    next_channel_gen: AtomicU64,
    topics: DashMap<String, DashMap<u64, (u64, mpsc::Sender<InboundItem>)>>,
}

#[cfg(any(test, feature = "testing"))]
impl InMemoryReplicaCluster {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            next_replica_id: AtomicU64::new(1),
            next_channel_gen: AtomicU64::new(1),
            topics: DashMap::new(),
        })
    }

    pub fn add_replica(self: &Arc<Self>) -> Arc<InMemoryReplicaBus> {
        let replica_id = self.next_replica_id.fetch_add(1, Ordering::Relaxed);
        self.add_replica_with_id(replica_id)
    }

    pub fn add_replica_with_id(self: &Arc<Self>, replica_id: u64) -> Arc<InMemoryReplicaBus> {
        Arc::new(InMemoryReplicaBus {
            replica_id,
            cluster: Arc::clone(self),
        })
    }

    pub fn topic_registrations(&self, topic: &str) -> usize {
        self.topics.get(topic).map(|peers| peers.len()).unwrap_or(0)
    }

    pub fn inject_gap(&self, topic: &str, source_id: u64, missing: u64) {
        let Some(peers) = self.topics.get(topic) else {
            return;
        };
        let mut dead = Vec::new();
        for entry in peers.iter() {
            if *entry.key() == source_id {
                continue;
            }
            if let Err(mpsc::error::TrySendError::Closed(_)) = entry
                .value()
                .1
                .try_send(InboundItem::SequenceGap { source_id, missing })
            {
                dead.push(*entry.key());
            }
        }
        drop(peers);
        self.prune_dead(topic, dead);
    }

    fn broadcast(&self, topic: &str, source_id: u64, payload: Bytes) {
        let Some(peers) = self.topics.get(topic) else {
            return;
        };
        let mut dead = Vec::new();
        for entry in peers.iter() {
            if *entry.key() == source_id {
                continue;
            }
            let item = InboundItem::Message(ReplicaEnvelope {
                source_id,
                payload: payload.clone(),
            });
            if let Err(mpsc::error::TrySendError::Closed(_)) = entry.value().1.try_send(item) {
                dead.push(*entry.key());
            }
        }
        drop(peers);
        self.prune_dead(topic, dead);
    }

    fn unregister(&self, topic: &str, replica_id: u64, gen_id: u64) {
        if let Some(peers) = self.topics.get(topic) {
            peers.remove_if(&replica_id, |_, (registered_gen, _)| {
                *registered_gen == gen_id
            });
        }
    }

    fn prune_dead(&self, topic: &str, dead: Vec<u64>) {
        if dead.is_empty() {
            return;
        }
        if let Some(peers) = self.topics.get(topic) {
            for id in dead {
                peers.remove_if(&id, |_, (_, tx)| tx.is_closed());
            }
        }
    }
}

#[cfg(any(test, feature = "testing"))]
pub struct InMemoryReplicaBus {
    replica_id: u64,
    cluster: Arc<InMemoryReplicaCluster>,
}

#[cfg(any(test, feature = "testing"))]
impl ReplicaBus for InMemoryReplicaBus {
    fn replica_id(&self) -> u64 {
        self.replica_id
    }

    fn open_channel(&self, topic: &str) -> Result<ReplicaChannel, ReplicaBusError> {
        let topic_name = topic.to_string();
        let (tx, rx) = mpsc::channel(DEFAULT_CHANNEL_CAPACITY);
        let gen_id = self
            .cluster
            .next_channel_gen
            .fetch_add(1, Ordering::Relaxed);

        let peers = self.cluster.topics.entry(topic_name.clone()).or_default();
        match peers.entry(self.replica_id) {
            Entry::Occupied(_) => return Err(ReplicaBusError::DuplicateTopic(topic_name)),
            Entry::Vacant(slot) => {
                slot.insert((gen_id, tx));
            }
        }
        drop(peers);

        let closed = Arc::new(AtomicBool::new(false));
        let publish_cluster = Arc::clone(&self.cluster);
        let publish_topic = topic_name.clone();
        let publish_closed = Arc::clone(&closed);
        let replica_id = self.replica_id;
        let publisher = ReplicaPublisher::new_with_reserve(replica_id, move |encode| {
            if publish_closed.load(Ordering::Acquire) {
                return Err(ReplicaMessageError::Publish(ReplicaPublishError::Closed));
            }
            let payload = encode()?;
            publish_cluster.broadcast(&publish_topic, replica_id, payload);
            Ok(())
        });

        let close_cluster = Arc::clone(&self.cluster);
        let close_topic = topic_name;
        Ok(
            ReplicaChannel::new(publisher, ReplicaSubscriber::new(rx)).with_close(move || {
                closed.store(true, Ordering::Release);
                close_cluster.unregister(&close_topic, replica_id, gen_id);
            }),
        )
    }
}
