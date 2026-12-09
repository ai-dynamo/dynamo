// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::borrow::Cow;
use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use parking_lot::Mutex;
use serde::{Serialize, de::DeserializeOwned};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use super::bus::{
    BusCapabilities, ChannelSpec, EnvelopeKind, InboundItem, ReplicaBus, ReplicaBusError,
    ReplicaMessageError, ReplicaOp, ReplicaPublisher, ReplicaSubscriber, encode_msgpack_named,
};
use super::hlc::{HlcClock, HlcTimestamp, HlcVersion, SystemTimeSource, TimeSource};

/// Validated topic name for [`StateSyncHandle`].
///
/// Plugins use [`StateSyncTopic::plugin`] so independent plugins cannot collide
/// on topic names; built-in N-2 wire contracts use [`StateSyncTopic::system`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StateSyncTopic(Cow<'static, str>);

impl StateSyncTopic {
    pub fn plugin(plugin_name: &str, channel: &str) -> Result<Self, ReplicaBusError> {
        validate_segment(plugin_name, "plugin_name")?;
        validate_segment(channel, "channel")?;
        Ok(Self(Cow::Owned(format!("plugin.{plugin_name}.{channel}"))))
    }

    pub const fn system(subject: &'static str) -> Self {
        Self(Cow::Borrowed(subject))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub(crate) fn into_cow(self) -> Cow<'static, str> {
        self.0
    }
}

fn validate_segment(segment: &str, label: &str) -> Result<(), ReplicaBusError> {
    if segment.is_empty()
        || !segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(ReplicaBusError::InvalidTopic(format!(
            "{label} {segment:?} must be non-empty ASCII [A-Za-z0-9._-]"
        )));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StateSyncEvent<T> {
    Delta { source_id: u64, item: T },
    Snapshot { source_id: u64, items: Vec<T> },
    SequenceGap { source_id: u64, missing: u64 },
}

/// Non-owning view handed to [`StateSyncEventCallback`] so callbacks can
/// observe remote HLC timestamps without capturing a [`StateSyncHandle`] clone
/// (which would otherwise form an `Arc` cycle and leak the inbound task).
pub struct StateSyncContext {
    replica_id: u64,
    topic: String,
    clock: Arc<HlcClock>,
}

impl StateSyncContext {
    pub fn replica_id(&self) -> u64 {
        self.replica_id
    }

    pub fn topic(&self) -> &str {
        &self.topic
    }

    pub fn clock(&self) -> HlcTimestamp {
        self.clock.current()
    }

    pub fn observe_version(&self, version: HlcVersion) -> bool {
        self.clock.observe(version.timestamp())
    }
}

pub type SnapshotItemsFn<T> = Arc<dyn Fn() -> Vec<T> + Send + Sync>;
pub type StateSyncEventCallback<T> =
    Arc<dyn Fn(&StateSyncContext, StateSyncEvent<T>) + Send + Sync>;

struct HandleInner {
    publisher: ReplicaPublisher,
    clock: Arc<HlcClock>,
    capabilities: BusCapabilities,
    cancel: CancellationToken,
    inbound_task: Mutex<Option<JoinHandle<()>>>,
}

impl HandleInner {
    fn shutdown_now(&self) {
        self.cancel.cancel();
        if let Some(task) = self.inbound_task.lock().take() {
            task.abort();
        }
        self.publisher.close();
    }
}

impl Drop for HandleInner {
    fn drop(&mut self) {
        self.shutdown_now();
    }
}

/// Thin, zero-storage user API over [`ReplicaBus`].
///
/// Keeps no duplicate copy of state in RAM: consumers own their local data
/// structures and use this handle for namespaced topics, HLC version minting,
/// keyed `Upsert`/`Delete` msgpack publishing, peer snapshot hooks, and
/// drop-safe inbound delivery.
pub struct StateSyncHandle<T> {
    inner: Arc<HandleInner>,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for StateSyncHandle<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            _marker: PhantomData,
        }
    }
}

pub struct StateSyncDriver<T> {
    publisher: ReplicaPublisher,
    subscriber: ReplicaSubscriber,
    context: StateSyncContext,
    cancel: CancellationToken,
    on_event: StateSyncEventCallback<T>,
}

impl<T> StateSyncDriver<T>
where
    T: DeserializeOwned + Send + 'static,
{
    pub fn drain_pending(&mut self) -> usize {
        let mut count = 0;
        while let Ok(item) = self.subscriber.try_recv() {
            self.dispatch(item);
            count += 1;
        }
        count
    }

    pub async fn run(mut self) {
        loop {
            let item = tokio::select! {
                _ = self.cancel.cancelled() => return,
                item = self.subscriber.recv() => item,
            };
            let Some(item) = item else {
                return;
            };
            self.dispatch(item);
        }
    }

    fn dispatch(&self, item: InboundItem) {
        match item {
            InboundItem::Message(envelope) => match envelope.kind {
                EnvelopeKind::Delta => match envelope.decode_msgpack::<T>() {
                    Ok(decoded) => (self.on_event)(
                        &self.context,
                        StateSyncEvent::Delta {
                            source_id: envelope.source_id,
                            item: decoded,
                        },
                    ),
                    Err(error) => {
                        tracing::warn!(
                            %error,
                            source_id = envelope.source_id,
                            topic = self.publisher.topic(),
                            "dropped malformed state-sync delta"
                        );
                    }
                },
                EnvelopeKind::Snapshot => {
                    if envelope.payload.is_empty() {
                        return;
                    }
                    match envelope.decode_msgpack::<Vec<T>>() {
                        Ok(items) => (self.on_event)(
                            &self.context,
                            StateSyncEvent::Snapshot {
                                source_id: envelope.source_id,
                                items,
                            },
                        ),
                        Err(error) => {
                            tracing::warn!(
                                %error,
                                source_id = envelope.source_id,
                                topic = self.publisher.topic(),
                                "dropped malformed state-sync snapshot"
                            );
                        }
                    }
                }
            },
            InboundItem::SequenceGap { source_id, missing } => {
                (self.on_event)(
                    &self.context,
                    StateSyncEvent::SequenceGap { source_id, missing },
                );
                if self.publisher.capabilities().supports_snapshots
                    && let Err(error) = self.publisher.request_snapshot()
                {
                    tracing::warn!(
                        %error,
                        source_id,
                        missing,
                        topic = self.publisher.topic(),
                        "failed to request peer snapshot after sequence gap"
                    );
                }
            }
        }
    }
}

impl<T> StateSyncHandle<T>
where
    T: Serialize + DeserializeOwned + Send + Sync + 'static,
{
    /// Synchronously open a typed state-sync handle on `bus` and spawn its
    /// inbound task on the active Tokio runtime.
    ///
    /// Returns [`ReplicaBusError::NoRuntime`] if no Tokio runtime is active
    /// (use [`Self::open_with_driver`] in synchronous/manual-stepping contexts).
    pub fn open(
        bus: &dyn ReplicaBus,
        topic: StateSyncTopic,
        snapshot_provider: Option<SnapshotItemsFn<T>>,
        on_event: StateSyncEventCallback<T>,
    ) -> Result<Self, ReplicaBusError> {
        let rt = tokio::runtime::Handle::try_current().map_err(|_| ReplicaBusError::NoRuntime)?;
        let (handle, driver) = Self::open_with_driver(
            bus,
            topic,
            snapshot_provider,
            on_event,
            Arc::new(SystemTimeSource),
        )?;
        if handle.inner.capabilities.supports_snapshots
            && let Err(error) = handle.inner.publisher.request_snapshot()
        {
            tracing::warn!(
                %error,
                topic = handle.topic(),
                "failed to request initial state-sync snapshot"
            );
        }
        let task = rt.spawn(driver.run());
        *handle.inner.inbound_task.lock() = Some(task);
        Ok(handle)
    }

    pub fn open_with_driver(
        bus: &dyn ReplicaBus,
        topic: StateSyncTopic,
        snapshot_provider: Option<SnapshotItemsFn<T>>,
        on_event: StateSyncEventCallback<T>,
        time_source: Arc<dyn TimeSource>,
    ) -> Result<(Self, StateSyncDriver<T>), ReplicaBusError> {
        let capabilities = bus.capabilities();
        let topic_name = topic.as_str().to_owned();
        let mut spec = ChannelSpec::new(topic.into_cow()).with_filter_self(true);
        if let Some(provider) = snapshot_provider {
            let snap_topic = topic_name.clone();
            spec = spec.with_snapshot_provider(Arc::new(move || {
                let items = provider();
                match rmp_serde::to_vec_named(&items) {
                    Ok(bytes) => Bytes::from(bytes),
                    Err(error) => {
                        tracing::warn!(
                            %error,
                            topic = %snap_topic,
                            "failed to encode state-sync snapshot"
                        );
                        Bytes::new()
                    }
                }
            }));
        }
        let channel = bus.open_channel(spec)?;
        let (publisher, subscriber) = channel.into_parts();
        let cancel = CancellationToken::new();
        let clock = Arc::new(HlcClock::with_time_source(bus.replica_id(), time_source));
        let context = StateSyncContext {
            replica_id: bus.replica_id(),
            topic: topic_name,
            clock: Arc::clone(&clock),
        };

        let driver = StateSyncDriver {
            publisher: publisher.clone(),
            subscriber,
            context,
            cancel: cancel.clone(),
            on_event,
        };
        let handle = Self {
            inner: Arc::new(HandleInner {
                publisher,
                clock,
                capabilities,
                cancel,
                inbound_task: Mutex::new(None),
            }),
            _marker: PhantomData,
        };
        Ok((handle, driver))
    }

    pub fn replica_id(&self) -> u64 {
        self.inner.publisher.replica_id()
    }

    pub fn topic(&self) -> &str {
        self.inner.publisher.topic()
    }

    pub fn capabilities(&self) -> BusCapabilities {
        self.inner.capabilities
    }

    pub fn clock(&self) -> HlcTimestamp {
        self.inner.clock.current()
    }

    pub fn next_version(&self) -> HlcVersion {
        self.inner.clock.tick()
    }

    pub fn observe_version(&self, version: HlcVersion) -> bool {
        self.inner.clock.observe(version.timestamp())
    }

    pub fn try_upsert(
        &self,
        key: impl AsRef<[u8]>,
        value: &T,
        ttl: Option<Duration>,
    ) -> Result<(), ReplicaMessageError> {
        self.try_upsert_ref(key, value, ttl)
    }

    /// Variant of [`Self::try_upsert`] that serializes a borrowed wire view
    /// (for example, a struct borrowing `&str` instead of allocating `String`).
    pub fn try_upsert_ref<U: Serialize>(
        &self,
        key: impl AsRef<[u8]>,
        value: &U,
        ttl: Option<Duration>,
    ) -> Result<(), ReplicaMessageError> {
        let payload = encode_msgpack_named(value)?;
        let op = if self.inner.capabilities.supports_keys {
            ReplicaOp::Upsert {
                key: key.as_ref().to_vec(),
                payload,
                ttl_ms: ttl.map(duration_to_ms),
            }
        } else {
            ReplicaOp::Event { payload }
        };
        self.inner.publisher.try_publish_op(op)?;
        Ok(())
    }

    pub fn try_delete(
        &self,
        key: impl AsRef<[u8]>,
        value: &T,
        ttl: Option<Duration>,
    ) -> Result<(), ReplicaMessageError> {
        self.try_delete_ref(key, value, ttl)
    }

    pub fn try_delete_ref<U: Serialize>(
        &self,
        key: impl AsRef<[u8]>,
        value: &U,
        ttl: Option<Duration>,
    ) -> Result<(), ReplicaMessageError> {
        let payload = encode_msgpack_named(value)?;
        let op = if self.inner.capabilities.supports_keys {
            ReplicaOp::Delete {
                key: key.as_ref().to_vec(),
                payload,
                ttl_ms: ttl.map(duration_to_ms),
            }
        } else {
            ReplicaOp::Event { payload }
        };
        self.inner.publisher.try_publish_op(op)?;
        Ok(())
    }

    pub fn try_emit(&self, value: &T) -> Result<(), ReplicaMessageError> {
        self.inner.publisher.try_publish_msgpack(value)
    }

    pub fn request_snapshot(&self) -> Result<(), super::bus::ReplicaPublishError> {
        self.inner.publisher.request_snapshot()
    }

    pub fn shutdown_now(&self) {
        self.inner.shutdown_now();
    }
}

fn duration_to_ms(duration: Duration) -> u64 {
    duration.as_millis().try_into().unwrap_or(u64::MAX).max(1)
}
