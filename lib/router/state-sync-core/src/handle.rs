// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::marker::PhantomData;
use std::sync::Arc;

use parking_lot::Mutex;
use serde::{Serialize, de::DeserializeOwned};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use super::bus::{
    InboundItem, ReplicaBus, ReplicaBusError, ReplicaMessageError, ReplicaPublisher,
    ReplicaSubscriber, encode_msgpack_named,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StateSyncEvent<T> {
    Delta { source_id: u64, item: T },
    SequenceGap { source_id: u64, missing: u64 },
}

pub struct StateSyncDriver<T, F> {
    topic: String,
    subscriber: ReplicaSubscriber,
    cancel: CancellationToken,
    on_event: F,
    _marker: PhantomData<fn() -> T>,
}

impl<T, F> StateSyncDriver<T, F>
where
    T: DeserializeOwned + Send + 'static,
    F: FnMut(StateSyncEvent<T>) + Send + 'static,
{
    pub async fn run(mut self) {
        let mut decode_errors: u64 = 0;
        loop {
            let item = tokio::select! {
                _ = self.cancel.cancelled() => return,
                item = self.subscriber.recv() => item,
            };
            let Some(item) = item else {
                return;
            };
            match item {
                InboundItem::Message(envelope) => match envelope.decode_msgpack::<T>() {
                    Ok(item) => (self.on_event)(StateSyncEvent::Delta {
                        source_id: envelope.source_id,
                        item,
                    }),
                    Err(error) => {
                        decode_errors += 1;
                        if decode_errors.is_power_of_two() {
                            tracing::warn!(
                                %error,
                                topic = %self.topic,
                                source_id = envelope.source_id,
                                decode_errors,
                                "ignoring malformed state-sync delta payload"
                            );
                        }
                    }
                },
                InboundItem::SequenceGap { source_id, missing } => {
                    (self.on_event)(StateSyncEvent::SequenceGap { source_id, missing });
                }
            }
        }
    }
}

struct HandleInner {
    replica_id: u64,
    topic: String,
    publisher: ReplicaPublisher,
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

/// Thin, zero-storage typed wrapper over a [`ReplicaBus`] topic.
///
/// Consumers keep their own local data structure and use `StateSyncHandle<T>`
/// for msgpack encoding/decoding, inbound dispatch, and drop-safe teardown.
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

impl<T> StateSyncHandle<T>
where
    T: Serialize + DeserializeOwned + Send + 'static,
{
    /// Opens a typed channel on `bus` and spawns its inbound driver on the
    /// active Tokio runtime.
    pub fn open<B, F>(
        bus: &B,
        topic: impl Into<String>,
        on_event: F,
    ) -> Result<Self, ReplicaBusError>
    where
        B: ReplicaBus + ?Sized,
        F: FnMut(StateSyncEvent<T>) + Send + 'static,
    {
        let rt = tokio::runtime::Handle::try_current().map_err(|_| ReplicaBusError::NoRuntime)?;
        let (handle, driver) = Self::open_with_driver(bus, topic, on_event)?;
        let task = rt.spawn(driver.run());
        *handle.inner.inbound_task.lock() = Some(task);
        Ok(handle)
    }

    /// Opens a typed channel on `bus` without spawning a task. Callers drive
    /// inbound delivery by running the returned [`StateSyncDriver`].
    pub fn open_with_driver<B, F>(
        bus: &B,
        topic: impl Into<String>,
        on_event: F,
    ) -> Result<(Self, StateSyncDriver<T, F>), ReplicaBusError>
    where
        B: ReplicaBus + ?Sized,
        F: FnMut(StateSyncEvent<T>) + Send + 'static,
    {
        let topic_name = topic.into();
        let channel = bus.open_channel(&topic_name)?;
        let (publisher, subscriber) = channel.split();
        let cancel = CancellationToken::new();

        let driver = StateSyncDriver {
            topic: topic_name.clone(),
            subscriber,
            cancel: cancel.clone(),
            on_event,
            _marker: PhantomData,
        };

        let handle = Self {
            inner: Arc::new(HandleInner {
                replica_id: bus.replica_id(),
                topic: topic_name,
                publisher,
                cancel,
                inbound_task: Mutex::new(None),
            }),
            _marker: PhantomData,
        };

        Ok((handle, driver))
    }

    pub fn replica_id(&self) -> u64 {
        self.inner.replica_id
    }

    pub fn topic(&self) -> &str {
        &self.inner.topic
    }

    pub fn try_emit(&self, value: &T) -> Result<(), ReplicaMessageError> {
        self.try_emit_ref(value)
    }

    /// Variant of [`Self::try_emit`] that serializes a borrowed wire view
    /// (for example, a struct borrowing `&str` instead of allocating `String`).
    pub fn try_emit_ref<U: Serialize>(&self, value: &U) -> Result<(), ReplicaMessageError> {
        let payload = encode_msgpack_named(value)?;
        self.inner.publisher.try_publish(payload)?;
        Ok(())
    }

    /// Immediately cancels/aborts the inbound driver and closes the underlying
    /// channel registration, even if clones of this handle remain alive.
    pub fn shutdown_now(&self) {
        self.inner.shutdown_now();
    }
}
