// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use serde::{Serialize, de::DeserializeOwned};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use super::bus::{
    InboundItem, ReplicaBus, ReplicaBusError, ReplicaMessageError, ReplicaPublisher,
    ReplicaSubscriber,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StateSyncEvent<T> {
    Delta { source_id: u64, item: T },
    SequenceGap { source_id: u64, missing: u64 },
}

fn dispatch_inbound<T, F>(topic: &str, decode_errors: &AtomicU64, on_event: &F, item: InboundItem)
where
    T: DeserializeOwned,
    F: Fn(StateSyncEvent<T>),
{
    match item {
        InboundItem::Message(envelope) => match envelope.decode_msgpack::<T>() {
            Ok(item) => on_event(StateSyncEvent::Delta {
                source_id: envelope.source_id,
                item,
            }),
            Err(error) => {
                let total = decode_errors.fetch_add(1, Ordering::Relaxed) + 1;
                if total.is_power_of_two() {
                    tracing::warn!(
                        %error,
                        %topic,
                        source_id = envelope.source_id,
                        decode_errors = total,
                        "ignoring malformed state-sync delta payload"
                    );
                }
            }
        },
        InboundItem::SequenceGap { source_id, missing } => {
            on_event(StateSyncEvent::SequenceGap { source_id, missing });
        }
    }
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
    F: Fn(StateSyncEvent<T>) + Send + Sync + 'static,
{
    pub async fn run(mut self) {
        let decode_errors = AtomicU64::new(0);
        loop {
            let item = tokio::select! {
                _ = self.cancel.cancelled() => return,
                item = self.subscriber.recv() => item,
            };
            let Some(item) = item else {
                return;
            };
            dispatch_inbound(&self.topic, &decode_errors, &self.on_event, item);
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
    /// Opens a typed channel on `bus`. Uses the bus's zero-queue inline fast
    /// path when available, otherwise spawns a [`StateSyncDriver`] on the
    /// active Tokio runtime.
    pub fn open<B, F>(
        bus: &B,
        topic: impl Into<String>,
        on_event: F,
    ) -> Result<Self, ReplicaBusError>
    where
        B: ReplicaBus + ?Sized,
        F: Fn(StateSyncEvent<T>) + Send + Sync + 'static,
    {
        let rt = tokio::runtime::Handle::try_current().map_err(|_| ReplicaBusError::NoRuntime)?;
        let topic_name = topic.into();
        let on_event = Arc::new(on_event);

        let inline_topic = topic_name.clone();
        let inline_on_event = Arc::clone(&on_event);
        let decode_errors = Arc::new(AtomicU64::new(0));
        if let Some(publisher) = bus.open_inline(
            &topic_name,
            Arc::new(move |item| {
                dispatch_inbound(
                    &inline_topic,
                    &decode_errors,
                    inline_on_event.as_ref(),
                    item,
                );
            }),
        )? {
            return Ok(Self {
                inner: Arc::new(HandleInner {
                    replica_id: bus.replica_id(),
                    topic: topic_name,
                    publisher,
                    cancel: CancellationToken::new(),
                    inbound_task: Mutex::new(None),
                }),
                _marker: PhantomData,
            });
        }

        let (handle, driver) = Self::open_with_driver(bus, topic_name, move |event| {
            on_event(event);
        })?;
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
        F: Fn(StateSyncEvent<T>) + Send + Sync + 'static,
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
        self.inner.publisher.try_publish_msgpack(value)
    }

    /// Immediately cancels/aborts the inbound driver and closes the underlying
    /// channel registration, even if clones of this handle remain alive.
    pub fn shutdown_now(&self) {
        self.inner.shutdown_now();
    }
}
