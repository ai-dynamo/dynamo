// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use parking_lot::Mutex;
use serde::de::DeserializeOwned;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::{Instant, Sleep};
use tokio_util::sync::CancellationToken;

use super::bus::{
    AsyncReplicaPublisher, InboundHandler, InboundItem, ReplicaBus, ReplicaBusError,
    ReplicaPublishError, ReplicaPublisher,
};

const MAX_RETAINED_SCRATCH_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchPolicy {
    pub max_batch_events: usize,
    pub max_batch_duration: Duration,
    pub outbound_event_capacity: usize,
}

impl BatchPolicy {
    pub const fn new(
        max_batch_events: usize,
        max_batch_duration: Duration,
        outbound_event_capacity: usize,
    ) -> Self {
        Self {
            max_batch_events,
            max_batch_duration,
            outbound_event_capacity,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BatchedStateSyncEvent<B> {
    Batch { source_id: u64, batch: B },
    SequenceGap { source_id: u64, missing: u64 },
    DecodeError { source_id: u64 },
}

enum CloseTarget {
    Sync(ReplicaPublisher),
    Async(Arc<dyn AsyncReplicaPublisher>),
}

impl CloseTarget {
    fn close(&self) {
        match self {
            Self::Sync(publisher) => publisher.close(),
            Self::Async(publisher) => publisher.close(),
        }
    }
}

struct BatchedInner {
    replica_id: u64,
    topic: String,
    close_target: CloseTarget,
    cancel: CancellationToken,
    batcher_task: Mutex<Option<JoinHandle<()>>>,
    inbound_task: Mutex<Option<JoinHandle<()>>>,
}

impl BatchedInner {
    fn shutdown_now(&self) {
        self.cancel.cancel();
        if let Some(task) = self.batcher_task.lock().take() {
            task.abort();
        }
        if let Some(task) = self.inbound_task.lock().take() {
            task.abort();
        }
        self.close_target.close();
    }
}

impl Drop for BatchedInner {
    fn drop(&mut self) {
        self.shutdown_now();
    }
}

fn dispatch_batched_inbound<B, F>(
    topic: &str,
    decode_errors: &AtomicU64,
    on_event: &F,
    item: InboundItem,
) where
    B: DeserializeOwned,
    F: Fn(BatchedStateSyncEvent<B>),
{
    match item {
        InboundItem::Message(envelope) => match envelope.decode_msgpack::<B>() {
            Ok(batch) => on_event(BatchedStateSyncEvent::Batch {
                source_id: envelope.source_id,
                batch,
            }),
            Err(error) => {
                let total = decode_errors.fetch_add(1, Ordering::Relaxed) + 1;
                if total.is_power_of_two() {
                    tracing::warn!(
                        %error,
                        %topic,
                        source_id = envelope.source_id,
                        decode_errors = total,
                        "ignoring malformed batched state-sync payload"
                    );
                }
                on_event(BatchedStateSyncEvent::DecodeError {
                    source_id: envelope.source_id,
                });
            }
        },
        InboundItem::SequenceGap { source_id, missing } => {
            on_event(BatchedStateSyncEvent::SequenceGap { source_id, missing });
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BatchStop {
    Continue,
    Disconnected,
    Cancelled,
}

async fn collect_batch<T>(
    first: T,
    events: &mut Vec<T>,
    rx: &mut mpsc::Receiver<T>,
    max_events: usize,
    max_duration: Duration,
    mut flush_timer: Pin<&mut Sleep>,
    cancel: &CancellationToken,
) -> BatchStop {
    events.clear();
    events.push(first);

    while events.len() < max_events {
        match rx.try_recv() {
            Ok(ev) => events.push(ev),
            Err(mpsc::error::TryRecvError::Empty) => break,
            Err(mpsc::error::TryRecvError::Disconnected) => return BatchStop::Disconnected,
        }
    }
    if events.len() >= max_events || max_duration.is_zero() {
        return BatchStop::Continue;
    }

    flush_timer.as_mut().reset(Instant::now() + max_duration);

    while events.len() < max_events {
        tokio::select! {
            biased;
            _ = cancel.cancelled() => return BatchStop::Cancelled,
            _ = &mut flush_timer => break,
            ev = rx.recv() => match ev {
                Some(ev) => {
                    events.push(ev);
                    while events.len() < max_events {
                        match rx.try_recv() {
                            Ok(next) => events.push(next),
                            Err(mpsc::error::TryRecvError::Empty) => break,
                            Err(mpsc::error::TryRecvError::Disconnected) => {
                                return BatchStop::Disconnected;
                            }
                        }
                    }
                }
                None => return BatchStop::Disconnected,
            },
        }
    }

    BatchStop::Continue
}

enum BatchPublisher {
    Sync(ReplicaPublisher),
    Async(Arc<dyn AsyncReplicaPublisher>),
}

async fn run_batcher<T, E>(
    publisher: BatchPublisher,
    mut event_rx: mpsc::Receiver<T>,
    policy: BatchPolicy,
    encode_batch: E,
    topic: String,
    cancel: CancellationToken,
) where
    T: Send + 'static,
    E: Fn(&[T], &mut Vec<u8>) -> Result<(), rmp_serde::encode::Error> + Send + 'static,
{
    let max_events = policy.max_batch_events.max(1);
    let mut dropped_batches: u64 = 0;
    let mut events: Vec<T> = Vec::with_capacity(max_events.min(32));
    let mut scratch: Vec<u8> = Vec::with_capacity(4_096);
    let flush_timer = tokio::time::sleep(Duration::ZERO);
    tokio::pin!(flush_timer);

    let mut cancelled = false;
    loop {
        let first = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                cancelled = true;
                break;
            }
            ev = event_rx.recv() => match ev {
                Some(ev) => ev,
                None => break,
            },
        };
        let stop = collect_batch(
            first,
            &mut events,
            &mut event_rx,
            max_events,
            policy.max_batch_duration,
            flush_timer.as_mut(),
            &cancel,
        )
        .await;
        if stop == BatchStop::Cancelled {
            cancelled = true;
            break;
        }

        scratch.clear();
        match encode_batch(&events, &mut scratch) {
            Ok(()) => match &publisher {
                BatchPublisher::Async(async_pub) => {
                    let send_result = tokio::select! {
                        biased;
                        _ = cancel.cancelled() => {
                            cancelled = true;
                            break;
                        }
                        res = async_pub.publish_bytes(&scratch) => res,
                    };
                    match send_result {
                        Ok(()) => {}
                        Err(ReplicaPublishError::Closed) => {
                            cancelled |= cancel.is_cancelled();
                            break;
                        }
                        Err(error) => {
                            dropped_batches += 1;
                            if dropped_batches.is_power_of_two() {
                                tracing::warn!(
                                    %error,
                                    %topic,
                                    dropped_batches,
                                    "failed to publish batched state-sync frame"
                                );
                            }
                        }
                    }
                }
                BatchPublisher::Sync(sync_pub) => {
                    let payload = bytes::Bytes::copy_from_slice(&scratch);
                    match sync_pub.try_publish(payload) {
                        Ok(()) => {}
                        Err(ReplicaPublishError::Closed) => {
                            cancelled |= cancel.is_cancelled();
                            break;
                        }
                        Err(error) => {
                            dropped_batches += 1;
                            if dropped_batches.is_power_of_two() {
                                tracing::warn!(
                                    %error,
                                    %topic,
                                    dropped_batches,
                                    "failed to publish batched state-sync frame"
                                );
                            }
                        }
                    }
                }
            },
            Err(error) => {
                dropped_batches += 1;
                if dropped_batches.is_power_of_two() {
                    tracing::warn!(
                        %error,
                        %topic,
                        dropped_batches,
                        "failed to encode batched state-sync frame"
                    );
                }
            }
        }

        events.clear();
        if events.capacity() > max_events.saturating_mul(2) {
            events.shrink_to(max_events);
        }
        if scratch.capacity() > MAX_RETAINED_SCRATCH_BYTES {
            scratch.shrink_to(MAX_RETAINED_SCRATCH_BYTES);
        }

        if stop == BatchStop::Disconnected {
            break;
        }
    }

    if let BatchPublisher::Async(async_pub) = &publisher {
        if cancelled {
            async_pub.close();
        } else {
            async_pub.release_publisher();
        }
    }
}

/// High-throughput batched wrapper over [`ReplicaBus`].
///
/// Callers enqueue raw `T` values onto a bounded `mpsc` channel with zero
/// serialization on the caller thread. A background batcher coalesces up to
/// `BatchPolicy::max_batch_events` within `BatchPolicy::max_batch_duration`,
/// encodes borrowed slices `&[T]` into a reusable scratch buffer, and publishes
/// directly via [`AsyncReplicaPublisher`] when supported.
pub struct BatchedStateSyncHandle<T, B> {
    outbound_tx: Option<mpsc::Sender<T>>,
    inner: Arc<BatchedInner>,
    _marker: PhantomData<fn() -> B>,
}

impl<T, B> Clone for BatchedStateSyncHandle<T, B> {
    fn clone(&self) -> Self {
        Self {
            outbound_tx: self.outbound_tx.clone(),
            inner: Arc::clone(&self.inner),
            _marker: PhantomData,
        }
    }
}

impl<T, B> BatchedStateSyncHandle<T, B>
where
    T: Send + 'static,
    B: DeserializeOwned + Send + 'static,
{
    pub fn open<R, E, F>(
        bus: &R,
        topic: impl Into<String>,
        policy: BatchPolicy,
        publishes_outbound: bool,
        encode_batch: E,
        on_event: F,
    ) -> Result<Self, ReplicaBusError>
    where
        R: ReplicaBus + ?Sized,
        E: Fn(&[T], &mut Vec<u8>) -> Result<(), rmp_serde::encode::Error> + Send + 'static,
        F: Fn(BatchedStateSyncEvent<B>) + Send + Sync + 'static,
    {
        let (outbound_tx, outbound_rx) = if publishes_outbound {
            let (tx, rx) = mpsc::channel(policy.outbound_event_capacity.max(1));
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };
        let mut handle =
            Self::open_with_receiver(bus, topic, policy, outbound_rx, encode_batch, on_event)?;
        handle.outbound_tx = outbound_tx;
        Ok(handle)
    }

    /// Opens a batched handle consuming outbound events from a caller-owned
    /// `mpsc::Receiver<T>` (supporting two-phase channel creation / deferred
    /// ingress startup). Pass `None` for receive-only handles.
    pub fn open_with_receiver<R, E, F>(
        bus: &R,
        topic: impl Into<String>,
        policy: BatchPolicy,
        outbound_rx: Option<mpsc::Receiver<T>>,
        encode_batch: E,
        on_event: F,
    ) -> Result<Self, ReplicaBusError>
    where
        R: ReplicaBus + ?Sized,
        E: Fn(&[T], &mut Vec<u8>) -> Result<(), rmp_serde::encode::Error> + Send + 'static,
        F: Fn(BatchedStateSyncEvent<B>) + Send + Sync + 'static,
    {
        let rt = tokio::runtime::Handle::try_current().map_err(|_| ReplicaBusError::NoRuntime)?;
        let topic_name = topic.into();
        let on_event = Arc::new(on_event);

        let inline_topic = topic_name.clone();
        let inline_on_event = Arc::clone(&on_event);
        let decode_errors = AtomicU64::new(0);
        let inline_handler: InboundHandler = Arc::new(move |item| {
            dispatch_batched_inbound(
                &inline_topic,
                &decode_errors,
                inline_on_event.as_ref(),
                item,
            );
        });

        let (close_target, batch_publisher, cancel, inbound_task) = if let Some(async_pub) =
            bus.open_inline_async(&topic_name, Arc::clone(&inline_handler))?
        {
            let cancel = async_pub.cancellation_token().child_token();
            (
                CloseTarget::Async(Arc::clone(&async_pub)),
                BatchPublisher::Async(async_pub),
                cancel,
                None,
            )
        } else if let Some(publisher) = bus.open_inline(&topic_name, inline_handler)? {
            (
                CloseTarget::Sync(publisher.clone()),
                BatchPublisher::Sync(publisher),
                CancellationToken::new(),
                None,
            )
        } else {
            let (publisher, mut subscriber) = bus.open_channel(&topic_name)?.split();
            let cancel = CancellationToken::new();
            let sub_cancel = cancel.clone();
            let sub_topic = topic_name.clone();
            let sub_on_event = Arc::clone(&on_event);
            let task = rt.spawn(async move {
                let decode_errors = AtomicU64::new(0);
                loop {
                    let item = tokio::select! {
                        _ = sub_cancel.cancelled() => return,
                        item = subscriber.recv() => item,
                    };
                    let Some(item) = item else {
                        return;
                    };
                    dispatch_batched_inbound(
                        &sub_topic,
                        &decode_errors,
                        sub_on_event.as_ref(),
                        item,
                    );
                }
            });
            (
                CloseTarget::Sync(publisher.clone()),
                BatchPublisher::Sync(publisher),
                cancel,
                Some(task),
            )
        };

        let batcher_task = outbound_rx.map(|rx| {
            rt.spawn(run_batcher(
                batch_publisher,
                rx,
                policy,
                encode_batch,
                topic_name.clone(),
                cancel.clone(),
            ))
        });

        Ok(Self {
            outbound_tx: None,
            inner: Arc::new(BatchedInner {
                replica_id: bus.replica_id(),
                topic: topic_name,
                close_target,
                cancel,
                batcher_task: Mutex::new(batcher_task),
                inbound_task: Mutex::new(inbound_task),
            }),
            _marker: PhantomData,
        })
    }

    pub fn replica_id(&self) -> u64 {
        self.inner.replica_id
    }

    pub fn topic(&self) -> &str {
        &self.inner.topic
    }

    pub fn try_enqueue(&self, item: T) -> Result<(), ReplicaPublishError> {
        if self.inner.cancel.is_cancelled() {
            return Err(ReplicaPublishError::Closed);
        }
        let Some(tx) = &self.outbound_tx else {
            return Err(ReplicaPublishError::Closed);
        };
        tx.try_send(item).map_err(|err| match err {
            mpsc::error::TrySendError::Full(_) => ReplicaPublishError::Full,
            mpsc::error::TrySendError::Closed(_) => ReplicaPublishError::Closed,
        })
    }

    pub fn shutdown_now(&self) {
        self.inner.shutdown_now();
    }
}
