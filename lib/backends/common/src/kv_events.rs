// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared gRPC KV event translation: unified `SubscribeKvEvents(start.snapshot)`
//! streams in from an engine, Dynamo events out through `KvEventPublisher`'s push input.

use tonic_v14 as tonic;

use std::sync::Arc;
use std::time::Duration;

use dynamo_kv_events::zmq_wire::{KvEventBatch, RawKvEvent, ZmqEventNormalizer};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use futures::future::{self, BoxFuture};
use futures::stream::{BoxStream, StreamExt};
use tokio_util::sync::CancellationToken;

use crate::kv_publisher::KvEventPublisher;
use crate::kv_publisher::zmq_listener::normalize_batch;
use crate::transport::v14::status_to_dynamo;
use crate::{DynamoError, KvEventSource};

#[cfg(test)]
mod tests;

const RESUBSCRIBE_DELAY: Duration = Duration::from_secs(1);

/// One live engine batch with its sequence number.
pub struct SequencedKvBatch {
    pub sequence: u64,
    pub batch: KvEventBatch,
}

/// One engine batch, or why it could not be decoded.
pub type KvBatch = anyhow::Result<SequencedKvBatch>;

/// Engine batches; the stream continues after a batch that could not be decoded.
pub type KvBatchStream = BoxStream<'static, KvBatch>;

/// Decoded engine snapshot for one rank, collected from `SnapshotBlocks`..`SnapshotEnd`.
pub struct KvSnapshot {
    /// Ordered events (parents first) recreating live cached blocks across tiers.
    pub events: Vec<RawKvEvent>,
    /// First live sequence number not included in the snapshot.
    pub next_sequence: u64,
    /// False when the engine reported the snapshot may omit cached blocks.
    pub complete: bool,
}

/// Opens one rank's `SubscribeKvEvents` stream. When `with_snapshot` is true,
/// the opener requests `start.snapshot`, reads through `SnapshotEnd`, and
/// returns `(Some(snapshot), live_stream)` on the same continuing gRPC stream.
pub type Subscribe = Box<
    dyn FnMut(
            bool,
        )
            -> BoxFuture<'static, Result<(Option<KvSnapshot>, KvBatchStream), tonic::Status>>
        + Send,
>;

/// One rank's `KvEvents` subscription opener and advertised snapshot capability.
pub struct KvEventSubscription {
    pub subscribe: Subscribe,
    pub has_snapshot: bool,
}

/// Opens one gRPC stream per rank, starting from a snapshot when the engine
/// advertises `grpc_snapshot`, and returns push [`KvEventSource`]s that
/// normalize and forward each batch through [`KvEventPublisher`].
///
/// Returns `Ok(None)` when `subscriptions` is empty or the engine has no
/// `KvEvents` service (`UNIMPLEMENTED`), so the caller can fall back to ZMQ.
/// Returns `Ok(Some(Vec::new()))` when the engine cannot serve KV events
/// (`FAILED_PRECONDITION`).
pub async fn grpc_kv_event_sources(
    subscriptions: impl IntoIterator<Item = (u32, KvEventSubscription)>,
    image_token_id: Option<u32>,
    cancel: CancellationToken,
) -> Result<Option<Vec<KvEventSource>>, DynamoError> {
    let mut opened = Vec::new();
    for (dp_rank, mut sub) in subscriptions {
        match open(&mut sub, dp_rank, false).await {
            Ok((snapshot, stream)) => opened.push((dp_rank, snapshot, stream, sub)),
            Err(status) if status.code() == tonic::Code::Unimplemented => return Ok(None),
            Err(status) if status.code() == tonic::Code::FailedPrecondition => {
                tracing::warn!(
                    dp_rank,
                    %status,
                    "The engine advertises KV events but cannot serve them; KV events are off"
                );
                return Ok(Some(Vec::new()));
            }
            Err(status) => return Err(status_to_dynamo("SubscribeKvEvents", status)),
        }
    }
    if opened.is_empty() {
        return Ok(None);
    }
    let sources = opened
        .into_iter()
        .map(|(dp_rank, snapshot, stream, sub)| {
            let cancel = cancel.child_token();
            let mut snapshot = Some(snapshot);
            KvEventSource::Push {
                dp_rank,
                on_ready: Box::new(move |publisher| {
                    let mut translator =
                        Translator::new(publisher.clone(), dp_rank, image_token_id);
                    // Load before worker registration so a router's first query finds these blocks.
                    if let Some(snapshot) = snapshot.take() {
                        translator.load(snapshot, false);
                    }
                    let feed =
                        tokio::spawn(cancel.run_until_cancelled_owned(translator.run(stream, sub)));
                    tokio::spawn(async move {
                        // A feed that stops by itself stops its publisher, as the ZMQ listener does.
                        if !matches!(feed.await, Ok(None)) {
                            let _ = publisher.stop_and_wait().await;
                        }
                    });
                    Ok(())
                }),
            }
        })
        .collect();
    Ok(Some(sources))
}

enum SnapshotOutcome {
    Loaded(KvSnapshot),
    Unavailable,
    Failed,
}

async fn open(
    sub: &mut KvEventSubscription,
    dp_rank: u32,
    is_reopen: bool,
) -> Result<(SnapshotOutcome, KvBatchStream), tonic::Status> {
    if !sub.has_snapshot {
        let (_, stream) = (sub.subscribe)(false).await?;
        return Ok((SnapshotOutcome::Unavailable, stream));
    }
    match (sub.subscribe)(true).await {
        Ok((Some(snapshot), stream)) => Ok((SnapshotOutcome::Loaded(snapshot), stream)),
        Ok((None, stream)) => Ok((SnapshotOutcome::Unavailable, stream)),
        Err(status) if status.code() == tonic::Code::Unimplemented => Err(status),
        Err(status) if status.code() == tonic::Code::FailedPrecondition => {
            tracing::warn!(
                dp_rank,
                %status,
                "The engine keeps no KV snapshot, so a restarted sidecar cannot reload its KV \
                 blocks; falling back to live KV events"
            );
            sub.has_snapshot = false;
            let (_, stream) = (sub.subscribe)(false).await?;
            Ok((SnapshotOutcome::Unavailable, stream))
        }
        Err(status) if is_reopen && status.code() == tonic::Code::DataLoss => Err(status),
        Err(status) => {
            tracing::warn!(dp_rank, %status, "KV snapshot failed; continuing with live stream");
            let (_, stream) = (sub.subscribe)(false).await?;
            Ok((SnapshotOutcome::Failed, stream))
        }
    }
}

/// Maps a `SubscribeKvEvents` gRPC response stream into live engine batches,
/// ending the stream on any gRPC status (including `DATA_LOSS`) so the
/// translator clears and reopens with a fresh snapshot.
pub fn grpc_batches<T: Send + 'static>(
    stream: tonic::Streaming<T>,
    batch: fn(T) -> Option<KvBatch>,
) -> KvBatchStream {
    stream
        .scan((), move |_, response| {
            future::ready(match response {
                Ok(response) => Some(batch(response)),
                Err(status) => {
                    tracing::warn!(%status, "KV event stream failed");
                    None
                }
            })
        })
        .filter_map(future::ready)
        .boxed()
}

/// Normalizes and pushes each batch for one rank's gRPC KV event stream.
struct Translator {
    publisher: Arc<KvEventPublisher>,
    normalizer: ZmqEventNormalizer,
    worker: WorkerWithDpRank,
    next_sequence: Option<u64>,
    has_snapshot_support: bool,
}

impl Translator {
    fn new(publisher: Arc<KvEventPublisher>, dp_rank: u32, image_token_id: Option<u32>) -> Self {
        Self {
            normalizer: ZmqEventNormalizer::new(publisher.kv_block_size())
                .with_image_token_id(image_token_id),
            worker: WorkerWithDpRank::new(publisher.worker_id(), dp_rank),
            next_sequence: None,
            has_snapshot_support: false,
            publisher,
        }
    }

    async fn run(mut self, mut stream: KvBatchStream, mut sub: KvEventSubscription) {
        let dp_rank = self.worker.dp_rank;
        tracing::info!(dp_rank, "KV events over gRPC");
        let mut is_delivered = false;
        loop {
            let is_lost = match stream.next().await {
                Some(Ok(SequencedKvBatch { batch, .. }))
                    if batch.data_parallel_rank.map(i32::cast_unsigned) != Some(dp_rank) =>
                {
                    tracing::warn!(
                        dp_rank,
                        batch_rank = ?batch.data_parallel_rank,
                        "Ignoring mismatched KV source rank"
                    );
                    false
                }
                Some(Ok(SequencedKvBatch { sequence, batch })) => {
                    let is_next = self.next_sequence.is_none_or(|next| next == sequence);
                    self.next_sequence = sequence.checked_add(1);
                    if !is_next {
                        tracing::warn!(
                            source_cursor = sequence,
                            dp_rank,
                            "KV event sequence discontinuity"
                        );
                    }
                    if !is_next && self.has_snapshot_support {
                        true
                    } else {
                        is_delivered = true;
                        if !batch.events.is_empty() && !self.publish(batch) {
                            return;
                        }
                        false
                    }
                }
                Some(Err(error)) => {
                    tracing::warn!(dp_rank, %error, "Failed to decode KV event batch");
                    self.next_sequence = None;
                    false
                }
                None => true,
            };
            if !is_lost {
                continue;
            }
            tracing::warn!(dp_rank, "KV event stream lost; reopening it");
            let Some(reopened) = self.reopen(&mut sub, !is_delivered).await else {
                return;
            };
            stream = reopened;
            is_delivered = false;
        }
    }

    async fn reopen(
        &mut self,
        sub: &mut KvEventSubscription,
        mut needs_wait: bool,
    ) -> Option<KvBatchStream> {
        let dp_rank = self.worker.dp_rank;
        loop {
            if needs_wait {
                tokio::time::sleep(RESUBSCRIBE_DELAY).await;
            }
            needs_wait = true;
            match open(sub, dp_rank, true).await {
                Ok((snapshot, stream)) => return self.load(snapshot, true).then_some(stream),
                Err(status)
                    if matches!(
                        status.code(),
                        tonic::Code::Unimplemented | tonic::Code::FailedPrecondition
                    ) =>
                {
                    tracing::warn!(dp_rank, %status, "The engine stopped serving KV events");
                    return None;
                }
                Err(status) => {
                    tracing::warn!(dp_rank, %status, "KV event subscription failed; retrying");
                }
            }
        }
    }

    /// Publishes a newly opened stream's snapshot, clearing existing blocks first when `needs_clear`.
    fn load(&mut self, snapshot: SnapshotOutcome, needs_clear: bool) -> bool {
        let (snapshot_events, next_sequence, complete) = match snapshot {
            SnapshotOutcome::Loaded(KvSnapshot {
                events,
                next_sequence,
                complete,
            }) => {
                self.next_sequence = Some(next_sequence);
                self.has_snapshot_support = true;
                (events, next_sequence, complete)
            }
            SnapshotOutcome::Unavailable => {
                self.next_sequence = None;
                self.has_snapshot_support = false;
                return true;
            }
            SnapshotOutcome::Failed => {
                self.next_sequence = None;
                self.has_snapshot_support = true;
                if needs_clear {
                    return self.publish(KvEventBatch {
                        ts: 0.0,
                        events: vec![RawKvEvent::AllBlocksCleared { ownership: None }],
                        data_parallel_rank: Some(self.worker.dp_rank.cast_signed()),
                    });
                }
                return true;
            }
        };
        let blocks: usize = snapshot_events
            .iter()
            .map(|event| match event {
                RawKvEvent::BlockStored { block_hashes, .. } => block_hashes.len(),
                _ => 0,
            })
            .sum();
        tracing::info!(
            dp_rank = self.worker.dp_rank,
            blocks,
            events = snapshot_events.len(),
            next_sequence,
            complete,
            "Loading the engine's KV snapshot"
        );
        let clear = needs_clear.then_some(RawKvEvent::AllBlocksCleared { ownership: None });
        let events: Vec<RawKvEvent> = clear.into_iter().chain(snapshot_events).collect();
        if events.is_empty() {
            return true;
        }
        self.publish(KvEventBatch {
            ts: 0.0,
            events,
            data_parallel_rank: Some(self.worker.dp_rank.cast_signed()),
        })
    }

    fn publish(&mut self, batch: KvEventBatch) -> bool {
        let mut events = Vec::new();
        normalize_batch(
            batch,
            &mut self.normalizer,
            self.worker,
            || self.publisher.next_event_id(),
            &mut events,
        );
        if events.is_empty() {
            return true;
        }
        let events = events
            .into_iter()
            .map(|event| (event.event, event.placement.tier, event.session_id))
            .collect();
        self.publisher
            .publish_batch_with_session_ids(events)
            .is_ok()
    }
}
