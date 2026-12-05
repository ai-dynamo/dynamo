// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared gRPC KV event translation: engine batches in from an engine's
//! `KvEvents` stream, Dynamo events out through `KvEventPublisher`'s push input.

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

/// One engine batch with its sequence number, or why it could not be decoded.
pub type KvBatch = anyhow::Result<(u64, KvEventBatch)>;

/// Engine batches; the stream continues after a batch that could not be decoded.
pub type KvBatchStream = BoxStream<'static, KvBatch>;

/// What `GetKvSnapshot` returned for one rank.
pub struct KvSnapshot {
    /// The stores that recreate the blocks the engine holds, parents first.
    pub stores: Vec<RawKvEvent>,
    /// The sequence number of the first batch the snapshot does not include.
    pub next_sequence: u64,
    /// False when the engine missed KV events, so blocks may be missing or stale.
    pub is_complete: bool,
}

/// Opens one rank's `SubscribeKvEvents` stream; resolves once the engine has accepted it.
pub type Subscribe =
    Box<dyn FnMut() -> BoxFuture<'static, Result<KvBatchStream, tonic::Status>> + Send>;

/// Calls one rank's `GetKvSnapshot`.
pub type GetSnapshot =
    Box<dyn FnMut() -> BoxFuture<'static, Result<KvSnapshot, tonic::Status>> + Send>;

/// One rank's `KvEvents` calls.
pub struct KvEventCalls {
    pub subscribe: Subscribe,
    pub snapshot: GetSnapshot,
}

/// Opens one gRPC stream per rank, with a snapshot of the rank's cache when the
/// engine serves one, and returns push [`KvEventSource`]s that normalize and
/// forward each batch through [`KvEventPublisher`].
///
/// Returns `Ok(None)` when `calls` is empty or the engine has no `KvEvents`
/// service (`UNIMPLEMENTED`), so the caller can fall back to ZMQ.
/// Returns `Ok(Some(Vec::new()))` when the engine cannot serve KV events
/// (`FAILED_PRECONDITION`).
pub async fn grpc_kv_event_sources(
    calls: impl IntoIterator<Item = (u32, KvEventCalls)>,
    image_token_id: Option<u32>,
    cancel: CancellationToken,
) -> Result<Option<Vec<KvEventSource>>, DynamoError> {
    let mut opened = Vec::new();
    for (dp_rank, mut calls) in calls {
        match open(&mut calls, dp_rank).await {
            Ok((snapshot, stream)) => opened.push((dp_rank, snapshot, stream, calls)),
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
        .map(|(dp_rank, snapshot, stream, calls)| {
            let cancel = cancel.child_token();
            let mut snapshot = Some(snapshot);
            KvEventSource::Push {
                dp_rank,
                on_ready: Box::new(move |publisher| {
                    let mut translator =
                        Translator::new(publisher.clone(), dp_rank, image_token_id);
                    // Before the worker registers: a router's first query must find these blocks.
                    if let Some(snapshot) = snapshot.take() {
                        translator.load(snapshot, false);
                    }
                    let feed = tokio::spawn(
                        cancel.run_until_cancelled_owned(translator.run(stream, calls)),
                    );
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

/// Opens the rank's stream, then takes a snapshot of its cache: an engine's
/// snapshot holds every batch it sent a subscriber before the call, so the
/// stream has every later one.
async fn open(
    calls: &mut KvEventCalls,
    dp_rank: u32,
) -> Result<(SnapshotOutcome, KvBatchStream), tonic::Status> {
    let batches = (calls.subscribe)().await?;
    let snapshot = match (calls.snapshot)().await {
        Ok(snapshot) => {
            if !snapshot.is_complete {
                tracing::warn!(dp_rank, "The engine's KV snapshot is incomplete");
            }
            SnapshotOutcome::Loaded(snapshot)
        }
        Err(status) if status.code() == tonic::Code::Unimplemented => {
            tracing::info!(dp_rank, %status, "The engine serves no KV snapshot");
            SnapshotOutcome::Unavailable
        }
        Err(status) if status.code() == tonic::Code::FailedPrecondition => {
            tracing::warn!(
                dp_rank,
                %status,
                "The engine keeps no KV snapshot, so a restarted sidecar cannot reload its KV \
                 blocks; set \"grpc_snapshot\": true in the engine's --kv-events-config"
            );
            SnapshotOutcome::Unavailable
        }
        Err(status) => {
            tracing::warn!(dp_rank, %status, "KV snapshot failed; continuing without it");
            SnapshotOutcome::Failed
        }
    };
    let batches = match &snapshot {
        SnapshotOutcome::Loaded(snapshot) => {
            let next = snapshot.next_sequence;
            // The batches the stream delivered while the snapshot was taken are in the snapshot.
            let is_in_snapshot =
                move |batch: &KvBatch| matches!(batch, Ok((sequence, _)) if *sequence < next);
            batches
                .filter(move |batch| future::ready(!is_in_snapshot(batch)))
                .boxed()
        }
        SnapshotOutcome::Unavailable | SnapshotOutcome::Failed => batches,
    };
    Ok((snapshot, batches))
}

/// Maps a `SubscribeKvEvents` gRPC response stream into engine batches.
pub fn grpc_batches<T: Send + 'static>(
    stream: tonic::Streaming<T>,
    batch: fn(T) -> KvBatch,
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
        .boxed()
}

/// One response of a `GetKvSnapshot` stream.
pub enum KvSnapshotItem {
    Stores(Vec<RawKvEvent>),
    /// The last response; see [`KvSnapshot`].
    End {
        next_sequence: u64,
        is_complete: bool,
    },
}

/// A `GetKvSnapshot` response stream as a snapshot; `item` is `None` for a
/// response without an item. A stream that ends without its end is an error.
pub async fn grpc_snapshot<T>(
    mut responses: tonic::Streaming<T>,
    item: fn(T) -> Option<anyhow::Result<KvSnapshotItem>>,
) -> Result<KvSnapshot, tonic::Status> {
    let mut stores = Vec::new();
    while let Some(response) = responses.message().await? {
        match item(response).transpose() {
            Ok(Some(KvSnapshotItem::Stores(more))) => stores.extend(more),
            Ok(Some(KvSnapshotItem::End {
                next_sequence,
                is_complete,
            })) => {
                return Ok(KvSnapshot {
                    stores,
                    next_sequence,
                    is_complete,
                });
            }
            Ok(None) => {}
            Err(error) => return Err(tonic::Status::internal(format!("{error:#}"))),
        }
    }
    Err(tonic::Status::internal("the KV snapshot has no end"))
}

/// Normalizes and pushes each batch for one rank's gRPC KV event stream.
struct Translator {
    publisher: Arc<KvEventPublisher>,
    normalizer: ZmqEventNormalizer,
    worker: WorkerWithDpRank,
    /// The sequence number the next batch must have, once known.
    next_sequence: Option<u64>,
    /// Whether the engine can serve snapshots (false only on UNIMPLEMENTED / FAILED_PRECONDITION).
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

    async fn run(mut self, mut stream: KvBatchStream, mut calls: KvEventCalls) {
        let dp_rank = self.worker.dp_rank;
        tracing::info!(dp_rank, "KV events over gRPC");
        let mut delivered = false;
        loop {
            let is_lost = match stream.next().await {
                Some(Ok((_, batch)))
                    if batch.data_parallel_rank.map(i32::cast_unsigned) != Some(dp_rank) =>
                {
                    tracing::warn!(
                        dp_rank,
                        batch_rank = ?batch.data_parallel_rank,
                        "Ignoring mismatched KV source rank"
                    );
                    false
                }
                Some(Ok((sequence, batch))) => {
                    let is_next = self.next_sequence.is_none_or(|next| next == sequence);
                    self.next_sequence = sequence.checked_add(1);
                    if !is_next {
                        tracing::warn!(
                            source_cursor = sequence,
                            dp_rank,
                            "KV event sequence discontinuity"
                        );
                    }
                    if !self.publish(batch) {
                        return;
                    }
                    delivered = true;
                    // When snapshots are supported, a stream that skips a batch is lost, like one that ends.
                    !is_next && self.has_snapshot_support
                }
                Some(Err(error)) => {
                    tracing::warn!(dp_rank, %error, "Failed to decode KV event batch");
                    // Its sequence number is unknown, so the next batch is not checked against it.
                    self.next_sequence = None;
                    false
                }
                None => true,
            };
            if !is_lost {
                continue;
            }
            tracing::warn!(dp_rank, "KV event stream lost; reopening it");
            // At once only after a delivered batch and with no snapshot to reload: reloads are spaced.
            let needs_wait = !delivered || self.has_snapshot_support;
            let Some(reopened) = self.reopen(&mut calls, needs_wait).await else {
                return;
            };
            stream = reopened;
            delivered = false;
        }
    }

    /// Reopens a lost stream, at once unless `needs_wait`, and replaces what the
    /// worker holds with the engine's snapshot when it serves one. `None` once
    /// the engine serves no KV events or the publisher has stopped.
    async fn reopen(
        &mut self,
        calls: &mut KvEventCalls,
        mut needs_wait: bool,
    ) -> Option<KvBatchStream> {
        let dp_rank = self.worker.dp_rank;
        loop {
            if needs_wait {
                tokio::time::sleep(RESUBSCRIBE_DELAY).await;
            }
            needs_wait = true;
            match open(calls, dp_rank).await {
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

    /// Publishes a newly opened stream's snapshot, if it has one, after a clear of
    /// the worker's blocks when `needs_clear`. False once the publisher has stopped.
    fn load(&mut self, snapshot: SnapshotOutcome, needs_clear: bool) -> bool {
        let snapshot = match snapshot {
            SnapshotOutcome::Loaded(snapshot) => {
                self.next_sequence = Some(snapshot.next_sequence);
                self.has_snapshot_support = true;
                snapshot
            }
            SnapshotOutcome::Unavailable => {
                self.next_sequence = None;
                self.has_snapshot_support = false;
                return true;
            }
            SnapshotOutcome::Failed => {
                self.next_sequence = None;
                self.has_snapshot_support = true;
                return true;
            }
        };
        let blocks = snapshot.stores.iter().map(|store| match store {
            RawKvEvent::BlockStored { block_hashes, .. } => block_hashes.len(),
            _ => 0,
        });
        tracing::info!(
            dp_rank = self.worker.dp_rank,
            blocks = blocks.sum::<usize>(),
            next_sequence = snapshot.next_sequence,
            "Loading the engine's KV snapshot"
        );
        let clear = needs_clear.then_some(RawKvEvent::AllBlocksCleared { ownership: None });
        let events = clear.into_iter().chain(snapshot.stores).collect();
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
        let events = events
            .into_iter()
            .map(|event| (event.event, event.placement.tier, event.session_id))
            .collect();
        self.publisher
            .publish_batch_with_session_ids(events)
            .is_ok()
    }
}
