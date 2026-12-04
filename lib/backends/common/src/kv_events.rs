// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared gRPC KV event translation: engine batches in from an engine's
//! `KvEvents` stream, Dynamo events out through `KvEventPublisher`'s push input.

use tonic_v14 as tonic;

use std::sync::Arc;
use std::time::Duration;

use dynamo_kv_events::zmq_wire::{KvEventBatch, ZmqEventNormalizer};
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

/// Opens one rank's `SubscribeKvEvents` stream.
pub type Subscribe =
    Box<dyn FnMut() -> BoxFuture<'static, Result<KvBatchStream, tonic::Status>> + Send>;

/// Opens one gRPC stream per rank and returns push [`KvEventSource`]s that
/// normalize and forward each batch through [`KvEventPublisher`].
///
/// Returns `Ok(None)` when `subscriptions` is empty or the engine has no
/// `KvEvents` service (`UNIMPLEMENTED`), so the caller can fall back to ZMQ.
/// Returns `Ok(Some(Vec::new()))` when the engine cannot serve KV events
/// (`FAILED_PRECONDITION`).
pub async fn grpc_kv_event_sources(
    subscriptions: impl IntoIterator<Item = (u32, Subscribe)>,
    image_token_id: Option<u32>,
    cancel: CancellationToken,
) -> Result<Option<Vec<KvEventSource>>, DynamoError> {
    let mut opened = Vec::new();
    for (dp_rank, mut subscribe) in subscriptions {
        match subscribe().await {
            Ok(stream) => opened.push((dp_rank, stream, subscribe)),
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
        .map(|(dp_rank, stream, resubscribe)| {
            let cancel = cancel.child_token();
            KvEventSource::Push {
                dp_rank,
                on_ready: Box::new(move |publisher| {
                    let translator = Translator::new(publisher.clone(), dp_rank, image_token_id);
                    let feed = tokio::spawn(
                        cancel.run_until_cancelled_owned(translator.run(stream, resubscribe)),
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

/// Resubscribes, at once unless `wait`; returns `None` once the engine stops serving KV events.
async fn resubscribed(
    subscribe: &mut Subscribe,
    dp_rank: u32,
    mut wait: bool,
) -> Option<KvBatchStream> {
    loop {
        if wait {
            tokio::time::sleep(RESUBSCRIBE_DELAY).await;
        }
        wait = true;
        match subscribe().await {
            Ok(stream) => return Some(stream),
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

/// Normalizes and pushes each batch for one rank's gRPC KV event stream.
struct Translator {
    publisher: Arc<KvEventPublisher>,
    normalizer: ZmqEventNormalizer,
    worker: WorkerWithDpRank,
    last_sequence: Option<u64>,
}

impl Translator {
    fn new(publisher: Arc<KvEventPublisher>, dp_rank: u32, image_token_id: Option<u32>) -> Self {
        Self {
            normalizer: ZmqEventNormalizer::new(publisher.kv_block_size())
                .with_image_token_id(image_token_id),
            worker: WorkerWithDpRank::new(publisher.worker_id(), dp_rank),
            last_sequence: None,
            publisher,
        }
    }

    async fn run(mut self, mut stream: KvBatchStream, mut resubscribe: Subscribe) {
        let dp_rank = self.worker.dp_rank;
        tracing::info!(dp_rank, "KV events over gRPC");
        let mut delivered = false;
        loop {
            match stream.next().await {
                Some(Ok((sequence, batch))) => {
                    delivered = true;
                    if !self.publish(sequence, batch) {
                        return;
                    }
                }
                Some(Err(error)) => {
                    tracing::warn!(dp_rank, %error, "Failed to decode KV event batch");
                }
                None => {
                    tracing::warn!(dp_rank, "KV event stream ended; resubscribing");
                    // A stream that ended before its first batch is not reopened at once.
                    let Some(reopened) = resubscribed(&mut resubscribe, dp_rank, !delivered).await
                    else {
                        return;
                    };
                    stream = reopened;
                    delivered = false;
                }
            }
        }
    }

    fn publish(&mut self, sequence: u64, batch: KvEventBatch) -> bool {
        let dp_rank = self.worker.dp_rank;
        if batch.data_parallel_rank.map(i32::cast_unsigned) != Some(dp_rank) {
            tracing::warn!(
                dp_rank,
                batch_rank = ?batch.data_parallel_rank,
                "Ignoring mismatched KV source rank"
            );
            return true;
        }
        if self
            .last_sequence
            .replace(sequence)
            .is_some_and(|previous| previous.checked_add(1) != Some(sequence))
        {
            tracing::warn!(
                source_cursor = sequence,
                dp_rank,
                "KV event sequence discontinuity"
            );
        }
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
