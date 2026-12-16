// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Serves the Mocker's KV cache events on vLLM's gRPC `KvEvents` stream while
//! still publishing them to the ZMQ sink for legacy subscribers.

use tonic_v14 as tonic;

use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use dynamo_kv_events::event::KvCacheEventData;
use dynamo_mocker::common::protocols::{RawKvEvent, RawKvEventSink};
use dynamo_mocker::services::zmq_events::ZmqKvEventSink;
use dynamo_vllm::proto as pb;
use futures::Stream;
use tokio::sync::broadcast;
use tonic::Status;

const SUBSCRIBER_BACKLOG: usize = 4096;

pub(crate) type KvEventResponses =
    Pin<Box<dyn Stream<Item = Result<pb::KvEventBatch, Status>> + Send>>;

pub(crate) struct KvEventStream {
    zmq: ZmqKvEventSink,
    batches: broadcast::Sender<pb::KvEventBatch>,
    next_sequence: AtomicU64,
    dp_rank: u32,
    block_size: u32,
}

impl KvEventStream {
    pub(crate) fn new(zmq: ZmqKvEventSink, dp_rank: u32, block_size: u32) -> Self {
        Self {
            zmq,
            batches: broadcast::channel(SUBSCRIBER_BACKLOG).0,
            next_sequence: AtomicU64::new(0),
            dp_rank,
            block_size,
        }
    }

    pub(crate) fn subscribe(
        &self,
        request: pb::SubscribeKvEventsRequest,
    ) -> Result<KvEventResponses, Status> {
        if request.data_parallel_rank != self.dp_rank {
            return Err(Status::invalid_argument(format!(
                "data_parallel_rank {} is not served",
                request.data_parallel_rank
            )));
        }
        let mut batches = self.batches.subscribe();
        Ok(Box::pin(async_stream::stream! {
            loop {
                match batches.recv().await {
                    Ok(batch) => yield Ok(batch),
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        }))
    }

    /// A prefix cache reset's event, which the Mocker's ZMQ format lacks.
    pub(crate) fn publish_all_blocks_cleared(&self) {
        use pb::kv_cache_event::Event;
        let cleared = Event::AllBlocksCleared(pb::AllBlocksCleared {});
        self.send(vec![pb::KvCacheEvent {
            event: Some(cleared),
        }]);
    }

    fn send(&self, events: Vec<pb::KvCacheEvent>) {
        if events.is_empty() {
            return;
        }
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        let _ = self.batches.send(pb::KvEventBatch {
            sequence_number: self.next_sequence.fetch_add(1, Ordering::Relaxed),
            ts,
            data_parallel_rank: Some(self.dp_rank),
            events,
        });
    }
}

impl RawKvEventSink for KvEventStream {
    fn publish(&self, event: RawKvEvent) -> anyhow::Result<()> {
        self.publish_batch(vec![event])
    }

    fn publish_batch(&self, events: Vec<RawKvEvent>) -> anyhow::Result<()> {
        let block_size = self.block_size;
        self.send(
            events
                .iter()
                .map(|event| kv_event(event, block_size))
                .collect(),
        );
        self.zmq.publish_batch(events)
    }
}

/// The fields the Mocker's ZMQ sink publishes for the same event.
fn kv_event(raw: &RawKvEvent, block_size: u32) -> pb::KvCacheEvent {
    use pb::kv_cache_event::Event;
    let hash = |value: u64| pb::BlockHash {
        value: Some(pb::block_hash::Value::UnsignedValue(value)),
    };
    let medium = raw.storage_tier.to_kv_medium().map(str::to_string);
    let event = match &raw.event.data {
        KvCacheEventData::Stored(data) => Event::BlockStored(pb::BlockStored {
            block_hashes: data
                .blocks
                .iter()
                .map(|block| hash(block.block_hash.0))
                .collect(),
            parent_block_hash: data.parent_hash.map(|parent| hash(parent.0)),
            token_ids: raw
                .block_token_ids
                .iter()
                .flatten()
                .flatten()
                .copied()
                .collect(),
            block_size,
            medium,
            group_idx: Some(0),
            session_id: raw.session_id.clone(),
            ..Default::default()
        }),
        KvCacheEventData::Removed(data) => Event::BlockRemoved(pb::BlockRemoved {
            block_hashes: data
                .block_hashes
                .iter()
                .map(|block| hash(block.0))
                .collect(),
            medium,
            group_idx: Some(0),
            ..Default::default()
        }),
        KvCacheEventData::Cleared => Event::AllBlocksCleared(pb::AllBlocksCleared {}),
    };
    pb::KvCacheEvent { event: Some(event) }
}
