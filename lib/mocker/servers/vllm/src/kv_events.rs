// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Serves the Mocker's KV cache events and snapshots on vLLM's gRPC `KvEvents`
//! service while still publishing them to the ZMQ sink for legacy subscribers.

use tonic_v14 as tonic;

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::pin::Pin;
use std::sync::Mutex;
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
    Pin<Box<dyn Stream<Item = Result<pb::SubscribeKvEventsResponse, Status>> + Send>>;

#[derive(Clone)]
struct StoredBlock {
    hash: u64,
    parent_hash: Option<u64>,
    token_ids: Vec<u32>,
    block_size: u32,
    medium: Option<String>,
}

struct SnapshotState {
    batches: broadcast::Sender<pb::KvEventBatch>,
    next_sequence: u64,
    blocks: HashMap<u64, StoredBlock>,
    order: Vec<u64>,
    live: HashMap<(Option<String>, u64), usize>,
}

impl SnapshotState {
    fn new() -> Self {
        Self {
            batches: broadcast::channel(SUBSCRIBER_BACKLOG).0,
            next_sequence: 0,
            blocks: HashMap::new(),
            order: Vec::new(),
            live: HashMap::new(),
        }
    }
    fn apply(&mut self, event: &pb::KvCacheEvent) {
        use pb::kv_cache_event::Event;
        match event.event.as_ref() {
            Some(Event::BlockStored(stored)) => {
                let block_size = stored.block_size as usize;
                let parent = stored.parent_block_hash.as_ref().and_then(hash_u64);
                let mut prev = parent;
                for (i, h) in stored.block_hashes.iter().enumerate() {
                    let Some(hash) = hash_u64(h) else { continue };
                    if block_size > 0
                        && stored.token_ids.len() == block_size * stored.block_hashes.len()
                        && let Entry::Vacant(entry) = self.blocks.entry(hash)
                    {
                        let start = i * block_size;
                        entry.insert(StoredBlock {
                            hash,
                            parent_hash: prev,
                            token_ids: stored.token_ids[start..start + block_size].to_vec(),
                            block_size: stored.block_size,
                            medium: stored.medium.clone(),
                        });
                        self.order.push(hash);
                    }
                    *self.live.entry((stored.medium.clone(), hash)).or_insert(0) += 1;
                    prev = Some(hash);
                }
            }
            Some(Event::BlockRemoved(removed)) => {
                for h in &removed.block_hashes {
                    let Some(hash) = hash_u64(h) else { continue };
                    let key = (removed.medium.clone(), hash);
                    if let Some(count) = self.live.get_mut(&key) {
                        if *count <= 1 {
                            self.live.remove(&key);
                        } else {
                            *count -= 1;
                        }
                    }
                }
            }
            Some(Event::AllBlocksCleared(_)) => {
                self.live
                    .retain(|(medium, _), _| !matches!(medium.as_deref(), None | Some("GPU")));
            }
            None => {}
        }
    }

    /// Exports the live state in vLLM's 4-phase engine snapshot format:
    /// teaching stores -> token-less live residency stores -> teaching removals.
    fn export(&self) -> (u64, Vec<pb::KvCacheEvent>) {
        use pb::kv_cache_event::Event;

        let to_hash = |value: u64| pb::BlockHash {
            value: Some(pb::block_hash::Value::UnsignedValue(value)),
        };
        let mut events = Vec::new();
        let mut taught: Vec<(&StoredBlock, Option<String>)> = Vec::new();
        for &h in &self.order {
            let Some(block) = self.blocks.get(&h) else {
                continue;
            };
            let is_live = self.live.keys().any(|(_, live_h)| *live_h == h);
            if !is_live {
                continue;
            }
            let teach_medium = block.medium.clone();
            events.push(pb::KvCacheEvent {
                event: Some(Event::BlockStored(pb::BlockStored {
                    block_hashes: vec![to_hash(block.hash)],
                    parent_block_hash: block.parent_hash.map(to_hash),
                    token_ids: block.token_ids.clone(),
                    block_size: block.block_size,
                    medium: teach_medium.clone(),
                    group_idx: Some(0),
                    ..Default::default()
                })),
            });
            taught.push((block, teach_medium));
        }

        for ((medium, h), &count) in &self.live {
            if !self.blocks.contains_key(h) {
                continue;
            }
            for _ in 0..count {
                events.push(pb::KvCacheEvent {
                    event: Some(Event::BlockStored(pb::BlockStored {
                        block_hashes: vec![to_hash(*h)],
                        parent_block_hash: None,
                        token_ids: Vec::new(),
                        block_size: 0,
                        medium: medium.clone(),
                        group_idx: Some(0),
                        ..Default::default()
                    })),
                });
            }
        }

        for (block, teach_medium) in taught {
            events.push(pb::KvCacheEvent {
                event: Some(Event::BlockRemoved(pb::BlockRemoved {
                    block_hashes: vec![to_hash(block.hash)],
                    medium: teach_medium,
                    group_idx: Some(0),
                    ..Default::default()
                })),
            });
        }

        (self.next_sequence, events)
    }
}

fn hash_u64(hash: &pb::BlockHash) -> Option<u64> {
    match hash.value {
        Some(pb::block_hash::Value::UnsignedValue(v)) => Some(v),
        Some(pb::block_hash::Value::SignedValue(v)) => Some(v.cast_unsigned()),
        _ => None,
    }
}

pub(crate) struct KvEventStream {
    zmq: ZmqKvEventSink,
    state: Mutex<SnapshotState>,
    dp_rank: u32,
    block_size: u32,
}

impl KvEventStream {
    pub(crate) fn new(zmq: ZmqKvEventSink, dp_rank: u32, block_size: u32) -> Self {
        Self {
            zmq,
            state: Mutex::new(SnapshotState::new()),
            dp_rank,
            block_size,
        }
    }

    pub(crate) fn subscribe(
        &self,
        request: pb::SubscribeKvEventsRequest,
    ) -> Result<KvEventResponses, Status> {
        use pb::subscribe_kv_events_request::Start;
        use pb::subscribe_kv_events_response::Item;

        if request.data_parallel_rank != self.dp_rank {
            return Err(Status::invalid_argument(format!(
                "data_parallel_rank {} is not served",
                request.data_parallel_rank
            )));
        }
        let with_snapshot = matches!(request.start, Some(Start::Snapshot(_)));
        let (snapshot, mut batches) = {
            let state = self.state.lock().unwrap();
            let snapshot = with_snapshot.then(|| state.export());
            let batches = state.batches.subscribe();
            (snapshot, batches)
        };
        Ok(Box::pin(async_stream::stream! {
            let mut strict_seq = if let Some((next_sequence_number, events)) = snapshot {
                if !events.is_empty() {
                    yield Ok(pb::SubscribeKvEventsResponse {
                        item: Some(Item::SnapshotBlocks(pb::KvSnapshotBlocks { events })),
                    });
                }
                yield Ok(pb::SubscribeKvEventsResponse {
                    item: Some(Item::SnapshotEnd(pb::KvSnapshotEnd {
                        next_sequence_number,
                        complete: true,
                    })),
                });
                Some(next_sequence_number)
            } else {
                None
            };
            loop {
                match batches.recv().await {
                    Ok(batch) => {
                        if let Some(expected) = &mut strict_seq {
                            if batch.sequence_number < *expected {
                                continue;
                            }
                            if batch.sequence_number > *expected {
                                yield Err(Status::data_loss("KV event sequence gap"));
                                break;
                            }
                            *expected = batch.sequence_number.saturating_add(1);
                        }
                        yield Ok(pb::SubscribeKvEventsResponse {
                            item: Some(Item::Batch(batch)),
                        });
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) if strict_seq.is_some() => {
                        yield Err(Status::data_loss("KV event subscriber lagged"));
                        break;
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        }))
    }

    /// Ends every subscriber's stream, simulating a lost gRPC stream.
    pub(crate) fn drop_subscribers(&self) {
        self.state.lock().unwrap().batches = broadcast::channel(SUBSCRIBER_BACKLOG).0;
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
        let mut state = self.state.lock().unwrap();
        let sequence_number = state.next_sequence;
        state.next_sequence += 1;
        for event in &events {
            state.apply(event);
        }
        let _ = state.batches.send(pb::KvEventBatch {
            sequence_number,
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
