// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Serves the Mocker's KV cache events and snapshots on vLLM's gRPC `KvEvents`
//! service while still publishing them to the ZMQ sink for legacy subscribers.

use tonic_v14 as tonic;

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use dynamo_kv_events::event::{KvCacheEvent, KvCacheEventData, KvCacheStoreData};
use dynamo_mocker::common::protocols::{RawKvEvent, RawKvEventSink};
use dynamo_mocker::services::zmq_events::ZmqKvEventSink;
use dynamo_vllm::proto as pb;
use futures::Stream;
use tokio::sync::broadcast;
use tonic::Status;

const SUBSCRIBER_BACKLOG: usize = 4096;

pub(crate) type KvEventResponses =
    Pin<Box<dyn Stream<Item = Result<pb::SubscribeKvEventsResponse, Status>> + Send>>;

/// The stream's live batches and the device blocks held.
pub(crate) struct KvEventStream {
    zmq: ZmqKvEventSink,
    state: Mutex<State>,
    dp_rank: u32,
    block_size: u32,
}

/// Changed under one lock, so a snapshot is one cut of the stream.
struct State {
    batches: broadcast::Sender<pb::KvEventBatch>,
    next_sequence: u64,
    /// The device blocks held, by hash: each one's parent and the store that recreates it.
    held: HashMap<u64, (Option<u64>, RawKvEvent)>,
}

impl KvEventStream {
    pub(crate) fn new(zmq: ZmqKvEventSink, dp_rank: u32, block_size: u32) -> Self {
        Self {
            zmq,
            state: Mutex::new(State {
                batches: broadcast::channel(SUBSCRIBER_BACKLOG).0,
                next_sequence: 0,
                held: HashMap::new(),
            }),
            dp_rank,
            block_size,
        }
    }

    fn check_rank(&self, dp_rank: u32) -> Result<(), Status> {
        if dp_rank == self.dp_rank {
            return Ok(());
        }
        Err(Status::invalid_argument(format!(
            "data_parallel_rank {dp_rank} is not served"
        )))
    }

    pub(crate) fn subscribe(
        &self,
        request: pb::SubscribeKvEventsRequest,
    ) -> Result<KvEventResponses, Status> {
        use pb::subscribe_kv_events_request::Start;
        use pb::subscribe_kv_events_response::Item;

        self.check_rank(request.data_parallel_rank)?;
        let (snapshot_items, mut batches, next_seq) = {
            let state = self.state.lock().unwrap();
            let batches = state.batches.subscribe();
            let snapshot_items = match request.start {
                Some(Start::Snapshot(pb::KvSnapshotStart {})) => {
                    let mut children: HashMap<Option<u64>, Vec<u64>> = HashMap::new();
                    for (hash, (parent, _)) in &state.held {
                        children.entry(*parent).or_default().push(*hash);
                    }
                    let mut next = children.remove(&None).unwrap_or_default();
                    let mut items = Vec::new();
                    while let Some(hash) = next.pop() {
                        let event = kv_event(&state.held[&hash].1, self.block_size);
                        items.push(Item::SnapshotBlocks(pb::KvSnapshotBlocks {
                            events: vec![event],
                        }));
                        next.extend(children.remove(&Some(hash)).unwrap_or_default());
                    }
                    items.push(Item::SnapshotEnd(pb::KvSnapshotEnd {
                        next_sequence_number: state.next_sequence,
                        complete: true,
                    }));
                    items
                }
                None => Vec::new(),
            };
            (snapshot_items, batches, state.next_sequence)
        };
        let is_snapshot = !snapshot_items.is_empty();
        Ok(Box::pin(async_stream::stream! {
            for item in snapshot_items {
                yield Ok(pb::SubscribeKvEventsResponse { item: Some(item) });
            }
            let mut expected_seq = next_seq;
            loop {
                match batches.recv().await {
                    Ok(batch) => {
                        if is_snapshot && batch.sequence_number < expected_seq {
                            continue;
                        }
                        if is_snapshot && batch.sequence_number != expected_seq {
                            yield Err(Status::data_loss("a batch after the snapshot was lost"));
                            break;
                        }
                        expected_seq = batch.sequence_number.saturating_add(1);
                        yield Ok(pb::SubscribeKvEventsResponse {
                            item: Some(Item::Batch(batch)),
                        });
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        yield Err(Status::data_loss("the subscriber fell behind"));
                        break;
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        }))
    }

    /// A prefix cache reset's event, which the Mocker's ZMQ format lacks.
    pub(crate) fn publish_all_blocks_cleared(&self) {
        use pb::kv_cache_event::Event;
        let cleared = Event::AllBlocksCleared(pb::AllBlocksCleared::default());
        let mut state = self.state.lock().unwrap();
        state.held.clear();
        self.send(
            &mut state,
            vec![pb::KvCacheEvent {
                event: Some(cleared),
            }],
        );
    }

    /// Ends every subscriber's stream, as a relay that lost its engine does.
    pub(crate) fn drop_subscribers(&self) {
        self.state.lock().unwrap().batches = broadcast::channel(SUBSCRIBER_BACKLOG).0;
    }

    fn send(&self, state: &mut State, events: Vec<pb::KvCacheEvent>) {
        if events.is_empty() {
            return;
        }
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        let _ = state.batches.send(pb::KvEventBatch {
            sequence_number: state.next_sequence,
            ts,
            data_parallel_rank: Some(self.dp_rank),
            events,
        });
        state.next_sequence += 1;
    }
}

impl State {
    /// Follows the device blocks an event stores or removes.
    fn track(&mut self, raw: &RawKvEvent) {
        match &raw.event.data {
            KvCacheEventData::Stored(data) if raw.storage_tier.is_gpu() => {
                let mut parent = data.parent_hash;
                let tokens = raw.block_token_ids.iter().flatten();
                for (block, tokens) in data.blocks.iter().zip(tokens) {
                    // The block's own store; a snapshot's store has no session.
                    let held = || {
                        let data = KvCacheEventData::Stored(KvCacheStoreData {
                            parent_hash: parent,
                            start_position: None,
                            blocks: vec![block.clone()],
                        });
                        let store = RawKvEvent {
                            event: KvCacheEvent { data, ..raw.event },
                            block_token_ids: Some(vec![tokens.clone()]),
                            storage_tier: raw.storage_tier,
                            session_id: None,
                        };
                        (parent.map(|parent| parent.0), store)
                    };
                    self.held.entry(block.block_hash.0).or_insert_with(held);
                    parent = Some(block.block_hash);
                }
            }
            KvCacheEventData::Removed(data) if raw.storage_tier.is_gpu() => {
                for hash in &data.block_hashes {
                    self.held.remove(&hash.0);
                }
            }
            KvCacheEventData::Cleared => self.held.clear(),
            _ => {}
        }
    }
}

impl RawKvEventSink for KvEventStream {
    fn publish(&self, event: RawKvEvent) -> anyhow::Result<()> {
        self.publish_batch(vec![event])
    }

    fn publish_batch(&self, events: Vec<RawKvEvent>) -> anyhow::Result<()> {
        {
            let mut state = self.state.lock().unwrap();
            for event in &events {
                state.track(event);
            }
            let block_size = self.block_size;
            let events = events
                .iter()
                .map(|event| kv_event(event, block_size))
                .collect();
            self.send(&mut state, events);
        }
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
        KvCacheEventData::Cleared => Event::AllBlocksCleared(pb::AllBlocksCleared { medium }),
    };
    pb::KvCacheEvent { event: Some(event) }
}
