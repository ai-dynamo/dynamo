// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::{Duration, Instant};

use dynamo_kv_events::event::{BlockIdMappingUpdate, KvCacheEventData, RouterEvent};
use dynamo_kv_events::placement::{Placement, PlacementEvent};
use dynamo_kv_events::residency::ResidencyDomain;
use dynamo_kv_events::zmq_wire::{EventDedupFilter, EventDedupPolicy};
use dynamo_kv_indexer::host::LocalKvIndexer;

use super::sinks::emit;

/// Pure accumulator for adjacent compatible placement mutations.
///
/// The caller-provided key carries the exact logical owner/source and physical
/// tier. The coalescer adds DP-rank, operation, and Store-chain boundaries. A
/// recurrent store names checkpoints, which have no chain, so two of them
/// always merge. It
/// deliberately owns no event IDs, timers, indexers, publishers, or error
/// policy, so both publisher lifecycles can share it without sharing commits.
#[derive(Debug)]
pub struct PlacementEventCoalescer<K> {
    pending: Option<(K, PlacementEvent)>,
    recurrent_pending: Option<(K, PlacementEvent)>,
    max_batch_blocks: usize,
}

impl<K: Eq> PlacementEventCoalescer<K> {
    pub fn new(max_batch_blocks: usize) -> Self {
        Self {
            pending: None,
            recurrent_pending: None,
            max_batch_blocks,
        }
    }

    pub(super) fn has_pending(&self) -> bool {
        self.pending.is_some() || self.recurrent_pending.is_some()
    }

    /// Whether the lane that a mutation of the other kind waits in holds a
    /// run: the attention lane for a recurrent mutation, and the reverse.
    pub(super) fn other_lane_has_pending(&self, is_recurrent: bool) -> bool {
        if is_recurrent {
            self.pending.is_some()
        } else {
            self.recurrent_pending.is_some()
        }
    }

    /// Push one store or removal and return up to two ready outputs in
    /// stream order.
    ///
    /// Attention and recurrent mutations commute; their pending runs are
    /// kept separate. Two outputs are possible when an incompatible or
    /// oversized mutation follows a pending mutation in its lane. A
    /// `Cleared` is a barrier for both lanes and goes to [`Self::clear`];
    /// one that is pushed panics, in release builds too.
    pub fn push(&mut self, key: K, event: PlacementEvent) -> [Option<PlacementEvent>; 2] {
        assert!(
            !matches!(&event.event.data, KvCacheEventData::Cleared),
            "a Cleared goes to `clear`: it is a barrier for both lanes"
        );
        let is_recurrent = names_checkpoints(&event);
        let lane = if is_recurrent {
            &mut self.recurrent_pending
        } else {
            &mut self.pending
        };
        Self::push_lane(lane, self.max_batch_blocks, key, event, is_recurrent)
    }

    /// Pass a `Cleared` through as its own barrier: what is pending in
    /// either lane goes out ahead of it. The one case with three outputs.
    pub fn clear(&mut self, cleared: PlacementEvent) -> [Option<PlacementEvent>; 3] {
        debug_assert!(matches!(&cleared.event.data, KvCacheEventData::Cleared));
        [self.flush(), self.flush(), Some(cleared)]
    }

    fn push_lane(
        lane: &mut Option<(K, PlacementEvent)>,
        max_batch_blocks: usize,
        key: K,
        event: PlacementEvent,
        is_recurrent: bool,
    ) -> [Option<PlacementEvent>; 2] {
        let can_merge = lane.as_ref().is_some_and(|(pending_key, pending)| {
            pending_key == &key
                && pending.event.dp_rank == event.event.dp_rank
                && pending.session_id == event.session_id
                && compatible_mappings(&pending.block_id_mapping, &event.block_id_mapping)
                && compatible_data(&pending.event.data, &event.event.data, is_recurrent)
        });
        if can_merge {
            let pending = &mut lane
                .as_mut()
                .expect("merge compatibility requires one pending event")
                .1;
            merge_data(&mut pending.event.data, event.event.data);
            if let (Some(pending), Some(next)) =
                (&mut pending.block_id_mapping, event.block_id_mapping)
            {
                pending.stored.extend(next.stored);
                pending.removed.extend(next.removed);
            }
            if event_block_count(pending) >= max_batch_blocks {
                return [lane.take().map(|(_, event)| event), None];
            }
            return [None, None];
        }

        let flushed = lane.take().map(|(_, event)| event);
        if event_block_count(&event) >= max_batch_blocks {
            return [flushed, Some(event)];
        }
        *lane = Some((key, event));
        [flushed, None]
    }

    pub fn flush(&mut self) -> Option<PlacementEvent> {
        self.pending
            .take()
            .or_else(|| self.recurrent_pending.take())
            .map(|(_, event)| event)
    }
}

fn compatible_mappings(
    pending: &Option<Box<BlockIdMappingUpdate>>,
    next: &Option<Box<BlockIdMappingUpdate>>,
) -> bool {
    match (pending, next) {
        (None, None) => true,
        (Some(pending), Some(next)) => {
            // Alias-only stores are routing no-ops, but must not be reordered
            // across removals of the same native ID by coalescing.
            pending.removed.is_empty() && next.removed.is_empty()
                || pending.stored.is_empty() && next.stored.is_empty()
        }
        _ => false,
    }
}

/// A recurrent mutation names checkpoints and waits in a lane of its own.
fn names_checkpoints(event: &PlacementEvent) -> bool {
    event.placement.kv_cache_group.is_some()
}

fn merge_data(pending: &mut KvCacheEventData, next: KvCacheEventData) {
    match (pending, next) {
        (KvCacheEventData::Stored(pending), KvCacheEventData::Stored(next)) => {
            pending.blocks.extend(next.blocks);
        }
        (KvCacheEventData::Removed(pending), KvCacheEventData::Removed(next)) => {
            pending.block_hashes.extend(next.block_hashes);
        }
        _ => unreachable!("merge compatibility requires matching mutation kinds"),
    }
}

fn compatible_data(
    pending: &KvCacheEventData,
    next: &KvCacheEventData,
    is_recurrent: bool,
) -> bool {
    match (pending, next) {
        (KvCacheEventData::Stored(pending), KvCacheEventData::Stored(next)) => {
            // An attention store continues the pending one's chain. A
            // recurrent store names checkpoints: there is no chain to follow.
            is_recurrent || next.parent_hash == pending.blocks.last().map(|block| block.block_hash)
        }
        (KvCacheEventData::Removed(_), KvCacheEventData::Removed(_)) => true,
        _ => false,
    }
}

fn event_block_count(event: &PlacementEvent) -> usize {
    let routing_blocks = match &event.event.data {
        KvCacheEventData::Stored(data) => data.blocks.len(),
        KvCacheEventData::Removed(data) => data.block_hashes.len(),
        KvCacheEventData::Cleared => 0,
    };
    routing_blocks.saturating_add(
        event
            .block_id_mapping
            .as_ref()
            .map_or(0, |mapping| mapping.stored.len() + mapping.removed.len()),
    )
}

/// Accumulator for in-flight KV cache events that will be merged into a single
/// [`RouterEvent`] before being forwarded to the event sink.
#[derive(Debug)]
pub(super) struct BatchingState {
    coalescer: PlacementEventCoalescer<Placement>,
    pub(super) next_publish_id: u64,
    /// When the batching timer last restarted. No pending run is older.
    pub(super) last_flush_time: Instant,
    worker_dedup_policy: EventDedupPolicy,
}

impl BatchingState {
    pub(super) fn new(max_batch_blocks: usize, worker_dedup_policy: EventDedupPolicy) -> Self {
        Self {
            coalescer: PlacementEventCoalescer::new(max_batch_blocks),
            next_publish_id: 1,
            last_flush_time: Instant::now(),
            worker_dedup_policy,
        }
    }

    pub(super) fn dedup_policy(&self, domain: ResidencyDomain) -> EventDedupPolicy {
        match domain {
            ResidencyDomain::Worker => self.worker_dedup_policy,
            ResidencyDomain::CacheOwner => EventDedupPolicy::RefCounted,
        }
    }

    pub(super) fn has_pending(&self) -> bool {
        self.coalescer.has_pending()
    }

    pub(super) fn record_flush_time(&mut self) {
        self.last_flush_time = Instant::now();
    }

    pub(super) fn remaining_timeout(&self, timeout_ms: u64) -> Duration {
        let timeout = Duration::from_millis(timeout_ms);
        let elapsed = self.last_flush_time.elapsed();
        if elapsed >= timeout {
            Duration::ZERO
        } else {
            timeout - elapsed
        }
    }

    pub(super) fn is_timeout_elapsed(&self, timeout_ms: u64) -> bool {
        self.remaining_timeout(timeout_ms) == Duration::ZERO
    }

    pub(super) async fn flush(
        &mut self,
        local_indexer: &Option<Arc<LocalKvIndexer>>,
        worker_id: u64,
        dedup: &mut EventDedupFilter,
        output: &mut Vec<RouterEvent>,
    ) {
        while let Some(event) = self.coalescer.flush() {
            self.emit_ready(event, local_indexer, worker_id, dedup, output)
                .await;
        }
        self.record_flush_time();
    }

    pub(super) async fn push(
        &mut self,
        event: PlacementEvent,
        local_indexer: &Option<Arc<LocalKvIndexer>>,
        worker_id: u64,
        dedup: &mut EventDedupFilter,
        output: &mut Vec<RouterEvent>,
    ) {
        let key = event.placement.clone();
        let is_recurrent = names_checkpoints(&event);
        let ready = self.coalescer.push(key, event);
        let flushed = ready.iter().any(Option::is_some);
        for ready in ready.into_iter().flatten() {
            self.emit_ready(ready, local_indexer, worker_id, dedup, output)
                .await;
        }
        // One timer bounds the wait in both lanes. An output from this
        // event's lane leaves the other lane's run as old as it was, so the
        // timer restarts only when that lane is empty.
        if flushed && !self.coalescer.other_lane_has_pending(is_recurrent) {
            self.record_flush_time();
        }
    }

    async fn emit_ready(
        &mut self,
        mut placement_event: PlacementEvent,
        local_indexer: &Option<Arc<LocalKvIndexer>>,
        worker_id: u64,
        dedup: &mut EventDedupFilter,
        output: &mut Vec<RouterEvent>,
    ) {
        let tier = placement_event.placement.tier;
        let domain = placement_event.placement.residency_domain;
        // A recurrent event reports checkpoint presence; an alias update already
        // accounts for its native copies. Neither participates in attention refcounts.
        if placement_event.placement.kv_cache_group.is_none()
            && placement_event.block_id_mapping.is_none()
        {
            let policy = self.dedup_policy(domain);
            let dp_rank = placement_event.event.dp_rank;
            placement_event.event.data = match placement_event.event.data {
                KvCacheEventData::Removed(data) => {
                    let Some(filtered) =
                        dedup.filter_remove_in_domain(dp_rank, tier, domain, policy, data)
                    else {
                        return;
                    };
                    KvCacheEventData::Removed(filtered)
                }
                KvCacheEventData::Stored(data) => {
                    dedup.track_store_in_domain(dp_rank, tier, domain, policy, &data);
                    KvCacheEventData::Stored(data)
                }
                KvCacheEventData::Cleared => {
                    unreachable!("Cleared is handled by the publisher's barrier policy")
                }
            };
        }
        placement_event.event.event_id = self.next_publish_id;
        let _ = emit(
            local_indexer,
            placement_event.into_router_event_for_worker(worker_id),
            output,
        )
        .await;
        self.next_publish_id = self
            .next_publish_id
            .checked_add(1)
            .expect("KV event publisher outbound cursor exhausted");
    }
}

#[cfg(test)]
mod tests {
    use dynamo_kv_events::event::{
        BlockIdMapping, KvCacheEvent, KvCacheRemoveData, KvCacheStoreData, KvCacheStoredBlockData,
    };
    use dynamo_kv_events::placement::Placement;
    use dynamo_kv_events::residency::{ResidencyDomain, StorageTier};
    use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};

    use super::*;

    fn event(data: KvCacheEventData) -> PlacementEvent {
        PlacementEvent::new(
            Placement::local_worker(7, 0, StorageTier::HostPinned),
            KvCacheEvent {
                event_id: 0,
                data,
                dp_rank: 0,
            },
        )
    }

    fn stored(parent: Option<u64>, block: u64) -> PlacementEvent {
        event(KvCacheEventData::Stored(KvCacheStoreData {
            parent_hash: parent.map(ExternalSequenceBlockHash),
            start_position: None,
            blocks: vec![KvCacheStoredBlockData {
                block_hash: ExternalSequenceBlockHash(block),
                tokens_hash: LocalBlockHash(block),
                mm_extra_info: None,
            }],
        }))
    }

    fn removed(block: u64) -> PlacementEvent {
        event(KvCacheEventData::Removed(KvCacheRemoveData {
            block_hashes: vec![ExternalSequenceBlockHash(block)],
        }))
    }

    #[tokio::test]
    async fn native_alias_updates_survive_batching_dedup_and_wire_roundtrip() {
        let native_a = ExternalSequenceBlockHash(u64::MAX - 1);
        let native_b = ExternalSequenceBlockHash(u64::MAX);
        let routing = ExternalSequenceBlockHash(1);
        let with_alias = |mut event: PlacementEvent, native, stored: bool| {
            event.block_id_mapping = Some(Box::new(if stored {
                BlockIdMappingUpdate {
                    stored: vec![BlockIdMapping { native, routing }],
                    removed: vec![],
                }
            } else {
                BlockIdMappingUpdate {
                    stored: vec![],
                    removed: vec![native],
                }
            }));
            event
        };
        let noop = || {
            event(KvCacheEventData::Removed(KvCacheRemoveData {
                block_hashes: vec![],
            }))
        };
        for policy in [EventDedupPolicy::SetLike, EventDedupPolicy::RefCounted] {
            let mut batching = BatchingState::new(128, policy);
            let mut dedup = EventDedupFilter::new();
            let mut output = Vec::new();
            for input in [
                with_alias(stored(None, 1), native_a, true),
                with_alias(noop(), native_b, true),
                with_alias(noop(), native_a, false),
                with_alias(noop(), native_a, true),
                with_alias(noop(), native_b, false),
                with_alias(removed(1), native_a, false),
            ] {
                batching
                    .push(input, &None, 7, &mut dedup, &mut output)
                    .await;
            }
            batching.flush(&None, 7, &mut dedup, &mut output).await;
            let bytes = rmp_serde::to_vec_named(&output).unwrap();
            let decoded: Vec<RouterEvent> = rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(decoded, output);
            let changes: Vec<_> = decoded
                .iter()
                .flat_map(|event| {
                    let mapping = event.block_id_mapping.as_ref().unwrap();
                    mapping
                        .stored
                        .iter()
                        .map(|mapping| (mapping.native, true))
                        .chain(mapping.removed.iter().map(|&native| (native, false)))
                })
                .collect();
            assert_eq!(
                changes,
                [
                    (native_a, true),
                    (native_b, true),
                    (native_a, false),
                    (native_a, true),
                    (native_b, false),
                    (native_a, false)
                ]
            );
            assert!(matches!(&decoded.last().unwrap().event.data,
                KvCacheEventData::Removed(data) if data.block_hashes == [routing]));
        }
    }

    #[test]
    fn recurrent_events_do_not_split_attention_runs_and_clear_flushes_both() {
        use dynamo_kv_events::residency::{KvCacheGroupKind, KvCacheGroupTag};
        let mut coalescer = PlacementEventCoalescer::new(128);
        let mut recurrent = stored(None, 1);
        recurrent.placement.kv_cache_group = Some(KvCacheGroupTag {
            kind: KvCacheGroupKind::RecurrentCheckpoint,
        });
        let mut output = Vec::new();
        for input in [stored(None, 1), recurrent, stored(Some(1), 2)] {
            output.extend(
                coalescer
                    .push(input.placement.clone(), input)
                    .into_iter()
                    .flatten(),
            );
        }
        assert!(output.is_empty());
        output.extend(
            coalescer
                .clear(event(KvCacheEventData::Cleared))
                .into_iter()
                .flatten(),
        );
        assert_eq!(output.len(), 3);
        assert!(
            matches!(&output[0].event.data, KvCacheEventData::Stored(data) if data.blocks.len() == 2)
        );
        assert!(output[1].placement.kv_cache_group.is_some());
        assert!(matches!(output[2].event.data, KvCacheEventData::Cleared));
        assert!(!coalescer.has_pending());
    }

    /// Checkpoint stores have no parent chain. They merge up to the batch
    /// size, where an attention store that continues no chain does not.
    #[test]
    fn recurrent_stores_merge_without_a_parent_chain() {
        use dynamo_kv_events::residency::{KvCacheGroupKind, KvCacheGroupTag};
        let recurrent = |block| {
            let mut event = stored(None, block);
            event.placement.kv_cache_group = Some(KvCacheGroupTag {
                kind: KvCacheGroupKind::RecurrentCheckpoint,
            });
            event
        };
        let blocks = |event: &PlacementEvent| match &event.event.data {
            KvCacheEventData::Stored(data) => data
                .blocks
                .iter()
                .map(|block| block.block_hash.0)
                .collect::<Vec<_>>(),
            _ => unreachable!(),
        };
        let mut coalescer = PlacementEventCoalescer::new(3);
        let mut output = Vec::new();
        for input in [
            recurrent(1),
            recurrent(7),
            stored(None, 20),
            stored(None, 30),
            recurrent(4),
            recurrent(9),
        ] {
            output.extend(
                coalescer
                    .push(input.placement.clone(), input)
                    .into_iter()
                    .flatten(),
            );
        }
        while let Some(event) = coalescer.flush() {
            output.push(event);
        }
        // The second attention store flushes the first; the third checkpoint
        // fills a batch of three.
        assert_eq!(
            output.iter().map(blocks).collect::<Vec<_>>(),
            [vec![20], vec![1, 7, 4], vec![30], vec![9]]
        );
        assert!(output[0].placement.kv_cache_group.is_none());
        assert!(output[1].placement.kv_cache_group.is_some());
    }

    #[test]
    #[should_panic(expected = "a Cleared goes to `clear`")]
    fn push_rejects_a_cleared() {
        let mut coalescer = PlacementEventCoalescer::new(128);
        let cleared = event(KvCacheEventData::Cleared);
        let _ = coalescer.push(cleared.placement.clone(), cleared);
    }

    /// One timer bounds the wait in both lanes. An output from one lane
    /// must not restart it while a run still waits in the other, or steady
    /// traffic in one lane holds the other lane's run past the timeout.
    #[tokio::test]
    async fn an_output_from_one_lane_keeps_the_timer_running_for_the_other() {
        use dynamo_kv_events::residency::{KvCacheGroupKind, KvCacheGroupTag};
        let recurrent = |mut event: PlacementEvent| {
            event.placement.kv_cache_group = Some(KvCacheGroupTag {
                kind: KvCacheGroupKind::RecurrentCheckpoint,
            });
            event
        };
        let mut state = BatchingState::new(128, EventDedupPolicy::RefCounted);
        let mut dedup = EventDedupFilter::new();
        let mut output = Vec::new();
        let started = state.last_flush_time;
        // Let the clock move, so that a restart of the timer shows.
        tokio::time::sleep(Duration::from_millis(2)).await;

        // A checkpoint waits. Attention stores that continue no chain
        // follow: the second sends the first.
        for input in [
            recurrent(stored(None, 1)),
            stored(None, 10),
            stored(None, 20),
        ] {
            state.push(input, &None, 7, &mut dedup, &mut output).await;
        }
        assert_eq!(output.len(), 1);
        assert!(output[0].kv_cache_group.is_none());
        assert_eq!(state.last_flush_time, started);

        // The reverse: a checkpoint removal sends the checkpoint store
        // while the attention store of block 20 waits.
        state
            .push(recurrent(removed(1)), &None, 7, &mut dedup, &mut output)
            .await;
        assert_eq!(output.len(), 2);
        assert!(output[1].kv_cache_group.is_some());
        assert_eq!(state.last_flush_time, started);

        // With the other lane empty, an output restarts the timer as before.
        state.flush(&None, 7, &mut dedup, &mut output).await;
        assert_eq!(output.len(), 4);
        let flushed_at = state.last_flush_time;
        tokio::time::sleep(Duration::from_millis(2)).await;
        for input in [stored(None, 30), stored(None, 40)] {
            state.push(input, &None, 7, &mut dedup, &mut output).await;
        }
        assert_eq!(output.len(), 5);
        assert!(state.last_flush_time > flushed_at);
    }

    #[test]
    fn coalesces_legacy_mutations_and_keeps_clear_as_a_boundary() {
        let mut coalescer = PlacementEventCoalescer::new(128);
        let mut output = Vec::new();
        for input in [stored(None, 1), stored(Some(1), 2), removed(1), removed(2)] {
            let key = input.placement.clone();
            output.extend(coalescer.push(key, input).into_iter().flatten());
        }
        output.extend(
            coalescer
                .clear(event(KvCacheEventData::Cleared))
                .into_iter()
                .flatten(),
        );
        assert!(!coalescer.has_pending());

        assert_eq!(output.len(), 3);
        assert!(matches!(
            &output[0].event.data,
            KvCacheEventData::Stored(data) if data.blocks.len() == 2
        ));
        assert!(matches!(
            &output[1].event.data,
            KvCacheEventData::Removed(data) if data.block_hashes.len() == 2
        ));
        assert!(matches!(output[2].event.data, KvCacheEventData::Cleared));
    }

    #[test]
    fn exact_source_key_prevents_cross_owner_coalescing() {
        let mut coalescer = PlacementEventCoalescer::new(128);
        let first = stored(None, 1);
        assert!(
            coalescer
                .push(ResidencyDomain::Worker, first)
                .into_iter()
                .flatten()
                .next()
                .is_none()
        );
        let second = stored(Some(1), 2);
        let output = coalescer
            .push(ResidencyDomain::CacheOwner, second)
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        assert_eq!(output.len(), 1);
        assert!(matches!(
            &output[0].event.data,
            KvCacheEventData::Stored(data) if data.blocks.len() == 1
        ));
    }

    #[test]
    fn session_id_prevents_cross_session_coalescing() {
        let mut coalescer = PlacementEventCoalescer::new(128);
        let first = stored(None, 1).with_session_id("session-1");
        let first_key = first.placement.clone();
        assert!(
            coalescer
                .push(first_key, first)
                .into_iter()
                .flatten()
                .next()
                .is_none()
        );

        let second = stored(Some(1), 2).with_session_id("session-2");
        let second_key = second.placement.clone();
        let output = coalescer
            .push(second_key, second)
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();

        assert_eq!(output.len(), 1);
        assert_eq!(output[0].session_id.as_deref(), Some("session-1"));
        assert!(matches!(
            &output[0].event.data,
            KvCacheEventData::Stored(data) if data.blocks.len() == 1
        ));
    }
}
