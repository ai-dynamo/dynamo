// SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(any(feature = "http", feature = "peer-recovery"))]
use std::sync::Arc;
use std::sync::atomic::Ordering;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use dynamo_kv_events::residency::ResidencyOwner;
use dynamo_kv_events::zmq_wire::{ZmqEventNormalizer, ZmqNormalizerSnapshot};
use dynamo_router_protocol::identity::RoutingPartitionId;
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};

use super::listener::ListenerIngestState;
use super::registry::{ListenerRecord, WorkerRegistry};

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct ListenerSnapshot {
    pub(super) worker_id: WorkerId,
    pub(super) dp_rank: u32,
    endpoint: String,
    block_size: u32,
    #[serde(default)]
    hash_lookahead_tokens: Option<u32>,
    engine_owned_mm_identity: bool,
    #[serde(default)]
    mm_request_cache_scope: bool,
    idempotent_stores: bool,
    watermark: u64,
    normalizer: ZmqNormalizerSnapshot,
    dedup: Vec<u8>,
}

/// Owned state at one listener's admission cut. Encoding happens after releasing ingest.
#[cfg(feature = "http")]
struct ListenerCheckpoint {
    worker_id: WorkerId,
    dp_rank: u32,
    record: Arc<ListenerRecord>,
    watermark: u64,
    state: ListenerIngestState,
}

#[cfg(feature = "http")]
impl ListenerCheckpoint {
    fn encode(self) -> Result<ListenerSnapshot> {
        Ok(ListenerSnapshot {
            worker_id: self.worker_id,
            dp_rank: self.dp_rank,
            endpoint: self.record.endpoint.clone(),
            block_size: self.record.block_size,
            hash_lookahead_tokens: self.record.hash_lookahead_tokens,
            engine_owned_mm_identity: self.record.engine_owned_mm_identity,
            mm_request_cache_scope: self.record.mm_request_cache_scope,
            idempotent_stores: self.record.idempotent_stores,
            watermark: self.watermark,
            normalizer: self.state.normalizer.snapshot()?,
            dedup: rmp_serde::to_vec_named(&self.state.dedup)?,
        })
    }
}

impl ListenerSnapshot {
    #[cfg(feature = "peer-recovery")]
    pub(super) fn validate(&self, block_size: u32, hash_lookahead_tokens: u32) -> Result<()> {
        if self.block_size != block_size {
            anyhow::bail!("listener snapshot block size does not match its partition");
        }
        if self.hash_lookahead_tokens.unwrap_or(0) != hash_lookahead_tokens {
            anyhow::bail!("listener snapshot hash lookahead does not match its partition");
        }
        self.decode().map(drop)
    }

    fn decode(&self) -> Result<ListenerIngestState> {
        Ok(ListenerIngestState {
            normalizer: ZmqEventNormalizer::restore_snapshot(
                &self.normalizer,
                self.block_size,
                self.engine_owned_mm_identity,
                self.mm_request_cache_scope,
            )
            .map_err(anyhow::Error::msg)?
            .with_hash_lookahead_tokens(self.hash_lookahead_tokens),
            dedup: rmp_serde::from_slice(&self.dedup)
                .context("invalid peer listener dedup state")?,
        })
    }

    fn matches(&self, record: &ListenerRecord) -> bool {
        self.endpoint == record.endpoint
            && self.block_size == record.block_size
            && self.hash_lookahead_tokens.unwrap_or(0) == record.hash_lookahead_tokens.unwrap_or(0)
            && self.engine_owned_mm_identity == record.engine_owned_mm_identity
            && self.mm_request_cache_scope == record.mm_request_cache_scope
            && self.idempotent_stores == record.idempotent_stores
    }
}

impl WorkerRegistry {
    pub(super) fn forget_recovered_source(
        &self,
        key: &RoutingPartitionId,
        worker_id: WorkerId,
        dp_rank: Option<u32>,
    ) {
        let retain = |source_key: &RoutingPartitionId, worker: WorkerWithDpRank| {
            source_key != key
                || worker.worker_id != worker_id
                || dp_rank.is_some_and(|rank| rank != worker.dp_rank)
        };
        self.recovered
            .lock()
            .retain(|(key, worker), _| retain(key, *worker));
        self.legacy_recovered
            .lock()
            .retain(|(key, owner), _| owner.as_worker().is_none_or(|worker| retain(key, worker)));
    }

    pub(super) async fn restore_listener(
        &self,
        key: &RoutingPartitionId,
        worker_id: WorkerId,
        dp_rank: u32,
        record: &ListenerRecord,
    ) -> Result<()> {
        let worker = WorkerWithDpRank::new(worker_id, dp_rank);
        let indexer = record.indexer();
        let source = (key.clone(), worker);
        let owner = (key.clone(), ResidencyOwner::Worker(worker));
        // A cancelled registration must leave enough peer state for the retry
        // to clear the old aliases or resume the matching checkpoint.
        let snapshot = self.recovered.lock().get(&source).cloned();
        let legacy = self.legacy_recovered.lock().get(&owner).copied();
        if let Some(snapshot) = snapshot
            .as_ref()
            .filter(|snapshot| snapshot.matches(record))
        {
            let mut state = snapshot.decode()?;
            state.normalizer = state
                .normalizer
                .with_hash_lookahead_tokens(record.hash_lookahead_tokens);
            let routing_ids = state.normalizer.uses_routing_block_ids();
            record
                .checkpoint_block_ids
                .store(routing_ids, Ordering::Release);
            if routing_ids {
                indexer.mark_routing_block_ids();
            }
            *record.ingest.lock().await = state;
            record
                .watermark
                .store(snapshot.watermark, Ordering::Release);
            self.recovered.lock().remove(&source);
            self.legacy_recovered.lock().remove(&owner);
            return Ok(());
        }

        let partition_uses_routing_ids = indexer.has_routing_block_ids();
        let routing_ids = partition_uses_routing_ids || snapshot.is_some() || legacy == Some(true);
        if record.mm_request_cache_scope && !partition_uses_routing_ids {
            self.prepare_scoped_partition(key, &indexer, worker).await?;
        } else if record.mm_request_cache_scope
            || snapshot.is_some()
            || (routing_ids && legacy.is_some())
        {
            indexer
                .remove_worker_dp_rank_and_wait(worker_id, dp_rank)
                .await?;
            if snapshot.is_some() || legacy.is_some() {
                tracing::warn!(
                    worker_id,
                    dp_rank,
                    "Discarded peer entries without a matching KV source checkpoint"
                );
            }
        }
        // A shared prefix can outlive this worker. Reuse its internal routing
        // IDs, and learn the replacement engine's native IDs from fresh stores.
        if !record.mm_request_cache_scope && routing_ids {
            record
                .ingest
                .lock()
                .await
                .normalizer
                .translate_native_block_ids();
            record.checkpoint_block_ids.store(true, Ordering::Release);
        }
        if snapshot.is_some() {
            self.recovered.lock().remove(&source);
        }
        // A native-only peer restores rows without a cursor. Leave that source
        // visible to a future mode switch until the rank is retired.
        if legacy.is_some() && (routing_ids || record.mm_request_cache_scope) {
            self.legacy_recovered.lock().remove(&owner);
        }
        if record.checkpoint_block_ids.load(Ordering::Acquire) {
            // Later registrations must see the partition's ID scheme even if
            // this listener has not published its first block yet.
            indexer.mark_routing_block_ids();
        }
        Ok(())
    }

    #[cfg(feature = "peer-recovery")]
    pub(super) fn ensure_recovery_can_start(
        &self,
        incoming_routing_ids: impl Fn(&RoutingPartitionId) -> bool,
    ) -> Result<()> {
        // The caller holds lifecycle. An earlier removal may already have
        // deleted its listener record but still be waiting to reset the index.
        if self.has_worker_operations() {
            anyhow::bail!("KV peer recovery cannot overlap worker registration or removal");
        }
        if *self.ready_rx().borrow()
            && self.workers.iter().any(|entry| {
                incoming_routing_ids(&entry.key)
                    || entry
                        .listeners
                        .values()
                        .any(|record| record.checkpoint_block_ids.load(Ordering::Acquire))
            })
        {
            anyhow::bail!(
                "translated KV peer recovery must finish before registered listeners start"
            );
        }
        Ok(())
    }

    #[cfg(feature = "peer-recovery")]
    pub(super) fn retain_recovery_snapshots(
        &self,
        key: &RoutingPartitionId,
        snapshots: Vec<ListenerSnapshot>,
    ) {
        for snapshot in snapshots {
            let worker = WorkerWithDpRank::new(snapshot.worker_id, snapshot.dp_rank);
            self.recovered
                .lock()
                .insert((key.clone(), worker), Arc::new(snapshot));
        }
    }

    #[cfg(feature = "peer-recovery")]
    pub(super) async fn restore_registered_listeners(&self) -> Result<()> {
        let records = self.listener_records();
        for (key, worker_id, dp_rank, record) in records {
            self.restore_listener(&key, worker_id, dp_rank, &record)
                .await?;
        }
        Ok(())
    }

    #[cfg(any(feature = "http", feature = "peer-recovery"))]
    fn listener_records(&self) -> Vec<(RoutingPartitionId, WorkerId, u32, Arc<ListenerRecord>)> {
        let mut records = Vec::new();
        for entry in self.workers.iter() {
            for (&rank, record) in &entry.listeners {
                records.push((entry.key.clone(), *entry.key(), rank, record.clone()));
            }
        }
        records.sort_by(|a, b| {
            (&a.0.model_name, &a.0.routing_group, a.1, a.2).cmp(&(
                &b.0.model_name,
                &b.0.routing_group,
                b.1,
                b.2,
            ))
        });
        records
    }

    #[cfg(feature = "http")]
    pub(crate) async fn dump_with_normalization(&self) -> Result<serde_json::Value> {
        let registration = self.index.lock_lifecycle().await;
        let mut records = std::collections::HashMap::<_, Vec<_>>::new();
        for (key, worker, rank, record) in self.listener_records() {
            if record.checkpoint_block_ids.load(Ordering::Acquire) {
                records.entry(key).or_default().push((worker, rank, record));
            }
        }
        let mut captures = tokio::task::JoinSet::new();
        for (key, indexer, block_size, lookahead) in self.index.all_indexers_with_geometry() {
            let sources = records.remove(&key).unwrap_or_default();
            captures.spawn(async move {
                let mut guards = Vec::with_capacity(sources.len());
                for (worker_id, dp_rank, record) in sources {
                    let guard = record.ingest.clone().lock_owned().await;
                    guards.push((worker_id, dp_rank, record, guard));
                }
                // The dump drains this partition's admissions while each listener
                // is between batches. Other partitions can continue ingesting.
                let partition =
                    super::server::capture_partition(&indexer, block_size, lookahead).await;
                let checkpoints: Vec<_> = guards
                    .into_iter()
                    .map(|(worker_id, dp_rank, record, guard)| ListenerCheckpoint {
                        worker_id,
                        dp_rank,
                        watermark: record.watermark.load(Ordering::Acquire),
                        record,
                        state: guard.clone(),
                    })
                    .collect();
                (key, partition, checkpoints)
            });
        }
        let mut captured = Vec::new();
        while let Some(result) = captures.join_next().await {
            captured.push(result?);
        }
        let recovered = self.recovered.lock().clone();
        drop(registration);

        let mut dump = serde_json::Map::new();
        for (key, partition, checkpoints) in captured {
            let mut entry = serde_json::to_value(partition)?;
            let states = checkpoints
                .into_iter()
                .map(|checkpoint| Ok(serde_json::to_value(checkpoint.encode()?)?))
                .collect::<Result<Vec<_>>>()?;
            entry["normalization_state"] = serde_json::Value::Array(states);
            dump.insert(format!("{}:{}", key.model_name, key.routing_group), entry);
        }
        for ((key, _), snapshot) in recovered {
            let name = format!("{}:{}", key.model_name, key.routing_group);
            if let Some(states) = dump
                .get_mut(&name)
                .and_then(|entry| entry["normalization_state"].as_array_mut())
            {
                states.push(serde_json::to_value(snapshot.as_ref())?);
            }
        }
        Ok(serde_json::Value::Object(dump))
    }
}

#[cfg(all(test, feature = "http"))]
mod tests {
    use super::*;
    use dynamo_kv_events::zmq_wire::{RawKvEvent, ZmqEventFilterReason};

    #[tokio::test]
    async fn live_and_restored_listeners_filter_the_registered_lookahead() {
        let worker = WorkerWithDpRank::new(7, 0);
        let plain = || -> RawKvEvent {
            serde_json::from_value(serde_json::json!({
                "type": "BlockStored", "block_hashes": [11], "parent_block_hash": null,
                "token_ids": [10, 11], "block_size": 2,
            }))
            .unwrap()
        };
        let cancel = tokio_util::sync::CancellationToken::new();
        let registry = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        registry
            .register_with_hash_lookahead(
                7,
                "tcp://127.0.0.1:5557".into(),
                0,
                "model".into(),
                "default".into(),
                2,
                None,
                false,
                false,
                false,
                Some(1),
            )
            .await
            .unwrap();
        let record = registry.record_for_test(7, 0).unwrap();
        assert_eq!(
            record
                .ingest
                .lock()
                .await
                .normalizer
                .preprocess_with_reason(plain(), worker)
                .err(),
            Some(ZmqEventFilterReason::LookaheadMismatch)
        );
        let snapshot = ListenerCheckpoint {
            worker_id: 7,
            dp_rank: 0,
            record: record.clone(),
            watermark: 42,
            state: ListenerIngestState::new(2, false, false, Some(1)),
        }
        .encode()
        .unwrap();
        let bytes = rmp_serde::to_vec_named(&snapshot).unwrap();
        let restored: ListenerSnapshot = rmp_serde::from_slice(&bytes).unwrap();
        let key = RoutingPartitionId::new("model", "default");
        registry
            .recovered
            .lock()
            .insert((key.clone(), worker), Arc::new(restored));
        registry
            .restore_listener(&key, 7, 0, &record)
            .await
            .unwrap();
        assert_eq!(record.watermark.load(Ordering::Acquire), 42);
        assert_eq!(
            record
                .ingest
                .lock()
                .await
                .normalizer
                .preprocess_with_reason(plain(), worker)
                .err(),
            Some(ZmqEventFilterReason::LookaheadMismatch)
        );
        cancel.cancel();
    }

    #[tokio::test]
    async fn legacy_zero_lookahead_checkpoint_keeps_the_cursor_and_validates_events() {
        let cancel = tokio_util::sync::CancellationToken::new();
        let registry = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        registry
            .register_with_hash_lookahead(
                7,
                "tcp://127.0.0.1:5557".into(),
                0,
                "model".into(),
                "default".into(),
                2,
                None,
                false,
                false,
                false,
                Some(0),
            )
            .await
            .unwrap();
        let record = registry.record_for_test(7, 0).unwrap();
        let snapshot = ListenerCheckpoint {
            worker_id: 7,
            dp_rank: 0,
            record: record.clone(),
            watermark: 42,
            state: ListenerIngestState::new(2, false, false, None),
        }
        .encode()
        .unwrap();
        let mut legacy = serde_json::to_value(&snapshot).unwrap();
        legacy
            .as_object_mut()
            .unwrap()
            .remove("hash_lookahead_tokens");
        let legacy: ListenerSnapshot = serde_json::from_value(legacy).unwrap();
        assert!(legacy.matches(&record));
        let mut mismatch = legacy.clone();
        mismatch.hash_lookahead_tokens = Some(1);
        assert!(!mismatch.matches(&record));
        let key = RoutingPartitionId::new("model", "default");
        registry
            .recovered
            .lock()
            .insert((key.clone(), WorkerWithDpRank::new(7, 0)), Arc::new(legacy));
        registry
            .restore_listener(&key, 7, 0, &record)
            .await
            .unwrap();
        assert_eq!(record.watermark.load(Ordering::Acquire), 42);
        let wide = serde_json::from_value(serde_json::json!({
            "type": "BlockStored", "block_hashes": [11], "parent_block_hash": null,
            "token_ids": [10, 11], "block_size": 2, "lookahead_token_ids": [[12]],
        }))
        .unwrap();
        assert_eq!(
            record
                .ingest
                .lock()
                .await
                .normalizer
                .preprocess_with_reason(wide, WorkerWithDpRank::new(7, 0),)
                .err(),
            Some(ZmqEventFilterReason::LookaheadMismatch),
        );
        cancel.cancel();
    }
}
