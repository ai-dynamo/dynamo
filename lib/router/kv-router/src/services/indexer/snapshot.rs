// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(any(feature = "http", feature = "peer-recovery"))]
use std::sync::Arc;
use std::sync::atomic::Ordering;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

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
    engine_owned_mm_identity: bool,
    #[serde(default)]
    mm_request_cache_scope: bool,
    idempotent_stores: bool,
    watermark: u64,
    normalizer: ZmqNormalizerSnapshot,
    dedup: Vec<u8>,
}

impl ListenerSnapshot {
    #[cfg(feature = "http")]
    fn capture(
        worker_id: WorkerId,
        dp_rank: u32,
        record: &ListenerRecord,
        state: &ListenerIngestState,
    ) -> Result<Self> {
        Ok(Self {
            worker_id,
            dp_rank,
            endpoint: record.endpoint.clone(),
            block_size: record.block_size,
            engine_owned_mm_identity: record.engine_owned_mm_identity,
            mm_request_cache_scope: record.mm_request_cache_scope,
            idempotent_stores: record.idempotent_stores,
            watermark: record.watermark.load(Ordering::Acquire),
            normalizer: state.normalizer.snapshot()?,
            dedup: rmp_serde::to_vec_named(&state.dedup)?,
        })
    }

    #[cfg(feature = "peer-recovery")]
    pub(super) fn validate(&self, block_size: u32) -> Result<()> {
        if self.block_size != block_size {
            anyhow::bail!("listener snapshot block size does not match its partition");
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
            .map_err(anyhow::Error::msg)?,
            dedup: rmp_serde::from_slice(&self.dedup)
                .context("invalid peer listener dedup state")?,
        })
    }

    fn matches(&self, record: &ListenerRecord) -> bool {
        self.endpoint == record.endpoint
            && self.block_size == record.block_size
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
        let retain = |(source_key, worker): &(RoutingPartitionId, WorkerWithDpRank)| {
            source_key != key
                || worker.worker_id != worker_id
                || dp_rank.is_some_and(|rank| rank != worker.dp_rank)
        };
        self.recovered.lock().retain(|source, _| retain(source));
        self.legacy_recovered.lock().retain(retain);
    }

    pub(super) async fn restore_listener(
        &self,
        key: &RoutingPartitionId,
        worker_id: WorkerId,
        dp_rank: u32,
        record: &ListenerRecord,
    ) -> Result<()> {
        let source = (key.clone(), WorkerWithDpRank::new(worker_id, dp_rank));
        let snapshot = self.recovered.lock().remove(&source);
        let legacy = self.legacy_recovered.lock().remove(&source);
        if let Some(snapshot) = snapshot {
            if !snapshot.matches(record) {
                record
                    .indexer()
                    .remove_worker_dp_rank(worker_id, dp_rank)
                    .await;
                tracing::warn!(
                    worker_id,
                    dp_rank,
                    "Discarded peer state for a changed KV source"
                );
                return Ok(());
            }
            *record.ingest.lock().await = snapshot.decode()?;
            record
                .watermark
                .store(snapshot.watermark, Ordering::Release);
        } else if record.mm_request_cache_scope {
            // A fresh normalizer cannot interpret canonical entries left by a
            // prior listener, including a cancelled source-removal operation.
            record
                .indexer()
                .remove_worker_dp_rank(worker_id, dp_rank)
                .await;
            if legacy {
                tracing::warn!(
                    worker_id,
                    dp_rank,
                    "Discarded translated peer entries without normalization state"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "peer-recovery")]
    pub(super) fn ensure_recovery_can_start(&self) -> Result<()> {
        // The caller holds lifecycle. An earlier removal may already have
        // deleted its listener record but still be waiting to reset the index.
        if self.has_worker_operations() {
            anyhow::bail!("KV peer recovery cannot overlap worker registration or removal");
        }
        if *self.ready_rx().borrow()
            && self.workers.iter().any(|entry| {
                entry
                    .listeners
                    .values()
                    .any(|record| record.mm_request_cache_scope)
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
                .insert((key.clone(), worker), snapshot);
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
        let records: Vec<_> = self
            .listener_records()
            .into_iter()
            .filter(|(_, _, _, record)| record.mm_request_cache_scope)
            .collect();
        let mut guards = Vec::with_capacity(records.len());
        for (_, _, _, record) in &records {
            guards.push(record.ingest.clone().lock_owned().await);
        }
        // Each source is stopped between batches. The index dump drains its earlier
        // admissions, so a removed alias cannot be paired with an older index entry.
        let mut dump = super::server::dump_registry(&self.index).await;
        let mut snapshots = Vec::with_capacity(records.len());
        for ((key, worker_id, dp_rank, record), state) in records.iter().zip(&guards) {
            snapshots.push((
                key.clone(),
                ListenerSnapshot::capture(*worker_id, *dp_rank, record, state)?,
            ));
        }
        snapshots.extend(
            self.recovered
                .lock()
                .iter()
                .map(|((key, _), snapshot)| (key.clone(), snapshot.clone())),
        );
        drop(guards);
        drop(registration);

        // Encoding opaque checkpoint bytes as JSON need not stop live ingestion.
        for entry in dump
            .as_object_mut()
            .into_iter()
            .flat_map(|map| map.values_mut())
        {
            entry["normalization_state"] = serde_json::json!([]);
        }
        for (key, snapshot) in snapshots {
            append_snapshot(&mut dump, &key, &snapshot)?;
        }
        Ok(dump)
    }
}

#[cfg(feature = "http")]
fn append_snapshot(
    dump: &mut serde_json::Value,
    key: &RoutingPartitionId,
    snapshot: &ListenerSnapshot,
) -> Result<()> {
    let map_key = format!("{}:{}", key.model_name, key.routing_group);
    if let Some(snapshots) = dump[&map_key]["normalization_state"].as_array_mut() {
        snapshots.push(serde_json::to_value(snapshot)?);
    }
    Ok(())
}
