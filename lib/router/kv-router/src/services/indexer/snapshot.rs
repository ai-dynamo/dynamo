// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::sync::atomic::Ordering;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use dynamo_kv_events::zmq_wire::compact_bytes::{self, EncodedBytes};
use dynamo_kv_events::zmq_wire::{
    EncodedZmqNormalizerSnapshot, SnapshotByteEncoding, ZmqEventNormalizer, ZmqNormalizerSnapshot,
};
use dynamo_router_protocol::identity::RoutingPartitionId;
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};

use super::listener::ListenerIngestState;
use super::registry::{ListenerRecord, WorkerRegistry};

/// Query parameter selecting the JSON byte encoding of `normalization_state`
/// snapshot buffers on `GET /dump`.
#[cfg(feature = "peer-recovery")]
pub(crate) const SNAPSHOT_ENCODING_QUERY_PARAM: &str = "snapshot_encoding";

#[cfg(feature = "http")]
#[derive(Deserialize)]
pub(crate) struct DumpQuery {
    snapshot_encoding: Option<String>,
}

#[cfg(feature = "http")]
impl DumpQuery {
    pub(crate) fn snapshot_encoding(&self) -> Result<SnapshotByteEncoding, String> {
        SnapshotByteEncoding::parse_query_value(self.snapshot_encoding.as_deref())
    }
}

/// Per-listener normalization, deduplication, and sequence watermark checkpoint
/// carried inside `GET /dump`'s `normalization_state` array.
///
/// Default JSON serialization writes `normalizer.state` and `dedup` as `[u8]`
/// integer arrays so older readers remain compatible. Call [`Self::encoded`]
/// with [`SnapshotByteEncoding::Base64`] for opt-in compact base64 JSON;
/// deserialization accepts both base64 strings and `[u8]` arrays, and binary
/// serializers always preserve raw bytes.
#[derive(Clone, Deserialize)]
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
    #[serde(deserialize_with = "compact_bytes::deserialize")]
    dedup: Vec<u8>,
}

#[derive(Serialize)]
struct EncodedListenerSnapshot<'a> {
    worker_id: WorkerId,
    dp_rank: u32,
    endpoint: &'a str,
    block_size: u32,
    engine_owned_mm_identity: bool,
    mm_request_cache_scope: bool,
    idempotent_stores: bool,
    watermark: u64,
    normalizer: EncodedZmqNormalizerSnapshot<'a>,
    dedup: EncodedBytes<'a>,
}

impl Serialize for ListenerSnapshot {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.encoded(SnapshotByteEncoding::Bytes)
            .serialize(serializer)
    }
}

impl ListenerSnapshot {
    fn encoded(&self, encoding: SnapshotByteEncoding) -> EncodedListenerSnapshot<'_> {
        EncodedListenerSnapshot {
            worker_id: self.worker_id,
            dp_rank: self.dp_rank,
            endpoint: &self.endpoint,
            block_size: self.block_size,
            engine_owned_mm_identity: self.engine_owned_mm_identity,
            mm_request_cache_scope: self.mm_request_cache_scope,
            idempotent_stores: self.idempotent_stores,
            watermark: self.watermark,
            normalizer: self.normalizer.encoded(encoding),
            dedup: EncodedBytes::new(&self.dedup, encoding),
        }
    }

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
        enum StagedSnapshot {
            Missing,
            ChangedSource,
            Matched(Arc<ListenerSnapshot>),
        }

        let source = (key.clone(), WorkerWithDpRank::new(worker_id, dp_rank));
        let staged = {
            let mut recovered = self.recovered.lock();
            match recovered.get(&source) {
                Some(snapshot) if !snapshot.matches(record) => {
                    recovered.remove(&source);
                    StagedSnapshot::ChangedSource
                }
                Some(snapshot) => StagedSnapshot::Matched(Arc::clone(snapshot)),
                None => StagedSnapshot::Missing,
            }
        };
        match staged {
            StagedSnapshot::ChangedSource => {
                self.legacy_recovered.lock().remove(&source);
                record
                    .indexer()
                    .remove_worker_dp_rank(worker_id, dp_rank)
                    .await;
                tracing::warn!(
                    worker_id,
                    dp_rank,
                    "Discarded peer state for a changed KV source"
                );
            }
            StagedSnapshot::Matched(snapshot) => {
                let decoded = snapshot.decode()?;
                *record.ingest.lock().await = decoded;
                record
                    .watermark
                    .store(snapshot.watermark, Ordering::Release);
                self.recovered.lock().remove(&source);
                self.legacy_recovered.lock().remove(&source);
            }
            StagedSnapshot::Missing => {
                let legacy = self.legacy_recovered.lock().remove(&source);
                if record.mm_request_cache_scope {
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

    #[cfg(all(test, feature = "http", feature = "peer-recovery"))]
    pub(crate) async fn dump_with_normalization(&self) -> Result<serde_json::Value> {
        self.dump_with_normalization_encoding(SnapshotByteEncoding::Bytes)
            .await
    }

    #[cfg(feature = "http")]
    pub(crate) async fn dump_with_normalization_encoding(
        &self,
        encoding: SnapshotByteEncoding,
    ) -> Result<serde_json::Value> {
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
                Arc::new(ListenerSnapshot::capture(
                    *worker_id, *dp_rank, record, state,
                )?),
            ));
        }
        snapshots.extend(
            self.recovered
                .lock()
                .iter()
                .map(|((key, _), snapshot)| (key.clone(), Arc::clone(snapshot))),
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
            append_snapshot(&mut dump, &key, &snapshot, encoding)?;
        }
        Ok(dump)
    }
}

#[cfg(feature = "http")]
fn append_snapshot(
    dump: &mut serde_json::Value,
    key: &RoutingPartitionId,
    snapshot: &ListenerSnapshot,
    encoding: SnapshotByteEncoding,
) -> Result<()> {
    let map_key = format!("{}:{}", key.model_name, key.routing_group);
    if let Some(snapshots) = dump[&map_key]["normalization_state"].as_array_mut() {
        snapshots.push(serde_json::to_value(snapshot.encoded(encoding))?);
    }
    Ok(())
}

#[cfg(all(test, feature = "http"))]
mod tests {
    use dynamo_kv_events::event::{KvCacheRemoveData, KvCacheStoreData, KvCacheStoredBlockData};
    use dynamo_kv_events::residency::{ResidencyDomain, StorageTier};
    use dynamo_kv_events::zmq_wire::{EventDedupFilter, EventDedupPolicy};
    use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
    use serde_json::json;

    use super::*;

    #[derive(Clone, Serialize, Deserialize)]
    struct LegacyNormalizerWire {
        version: u32,
        #[serde(with = "serde_bytes")]
        state: Vec<u8>,
    }

    #[derive(Clone, Serialize, Deserialize)]
    struct LegacyListenerSnapshotWire {
        worker_id: WorkerId,
        dp_rank: u32,
        endpoint: String,
        block_size: u32,
        engine_owned_mm_identity: bool,
        mm_request_cache_scope: bool,
        idempotent_stores: bool,
        watermark: u64,
        normalizer: LegacyNormalizerWire,
        dedup: Vec<u8>,
    }

    fn filter_dedup(dedup: &mut EventDedupFilter, hash: u64) -> bool {
        dedup
            .filter_remove_in_domain(
                1,
                StorageTier::Device,
                ResidencyDomain::Worker,
                EventDedupPolicy::RefCounted,
                KvCacheRemoveData {
                    block_hashes: vec![ExternalSequenceBlockHash(hash)],
                },
            )
            .is_some()
    }

    async fn register_populated_listener(
        registry: &WorkerRegistry,
    ) -> (zmq::Socket, WorkerWithDpRank, Arc<ListenerRecord>) {
        let zmq_ctx = zmq::Context::new();
        let publisher = zmq_ctx.socket(zmq::PUB).unwrap();
        publisher.set_linger(0).unwrap();
        publisher.bind("tcp://127.0.0.1:*").unwrap();
        let endpoint = publisher.get_last_endpoint().unwrap().unwrap();
        registry
            .register(
                7,
                endpoint,
                1,
                "model".to_string(),
                "default".to_string(),
                4,
                None,
                true,
                true,
                false,
            )
            .await
            .unwrap();
        let worker = WorkerWithDpRank::new(7, 1);
        let record = registry.record_for_test(7, 1).unwrap();
        let mut state = ListenerIngestState::new(4, true, true);
        let raw = rmp_serde::from_slice(
            &rmp_serde::to_vec_named(&json!({
                "type": "BlockStored", "block_hashes": [100], "token_ids": [1, 2, 3, 4],
                "block_size": 4, "medium": "GPU", "cache_salt": "tenant-a"
            }))
            .unwrap(),
        )
        .unwrap();
        state.normalizer.normalize(raw, 1, worker).unwrap();
        let store = KvCacheStoreData {
            parent_hash: None,
            start_position: None,
            blocks: vec![KvCacheStoredBlockData {
                block_hash: ExternalSequenceBlockHash(5001),
                tokens_hash: LocalBlockHash(50010),
                mm_extra_info: None,
            }],
        };
        for _ in 0..2 {
            state.dedup.track_store_in_domain(
                1,
                StorageTier::Device,
                ResidencyDomain::Worker,
                EventDedupPolicy::RefCounted,
                &store,
            );
        }
        *record.ingest.lock().await = state;
        (publisher, worker, record)
    }

    #[tokio::test]
    async fn listener_snapshot_round_trips_compact_json_integer_array_json_and_binary() {
        let cancel = tokio_util::sync::CancellationToken::new();
        let registry = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        let (_publisher, _worker, record) = register_populated_listener(&registry).await;
        record.watermark.store(42, Ordering::Release);

        let snapshot = {
            let guard = record.ingest.lock().await;
            ListenerSnapshot::capture(7, 1, &record, &guard).unwrap()
        };

        // 1. Default JSON serialization emits legacy `[u8]` integer arrays readable by
        //    pre-compact `serde_bytes` + `Vec<u8>` readers.
        let default_val = serde_json::to_value(&snapshot).unwrap();
        assert!(default_val["normalizer"]["state"].is_array());
        assert!(default_val["dedup"].is_array());
        let default_json = serde_json::to_string(&snapshot).unwrap();
        let from_default: ListenerSnapshot = serde_json::from_str(&default_json).unwrap();
        assert_eq!(
            (
                from_default.watermark,
                &from_default.normalizer,
                &from_default.dedup
            ),
            (42, &snapshot.normalizer, &snapshot.dedup)
        );
        let legacy_wire: LegacyListenerSnapshotWire = serde_json::from_str(&default_json).unwrap();
        assert_eq!(legacy_wire.dedup, snapshot.dedup);

        // 2. Opt-in compact base64 JSON emits base64 strings for both opaque buffers.
        let compact = snapshot.encoded(SnapshotByteEncoding::Base64);
        let json_val = serde_json::to_value(&compact).unwrap();
        assert!(json_val["normalizer"]["state"].is_string());
        assert!(json_val["dedup"].is_string());
        let json_str = serde_json::to_string(&compact).unwrap();
        let from_json: ListenerSnapshot = serde_json::from_str(&json_str).unwrap();
        assert_eq!(
            (from_json.watermark, &from_json.normalizer, &from_json.dedup),
            (42, &snapshot.normalizer, &snapshot.dedup)
        );

        // 3. Binary MessagePack embeds raw bytes verbatim for both default and opt-in
        //    compact views, and still decodes legacy array-encoded `dedup`.
        for mp_bytes in [
            rmp_serde::to_vec_named(&snapshot).unwrap(),
            rmp_serde::to_vec_named(&compact).unwrap(),
        ] {
            assert!(
                mp_bytes
                    .windows(legacy_wire.normalizer.state.len())
                    .any(|w| w == legacy_wire.normalizer.state.as_slice())
            );
            assert!(
                mp_bytes
                    .windows(snapshot.dedup.len())
                    .any(|w| w == snapshot.dedup.as_slice())
            );
            let decoded: ListenerSnapshot = rmp_serde::from_slice(&mp_bytes).unwrap();
            assert_eq!(
                (&decoded.normalizer, &decoded.dedup),
                (&snapshot.normalizer, &snapshot.dedup)
            );
        }
        let from_legacy_mp: ListenerSnapshot =
            rmp_serde::from_slice(&rmp_serde::to_vec_named(&legacy_wire).unwrap()).unwrap();
        assert_eq!(
            (&from_legacy_mp.normalizer, &from_legacy_mp.dedup),
            (&snapshot.normalizer, &snapshot.dedup)
        );

        // 4. Pre-compact reader fails closed if handed opt-in compact base64 JSON.
        assert!(serde_json::from_str::<LegacyListenerSnapshotWire>(&json_str).is_err());
        let old_norm: LegacyNormalizerWire =
            serde_json::from_value(json_val["normalizer"].clone()).unwrap();
        assert!(rmp_serde::from_slice::<ZmqEventNormalizer>(&old_norm.state).is_err());

        // 5. Decoded dedup state retains refcount=2.
        let mut decoded = from_json.decode().unwrap();
        assert!(!filter_dedup(&mut decoded.dedup, 5001));
        assert!(filter_dedup(&mut decoded.dedup, 5001));
        cancel.cancel();
    }

    #[tokio::test]
    async fn restore_listener_failure_preserves_live_state_and_staged_snapshot() {
        let cancel = tokio_util::sync::CancellationToken::new();
        let registry = WorkerRegistry::new_with_cancel_token(1, cancel.clone());
        let key = RoutingPartitionId::new("model", "default");
        let (_publisher, worker, record) = register_populated_listener(&registry).await;
        record.watermark.store(17, Ordering::Release);

        let valid = {
            let guard = record.ingest.lock().await;
            ListenerSnapshot::capture(7, 1, &record, &guard).unwrap()
        };
        let mut corrupt_dedup = valid.clone();
        corrupt_dedup.watermark = 999;
        corrupt_dedup.dedup = vec![0xc1, 0xff, 0x00];

        let mut corrupt_norm = valid;
        corrupt_norm.watermark = 998;
        corrupt_norm.normalizer =
            serde_json::from_value(json!({"version": 2, "state": [0xc1, 0xff]})).unwrap();

        for (bad_snapshot, expected_err) in [
            (corrupt_dedup, "invalid peer listener dedup state"),
            (corrupt_norm, "wrong msgpack marker Reserved"),
        ] {
            let source = (key.clone(), worker);
            registry
                .recovered
                .lock()
                .insert(source.clone(), Arc::new(bad_snapshot));
            let err = registry
                .restore_listener(&key, 7, 1, &record)
                .await
                .unwrap_err();
            assert!(format!("{err:#}").contains(expected_err), "{err:#}");
            assert_eq!(record.watermark.load(Ordering::Acquire), 17);
            assert!(
                registry.recovered.lock().contains_key(&source),
                "failed restore_listener must leave staged recovery entry untouched"
            );
        }

        let mut guard = record.ingest.lock().await;
        assert!(!filter_dedup(&mut guard.dedup, 5001));
        assert!(filter_dedup(&mut guard.dedup, 5001));
        cancel.cancel();
    }
}
