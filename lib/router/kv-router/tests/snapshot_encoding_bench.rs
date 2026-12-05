// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reproducible wire-shape benchmark comparing compact base64 JSON against
//! integer-array JSON (`serde_bytes` + `Vec<u8>`) on a synthetic representative
//! listener snapshot (normalizer aliases, namespaces, multi-tier residencies,
//! excluded blocks, and `EventDedupFilter` refcounts).
//!
//! Run in release mode:
//! ```bash
//! cargo test --locked -p dynamo-kv-router --features http,ingest-zmq --release \
//!   --test snapshot_encoding_bench -- --ignored --nocapture
//! ```

#![cfg(all(feature = "http", feature = "ingest-zmq"))]

use std::hint::black_box;
use std::time::{Duration, Instant};

use dynamo_kv_events::event::{KvCacheStoreData, KvCacheStoredBlockData};
use dynamo_kv_events::residency::{ResidencyDomain, StorageTier};
use dynamo_kv_events::zmq_wire::{
    BlockHashValue, EventDedupFilter, EventDedupPolicy, KvCacheSpecKind, RawKvEvent,
    SGLANG_MM_REQUEST_SALT_PREFIX, SnapshotByteEncoding, ZmqEventNormalizer, ZmqNormalizerSnapshot,
    compact_bytes,
};
use dynamo_kv_hashing::multimodal::MM_PAD_SHIFT_VALUE;
use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use serde::{Deserialize, Serialize};

#[derive(Clone, Deserialize)]
struct CompactListenerSnapshot {
    worker_id: WorkerId,
    dp_rank: u32,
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

impl Serialize for CompactListenerSnapshot {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        #[derive(Serialize)]
        struct Wire<'a> {
            worker_id: WorkerId,
            dp_rank: u32,
            endpoint: &'a str,
            block_size: u32,
            engine_owned_mm_identity: bool,
            mm_request_cache_scope: bool,
            idempotent_stores: bool,
            watermark: u64,
            normalizer: dynamo_kv_events::zmq_wire::EncodedZmqNormalizerSnapshot<'a>,
            dedup: compact_bytes::EncodedBytes<'a>,
        }
        Wire {
            worker_id: self.worker_id,
            dp_rank: self.dp_rank,
            endpoint: &self.endpoint,
            block_size: self.block_size,
            engine_owned_mm_identity: self.engine_owned_mm_identity,
            mm_request_cache_scope: self.mm_request_cache_scope,
            idempotent_stores: self.idempotent_stores,
            watermark: self.watermark,
            normalizer: self.normalizer.encoded(SnapshotByteEncoding::Base64),
            dedup: compact_bytes::EncodedBytes::new(&self.dedup, SnapshotByteEncoding::Base64),
        }
        .serialize(serializer)
    }
}

/// Exact pre-compact wire schema: `normalizer.state` uses `serde_bytes`, `dedup` is `Vec<u8>`.
#[derive(Clone, Serialize, Deserialize)]
struct LegacyNormalizerWire {
    version: u32,
    #[serde(with = "serde_bytes")]
    state: Vec<u8>,
}

#[derive(Clone, Serialize, Deserialize)]
struct LegacyListenerSnapshot {
    worker_id: WorkerId,
    dp_rank: u32,
    endpoint: String,
    block_size: u32,
    engine_owned_mm_identity: bool,
    #[serde(default)]
    mm_request_cache_scope: bool,
    idempotent_stores: bool,
    watermark: u64,
    normalizer: LegacyNormalizerWire,
    dedup: Vec<u8>,
}

#[derive(Deserialize)]
struct NormalizerFields {
    version: u32,
    #[serde(with = "compact_bytes")]
    state: Vec<u8>,
}

fn block_stored(
    hash: u64,
    parent: Option<u64>,
    tokens: Vec<u32>,
    medium: &str,
    ns: Option<String>,
    learn_group: bool,
) -> RawKvEvent {
    RawKvEvent::BlockStored {
        block_hashes: vec![BlockHashValue::Unsigned(hash)],
        parent_block_hash: parent.map(BlockHashValue::Unsigned),
        token_ids: tokens,
        block_size: 16,
        medium: Some(medium.to_string()),
        lora_name: None,
        cache_namespace: ns,
        request_cache_salt: None,
        block_mm_infos: None,
        is_eagle: None,
        group_idx: learn_group.then_some(0),
        kv_cache_spec_kind: learn_group.then_some(KvCacheSpecKind::FullAttention),
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        session_id: None,
    }
}

fn build_synthetic_snapshot(
    num_blocks: usize,
) -> (
    CompactListenerSnapshot,
    LegacyListenerSnapshot,
    usize,
    usize,
    usize,
) {
    let worker = WorkerWithDpRank::new(1, 0);
    let mut normalizer = ZmqEventNormalizer::new(16)
        .with_engine_owned_mm_identity(true)
        .with_mm_request_cache_scope(true);
    let mut dedup = EventDedupFilter::new();
    let namespaces: Vec<String> = (0..16)
        .map(|i| format!("{SGLANG_MM_REQUEST_SALT_PREFIX}{i:064x}"))
        .collect();

    let (mut seq, mut aliases, mut excluded, mut dedup_entries) = (1_u64, 0, 0, 0);
    for block_idx in 0..num_blocks {
        let (chain_idx, pos) = (block_idx / 8, block_idx % 8);
        let ns = &namespaces[chain_idx % namespaces.len()];
        let native_id = 1_000_u64 + block_idx as u64;
        let parent_id = (pos > 0).then_some(native_id - 1);
        let base_tok = (block_idx as u32).wrapping_mul(17);
        let tokens: Vec<u32> = (0..16).map(|i| base_tok.wrapping_add(i)).collect();
        let root_ns = (pos == 0).then(|| ns.clone());

        for (enabled, medium, learn) in [
            (true, "GPU", block_idx == 0),
            (block_idx.is_multiple_of(2), "CPU", false),
            (block_idx.is_multiple_of(10), "DISK", false),
        ] {
            if enabled {
                normalizer
                    .normalize(
                        block_stored(
                            native_id,
                            parent_id,
                            tokens.clone(),
                            medium,
                            root_ns.clone(),
                            learn,
                        ),
                        seq,
                        worker,
                    )
                    .expect("tier BlockStored must normalize");
                seq += 1;
            }
        }
        if pos == 0 && chain_idx.is_multiple_of(4) {
            let alias_id = 10_000_000_u64 + block_idx as u64;
            normalizer
                .normalize(
                    block_stored(alias_id, None, tokens, "GPU", Some(ns.clone()), false),
                    seq,
                    worker,
                )
                .expect("aliased GPU BlockStored must normalize");
            seq += 1;
            aliases += 1;
        }
        if block_idx.is_multiple_of(20) {
            let excl_id = 20_000_000_u64 + block_idx as u64;
            let mut excl_tokens = vec![MM_PAD_SHIFT_VALUE as u32 + (block_idx as u32 % 1024); 16];
            excl_tokens[15] = block_idx as u32;
            normalizer
                .normalize(
                    block_stored(excl_id, None, excl_tokens, "GPU", Some(ns.clone()), false),
                    seq,
                    worker,
                )
                .expect("excluded multimodal BlockStored must yield an empty removal");
            seq += 1;
            excluded += 1;
        }
        if block_idx.is_multiple_of(4) {
            let hash = 30_000_000_u64 + block_idx as u64;
            let store = KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: vec![KvCacheStoredBlockData {
                    block_hash: ExternalSequenceBlockHash(hash),
                    tokens_hash: LocalBlockHash(hash * 10),
                    mm_extra_info: None,
                }],
            };
            let tier = if block_idx.is_multiple_of(8) {
                StorageTier::Device
            } else {
                StorageTier::HostPinned
            };
            let count = if block_idx.is_multiple_of(12) { 2 } else { 1 };
            for _ in 0..count {
                dedup.track_store_in_domain(
                    0,
                    tier,
                    ResidencyDomain::Worker,
                    EventDedupPolicy::RefCounted,
                    &store,
                );
            }
            dedup_entries += 1;
        }
    }

    let norm_snapshot = normalizer.snapshot().unwrap();
    let norm_fields: NormalizerFields =
        serde_json::from_value(serde_json::to_value(&norm_snapshot).unwrap()).unwrap();
    let dedup_bytes = rmp_serde::to_vec_named(&dedup).unwrap();

    let compact = CompactListenerSnapshot {
        worker_id: 1,
        dp_rank: 0,
        endpoint: "tcp://127.0.0.1:5557".to_string(),
        block_size: 16,
        engine_owned_mm_identity: true,
        mm_request_cache_scope: true,
        idempotent_stores: false,
        watermark: seq,
        normalizer: norm_snapshot,
        dedup: dedup_bytes.clone(),
    };
    let legacy = LegacyListenerSnapshot {
        worker_id: compact.worker_id,
        dp_rank: compact.dp_rank,
        endpoint: compact.endpoint.clone(),
        block_size: compact.block_size,
        engine_owned_mm_identity: compact.engine_owned_mm_identity,
        mm_request_cache_scope: compact.mm_request_cache_scope,
        idempotent_stores: compact.idempotent_stores,
        watermark: compact.watermark,
        normalizer: LegacyNormalizerWire {
            version: norm_fields.version,
            state: norm_fields.state,
        },
        dedup: dedup_bytes,
    };
    (compact, legacy, aliases, excluded, dedup_entries)
}

fn time_med_p95<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> (f64, f64) {
    for _ in 0..warmup {
        f();
    }
    let mut samples: Vec<Duration> = (0..iters)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed()
        })
        .collect();
    samples.sort();
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    (
        ms(samples[samples.len() / 2]),
        ms(samples[((samples.len() - 1) * 95) / 100]),
    )
}

#[test]
#[ignore = "Wire-shape comparison on synthetic snapshots; run in --release with -- --ignored --nocapture"]
fn measure_snapshot_json_encoding() {
    println!(
        "=== Synthetic Representative ListenerSnapshot Wire-Shape Benchmark \
         (Not Serving Throughput) ==="
    );
    for &(num_blocks, warmup, iters) in &[(1_000, 5, 25), (10_000, 3, 15), (50_000, 2, 7)] {
        let (compact, legacy, aliases, excluded, dedup_entries) =
            build_synthetic_snapshot(num_blocks);
        let raw_norm = legacy.normalizer.state.len();
        let raw_dedup = compact.dedup.len();
        let raw_total = raw_norm + raw_dedup;

        let compact_json = serde_json::to_vec(&compact).unwrap();
        let legacy_json = serde_json::to_vec(&legacy).unwrap();
        let binary_mp = rmp_serde::to_vec_named(&compact).unwrap();

        // Verify identical decoded state across wire shapes + pre-compact fail-closed behavior.
        let dec_compact: CompactListenerSnapshot = serde_json::from_slice(&compact_json).unwrap();
        let dec_compat: CompactListenerSnapshot = serde_json::from_slice(&legacy_json).unwrap();
        let dec_old: LegacyListenerSnapshot = serde_json::from_slice(&legacy_json).unwrap();
        let dec_bin: CompactListenerSnapshot = rmp_serde::from_slice(&binary_mp).unwrap();
        assert_eq!(dec_compact.normalizer, compact.normalizer);
        assert_eq!(dec_compact.dedup, compact.dedup);
        assert_eq!(dec_compat.normalizer, compact.normalizer);
        assert_eq!(dec_compat.dedup, compact.dedup);
        assert_eq!(dec_old.normalizer.state, legacy.normalizer.state);
        assert_eq!(dec_old.dedup, compact.dedup);
        assert_eq!(dec_bin.normalizer, compact.normalizer);
        assert_eq!(dec_bin.dedup, compact.dedup);

        assert!(serde_json::from_slice::<LegacyListenerSnapshot>(&compact_json).is_err());
        let old_norm: LegacyNormalizerWire = serde_json::from_slice(
            &serde_json::to_vec(&compact.normalizer.encoded(SnapshotByteEncoding::Base64)).unwrap(),
        )
        .unwrap();
        assert!(rmp_serde::from_slice::<ZmqEventNormalizer>(&old_norm.state).is_err());

        let (enc_old_m, enc_old_p) = time_med_p95(warmup, iters, || {
            black_box(serde_json::to_vec(black_box(&legacy)).unwrap());
        });
        let (enc_new_m, enc_new_p) = time_med_p95(warmup, iters, || {
            black_box(serde_json::to_vec(black_box(&compact)).unwrap());
        });
        let (mat_old_m, mat_old_p) = time_med_p95(warmup, iters, || {
            let v = serde_json::to_value(black_box(&legacy)).unwrap();
            black_box(serde_json::to_vec(black_box(&v)).unwrap());
        });
        let (mat_new_m, mat_new_p) = time_med_p95(warmup, iters, || {
            let v = serde_json::to_value(black_box(&compact)).unwrap();
            black_box(serde_json::to_vec(black_box(&v)).unwrap());
        });
        let (dec_old_m, dec_old_p) = time_med_p95(warmup, iters, || {
            black_box(serde_json::from_slice::<LegacyListenerSnapshot>(&legacy_json).unwrap());
        });
        let (dec_compat_m, dec_compat_p) = time_med_p95(warmup, iters, || {
            black_box(serde_json::from_slice::<CompactListenerSnapshot>(&legacy_json).unwrap());
        });
        let (dec_new_m, dec_new_p) = time_med_p95(warmup, iters, || {
            black_box(serde_json::from_slice::<CompactListenerSnapshot>(&compact_json).unwrap());
        });

        let pct = (1.0 - (compact_json.len() as f64 / legacy_json.len() as f64)) * 100.0;
        let ratio = legacy_json.len() as f64 / compact_json.len() as f64;
        println!(
            "\n--- Scale: {num_blocks} mapped blocks (aliases={aliases}, namespaces=16, \
             tiers=GPU+50%CPU+10%DISK, excluded={excluded}, dedup_entries={dedup_entries}, \
             warmup={warmup}, iters={iters}) ---"
        );
        println!(
            "  Raw msgpack bytes:    normalizer={raw_norm}, dedup={raw_dedup}, total={raw_total}"
        );
        println!(
            "  Binary rmp_serde:     {} bytes (overhead over raw payloads: {} bytes)",
            binary_mp.len(),
            binary_mp.len().saturating_sub(raw_total)
        );
        println!("  Integer-array JSON:   {} bytes", legacy_json.len());
        println!(
            "  Compact base64 JSON:  {} bytes ({pct:.2}% smaller, {ratio:.2}x smaller)",
            compact_json.len()
        );
        println!(
            "  JSON encode (to_vec):                            \
             legacy med={enc_old_m:.3}ms p95={enc_old_p:.3}ms | \
             compact med={enc_new_m:.3}ms p95={enc_new_p:.3}ms | speedup={:.2}x",
            enc_old_m / enc_new_m,
        );
        println!(
            "  Snapshot JSON materialization (to_value+to_vec): \
             legacy med={mat_old_m:.3}ms p95={mat_old_p:.3}ms | \
             compact med={mat_new_m:.3}ms p95={mat_new_p:.3}ms | speedup={:.2}x",
            mat_old_m / mat_new_m,
        );
        println!(
            "  JSON decode (from_slice):                        \
             legacy-reader med={dec_old_m:.3}ms p95={dec_old_p:.3}ms | \
             compat-reader med={dec_compat_m:.3}ms p95={dec_compat_p:.3}ms | \
             compact med={dec_new_m:.3}ms p95={dec_new_p:.3}ms | speedup={:.2}x",
            dec_old_m / dec_new_m,
        );
    }
}
