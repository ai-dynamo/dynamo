// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The tokenless host-tier store fill (`tokenless_fill`), through the normalizer.

use rstest::rstest;

use crate::event::{KvCacheEventData, KvCacheStoreData, KvCacheStoredBlockData};
use crate::residency::StorageTier;
use dynamo_kv_hashing::ExternalSequenceBlockHash;
use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
use dynamo_router_protocol::worker::WorkerWithDpRank;

use super::extra_keys::fold_block_hash;
use super::*;

const BLOCK: u32 = 4;

fn worker() -> WorkerWithDpRank {
    WorkerWithDpRank::new(7, 0)
}

fn store(hashes: &[u64], parent: Option<u64>, tokens: Vec<u32>, medium: &str) -> RawKvEvent {
    RawKvEvent::BlockStored {
        block_hashes: hashes
            .iter()
            .copied()
            .map(BlockHashValue::Unsigned)
            .collect(),
        parent_block_hash: parent.map(BlockHashValue::Unsigned),
        token_ids: tokens,
        block_size: BLOCK as usize,
        medium: Some(medium.to_string()),
        lora_name: None,
        cache_namespace: None,
        request_cache_salt: None,
        block_mm_infos: None,
        lookahead_tokens: None,
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
        session_id: None,
        extra_key_folds: None,
    }
}

fn device_store(hashes: &[u64], parent: Option<u64>) -> RawKvEvent {
    store(hashes, parent, tokens(hashes.len()), "GPU")
}

/// A lazy-offload CPU store: block hashes only.
fn tokenless_host_store(hashes: &[u64]) -> RawKvEvent {
    store(hashes, None, Vec::new(), "CPU")
}

fn device_removal(hashes: &[u64]) -> RawKvEvent {
    RawKvEvent::BlockRemoved {
        block_hashes: hashes
            .iter()
            .copied()
            .map(BlockHashValue::Unsigned)
            .collect(),
        medium: Some("GPU".to_string()),
        group_idx: None,
        kv_cache_spec_kind: None,
        kv_cache_spec_sliding_window: None,
        locality: None,
        ownership: None,
    }
}

/// Tokens for `blocks` full blocks.
fn tokens(blocks: usize) -> Vec<u32> {
    (1..=(blocks * BLOCK as usize) as u32).collect()
}

fn stored_by(
    normalizer: &mut ZmqEventNormalizer,
    raw: RawKvEvent,
    worker: WorkerWithDpRank,
) -> KvCacheStoreData {
    let event = normalizer
        .normalize(raw, 0, worker)
        .expect("the store is normalized");
    match event.event.data {
        KvCacheEventData::Stored(store) => store,
        other => panic!("expected a store, got {other:?}"),
    }
}

fn stored(normalizer: &mut ZmqEventNormalizer, raw: RawKvEvent) -> KvCacheStoreData {
    stored_by(normalizer, raw, worker())
}

fn removed(normalizer: &mut ZmqEventNormalizer, hashes: &[u64]) {
    normalizer
        .normalize(device_removal(hashes), 0, worker())
        .expect("the removal is normalized");
}

fn filled(normalizer: &mut ZmqEventNormalizer, hash: u64) -> bool {
    !stored(normalizer, tokenless_host_store(&[hash]))
        .blocks
        .is_empty()
}

/// What a vLLM device store carries besides its hashes and tokens.
#[derive(Clone, Copy, Debug, Default)]
struct Identity {
    lora_name: Option<&'static str>,
    cache_namespace: Option<&'static str>,
    request_cache_salt: Option<&'static str>,
    lookahead: u32,
    /// The second block holds an extra key a request cannot reproduce.
    fold_second: bool,
}

/// A host copy is indexed as the device block it copies: under the local hash a request
/// computes, with the device block's parent. The salt case fails if the copy took the engine's
/// namespace instead of the salt that conversion selects.
#[rstest]
#[case::plain(Identity::default())]
#[case::request_cache_salt(Identity {
    cache_namespace: Some("engine"),
    request_cache_salt: Some("tenant-b"),
    ..Identity::default()
})]
#[case::lora(Identity { lora_name: Some("adapter-a"), ..Identity::default() })]
#[case::lookahead(Identity { lookahead: 1, ..Identity::default() })]
#[case::extra_key_fold(Identity { fold_second: true, ..Identity::default() })]
fn host_copy_takes_the_router_identity_of_the_device_block(#[case] identity: Identity) {
    let mut normalizer =
        ZmqEventNormalizer::new(BLOCK).with_hash_lookahead_tokens(Some(identity.lookahead));
    // The last block's lookahead window follows its tokens.
    let mut tokens = tokens(2);
    tokens.extend((0..identity.lookahead).map(|offset| 1_000 + offset));
    let mut device = store(&[101, 102], Some(100), tokens.clone(), "GPU");
    if let RawKvEvent::BlockStored {
        lora_name,
        cache_namespace,
        request_cache_salt,
        lookahead_tokens,
        extra_key_folds,
        ..
    } = &mut device
    {
        *lora_name = identity.lora_name.map(str::to_owned);
        *cache_namespace = identity.cache_namespace.map(str::to_owned);
        *request_cache_salt = identity
            .request_cache_salt
            .map(|salt| Some(salt.to_owned()));
        *lookahead_tokens = Some(identity.lookahead);
        *extra_key_folds = identity.fold_second.then(|| vec![false, true]);
    }
    let device = stored(&mut normalizer, device);

    let mut expected = compute_block_hash_for_seq(
        &tokens,
        BLOCK,
        BlockHashOptions {
            lora_name: identity.lora_name,
            cache_namespace: identity.request_cache_salt.or(identity.cache_namespace),
            lookahead_tokens: Some(identity.lookahead),
            ..Default::default()
        },
    );
    if identity.fold_second {
        expected[1] = fold_block_hash(expected[1], 102);
    }
    let device_hashes: Vec<_> = device
        .blocks
        .iter()
        .map(|block| block.tokens_hash)
        .collect();
    assert_eq!(device_hashes, expected);

    for (position, (hash, parent)) in [(101, 100), (102, 101)].into_iter().enumerate() {
        let event = normalizer
            .normalize(tokenless_host_store(&[hash]), 0, worker())
            .unwrap();
        assert_eq!(event.placement.tier, StorageTier::HostPinned);
        let KvCacheEventData::Stored(host) = event.event.data else {
            panic!("expected a store");
        };
        assert_eq!(host.parent_hash, Some(ExternalSequenceBlockHash(parent)));
        assert_eq!(host.blocks, [device.blocks[position].clone()]);
    }
    assert_eq!(normalizer.tokenless_fill.counts(), (2, 0, 0));
}

/// The fill records device stores from a worker rank's first event: vLLM publishes the first
/// tokenless host copy only once the GPU cache has filled, and it copies blocks stored long
/// before. Host stores that lazy offload does not publish are left to conversion and not counted.
#[test]
fn host_copy_of_a_block_stored_before_any_host_store_is_filled() {
    let mut normalizer = ZmqEventNormalizer::new(BLOCK);
    // vLLM's OffloadingConnector placeholder has no block size; it passes only before the
    // worker's first full block.
    let mut placeholder = tokenless_host_store(&[101]);
    if let RawKvEvent::BlockStored { block_size, .. } = &mut placeholder {
        *block_size = 0;
    }
    assert!(stored(&mut normalizer, placeholder).blocks.is_empty());
    stored(&mut normalizer, device_store(&[101], None));
    assert_eq!(normalizer.tokenless_fill.tracked(), 1);
    let with_tokens = store(&[101], None, tokens(1), "CPU");
    assert_eq!(stored(&mut normalizer, with_tokens).blocks.len(), 1);
    assert_eq!(normalizer.tokenless_fill.counts(), (0, 0, 0));

    assert!(filled(&mut normalizer, 101));
    assert_eq!(normalizer.tokenless_fill.counts(), (1, 0, 0));
}

/// vLLM can cache one hash in two device blocks and removes each, so the host copy is filled
/// until the last device copy is removed.
#[test]
fn host_copy_is_filled_while_a_device_copy_remains() {
    let mut normalizer = ZmqEventNormalizer::new(BLOCK);
    stored(&mut normalizer, device_store(&[101], None));
    stored(&mut normalizer, device_store(&[101], None));
    removed(&mut normalizer, &[101]);
    assert!(filled(&mut normalizer, 101));
    removed(&mut normalizer, &[101]);
    assert!(!filled(&mut normalizer, 101));
    assert_eq!(normalizer.tokenless_fill.tracked(), 0);
}

/// A clear drops one worker rank's blocks, and a rank's host copy is filled only from its own
/// device stores.
#[test]
fn blocks_are_kept_per_worker_rank_until_its_clear() {
    let mut normalizer = ZmqEventNormalizer::new(BLOCK);
    let other = WorkerWithDpRank::new(7, 1);
    stored(&mut normalizer, device_store(&[101], None));
    stored_by(&mut normalizer, device_store(&[201], None), other);
    assert!(
        stored_by(&mut normalizer, tokenless_host_store(&[101]), other)
            .blocks
            .is_empty()
    );
    assert_eq!(normalizer.tokenless_fill.tracked(), 2);

    let clear = RawKvEvent::AllBlocksCleared { ownership: None };
    normalizer.normalize(clear, 0, worker()).unwrap();
    assert_eq!(normalizer.tokenless_fill.tracked(), 1);
    assert!(!filled(&mut normalizer, 101));
    assert_eq!(
        stored_by(&mut normalizer, tokenless_host_store(&[201]), other)
            .blocks
            .len(),
        1
    );
}

/// The device blocks are not in a snapshot. A restored normalizer starts the fill with empty
/// tables and on by default, and takes the configuration its caller applies again.
#[test]
fn restored_normalizer_fills_with_the_configuration_applied_again() {
    let mut original = ZmqEventNormalizer::new(BLOCK);
    stored(&mut original, device_store(&[101], None));
    let snapshot = original.snapshot().unwrap();
    for (config, fills) in [
        (None, true),
        (Some(TokenlessFillConfig::default()), true),
        (Some(TokenlessFillConfig::disabled()), false),
    ] {
        let restored =
            ZmqEventNormalizer::restore_snapshot(&snapshot, BLOCK, false, false).unwrap();
        let mut restored = match config {
            Some(config) => restored.with_tokenless_fill(config),
            None => restored,
        };
        assert!(!filled(&mut restored, 101), "{config:?}");
        stored(&mut restored, device_store(&[102], Some(101)));
        assert_eq!(filled(&mut restored, 102), fills, "{config:?}");
    }
}

/// A clone, which a listener encodes a snapshot from, keeps the configuration and starts with
/// empty tables; the original keeps its blocks.
#[test]
fn clone_starts_the_fill_empty_with_the_same_configuration() {
    for config in [
        TokenlessFillConfig::disabled(),
        TokenlessFillConfig::default(),
    ] {
        let mut original = ZmqEventNormalizer::new(BLOCK).with_tokenless_fill(config);
        stored(&mut original, device_store(&[101], None));
        let mut clone = original.clone();
        assert_eq!(clone.tokenless_fill.tracked(), 0);
        assert_eq!(filled(&mut original, 101), config.enabled);
        // The clone fills only from the device stores it records itself.
        assert!(!filled(&mut clone, 101));
        stored(&mut clone, device_store(&[102], Some(101)));
        assert_eq!(filled(&mut clone, 102), config.enabled, "{config:?}");
    }
}

/// Each block of a device store is recorded under its own parent, and a host store of several
/// hashes is filled as one chain, up to the first hash that does not continue it.
#[test]
fn stores_of_several_blocks_are_recorded_and_filled_as_chains() {
    let mut normalizer = ZmqEventNormalizer::new(BLOCK);
    let device = stored(&mut normalizer, device_store(&[101, 102, 103], Some(100)));

    let host = stored(&mut normalizer, tokenless_host_store(&[102, 103]));
    assert_eq!(host.parent_hash, Some(ExternalSequenceBlockHash(101)));
    assert_eq!(host.blocks, device.blocks[1..]);

    let host = stored(&mut normalizer, tokenless_host_store(&[101, 103, 102]));
    assert_eq!(host.parent_hash, Some(ExternalSequenceBlockHash(100)));
    assert_eq!(host.blocks, device.blocks[..1]);

    // A store whose first hash is unknown, or that names another parent, is left to conversion.
    assert!(
        stored(&mut normalizer, tokenless_host_store(&[104, 101]))
            .blocks
            .is_empty()
    );
    let named_parent = store(&[102], Some(555), Vec::new(), "CPU");
    assert!(stored(&mut normalizer, named_parent).blocks.is_empty());
    // Filled 2 + 1; missed 2 after the break, 2 unknown and 1 with another parent.
    assert_eq!(normalizer.tokenless_fill.counts(), (3, 5, 0));
}

/// A host store with its own tokens is hashed from them, as before.
#[test]
fn host_stores_with_tokens_are_converted_from_them() {
    let mut normalizer = ZmqEventNormalizer::new(BLOCK);
    let device = stored(&mut normalizer, device_store(&[101], None));
    let own_tokens = vec![9, 8, 7, 6];
    let host = stored(
        &mut normalizer,
        store(&[101], Some(55), own_tokens.clone(), "CPU"),
    );
    assert_eq!(host.parent_hash, Some(ExternalSequenceBlockHash(55)));
    let expected = compute_block_hash_for_seq(&own_tokens, BLOCK, BlockHashOptions::default());
    assert_eq!(host.blocks[0].tokens_hash, expected[0]);
    assert_ne!(host.blocks[0].tokens_hash, device.blocks[0].tokens_hash);
    assert_eq!(normalizer.tokenless_fill.counts().0, 0);
}

/// With the fill off, a tokenless host store converts as without the fill: a store that indexes
/// nothing. The same events fill it when the fill is on.
#[test]
fn disabled_fill_leaves_tokenless_host_stores_unindexed() {
    for config in [
        TokenlessFillConfig::disabled(),
        TokenlessFillConfig::default(),
    ] {
        let mut normalizer = ZmqEventNormalizer::new(BLOCK).with_tokenless_fill(config);
        assert!(
            stored(&mut normalizer, tokenless_host_store(&[100]))
                .blocks
                .is_empty()
        );
        stored(&mut normalizer, device_store(&[101], Some(100)));
        let host = stored(&mut normalizer, tokenless_host_store(&[101]));
        if config.enabled {
            assert_eq!(host.parent_hash, Some(ExternalSequenceBlockHash(100)));
            assert_eq!(host.blocks.len(), 1);
        } else {
            assert_eq!(host.parent_hash, None);
            assert!(host.blocks.is_empty());
            assert_eq!(normalizer.tokenless_fill.tracked(), 0);
        }
    }
}

/// Each worker rank tracks at most `capacity` device blocks; a removal makes room again.
#[test]
fn capacity_bounds_the_device_blocks_of_each_worker_rank() {
    let config = TokenlessFillConfig {
        enabled: true,
        capacity: 2,
    };
    let mut normalizer = ZmqEventNormalizer::new(BLOCK).with_tokenless_fill(config);
    stored(&mut normalizer, device_store(&[101, 102, 103], None));
    stored_by(
        &mut normalizer,
        device_store(&[201, 202], None),
        WorkerWithDpRank::new(7, 1),
    );
    assert_eq!(normalizer.tokenless_fill.tracked(), 4);
    assert!(filled(&mut normalizer, 102));
    assert!(!filled(&mut normalizer, 103));

    removed(&mut normalizer, &[101]);
    stored(&mut normalizer, device_store(&[104], Some(103)));
    assert!(filled(&mut normalizer, 104));
    assert_eq!(normalizer.tokenless_fill.counts().2, 1);
}

/// A table that removals have mostly emptied gives its memory back.
#[test]
fn removals_shrink_a_mostly_empty_table() {
    let mut normalizer = ZmqEventNormalizer::new(BLOCK);
    let hashes: Vec<u64> = (1..=10_000).collect();
    stored(&mut normalizer, device_store(&hashes, None));
    let peak = normalizer.tokenless_fill.table_capacity(worker());
    assert!(peak >= 10_000);
    removed(&mut normalizer, &hashes[100..]);
    let shrunk = normalizer.tokenless_fill.table_capacity(worker());
    assert!(shrunk < peak / 16, "{shrunk} of {peak}");
    assert!(filled(&mut normalizer, 100));
}

#[test]
fn configuration_reads_the_canonical_booleans_and_a_positive_capacity() {
    use TokenlessFillConfig as Config;
    let default = Config::default();
    assert_eq!(Config::from_values(None, None), default);
    for off in ["0", "false", "False", "OFF", "no", " no "] {
        assert!(!Config::from_values(Some(off), None).enabled, "{off:?}");
    }
    for on in ["1", "true", "On", "YES"] {
        assert!(Config::from_values(Some(on), None).enabled, "{on:?}");
    }
    // An empty value keeps the default; another value is ignored with a warning.
    for kept in ["", " ", "disable", "2"] {
        assert_eq!(Config::from_values(Some(kept), None), default, "{kept:?}");
    }
    assert_eq!(Config::from_values(None, Some(" 1024 ")).capacity, 1024);
    for kept in ["", "0", "-1", "4Mi", "1e6"] {
        assert_eq!(Config::from_values(None, Some(kept)), default, "{kept:?}");
    }
}

/// The fill's memory and CPU cost, for the pull request. Run with
/// `cargo test --release -p dynamo-kv-events --lib tokenless_fill_cost -- --ignored --nocapture`.
#[test]
#[ignore = "measurement"]
fn tokenless_fill_cost() {
    use std::hint::black_box;
    use std::time::Instant;

    use super::tokenless_fill::{DeviceBlock, TokenlessFill};

    const ENGINE_BLOCK: u32 = 64;
    const BLOCKS: usize = 1 << 20;
    let worker = worker();
    let elapsed_per =
        |start: Instant, count: usize| start.elapsed().as_nanos() as f64 / count as f64;
    let sized = |mut raw: RawKvEvent| {
        if let RawKvEvent::BlockStored { block_size, .. } = &mut raw {
            *block_size = ENGINE_BLOCK as usize;
        }
        raw
    };
    // Engine hashes are uniform 64-bit values.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let hashes: Vec<u64> = (0..BLOCKS)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state ^ (state >> 29)
        })
        .collect();
    println!("tokenless fill, {BLOCKS} device blocks of one worker rank:");

    // The fill alone, on converted stores of 1 and 16 blocks.
    for store_blocks in [1, 16] {
        let stores: Vec<KvCacheStoreData> = hashes
            .chunks(store_blocks)
            .map(|chunk| KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: chunk
                    .iter()
                    .map(|&hash| KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(hash),
                        tokens_hash: dynamo_kv_hashing::LocalBlockHash(hash.rotate_left(7)),
                        mm_extra_info: None,
                    })
                    .collect(),
            })
            .collect();
        let removals: Vec<Vec<BlockHashValue>> = hashes
            .chunks(store_blocks)
            .map(|chunk| {
                chunk
                    .iter()
                    .copied()
                    .map(BlockHashValue::Unsigned)
                    .collect()
            })
            .collect();
        let host_stores: Vec<RawKvEvent> = hashes
            .iter()
            .map(|&hash| sized(tokenless_host_store(&[hash])))
            .collect();
        let mut fill = TokenlessFill::new(TokenlessFillConfig::default());

        let start = Instant::now();
        for store in &stores {
            fill.record_device_store(worker, black_box(store));
        }
        let record = elapsed_per(start, stores.len());
        assert_eq!(fill.tracked(), BLOCKS);
        let entry = std::mem::size_of::<(u64, DeviceBlock)>();
        // hashbrown: the capacity is 7/8 of the buckets, each one entry and one control byte.
        let table_bytes = fill.table_capacity(worker) / 7 * 8 * (entry + 1);

        let start = Instant::now();
        for raw in &host_stores {
            black_box(fill.fill_host_store(
                black_box(raw),
                StorageTier::HostPinned,
                0,
                worker,
                ENGINE_BLOCK,
            ));
        }
        let filled = elapsed_per(start, host_stores.len());

        let start = Instant::now();
        for removal in &removals {
            fill.forget_device_blocks(worker, black_box(removal));
        }
        let forget = elapsed_per(start, removals.len());
        assert_eq!(fill.tracked(), 0);

        if store_blocks == 1 {
            println!(
                "  memory: {entry} B entry + 1 control byte per bucket; {table_bytes} B of \
                 table = {:.1} B per tracked block (37.7 to 75.4 B over hashbrown's load range)",
                table_bytes as f64 / BLOCKS as f64
            );
            println!("  fill a one-block host store: {filled:.0} ns");
        }
        println!(
            "  {store_blocks}-block device stores: record {record:.0} ns per store \
             ({:.1} per block), forget {forget:.0} ns per removal ({:.1} per block)",
            record / store_blocks as f64,
            forget / store_blocks as f64
        );
    }

    // In context: 16-block device stores of 64-token blocks through the normalizer, which hashes
    // their tokens, with the fill off and recording; then one-block host copies converted from
    // their 64 tokens (fill off), or tokenless and filled.
    const STORES: usize = 1 << 14;
    const STORE_BLOCKS: u64 = 16;
    let device_stores = || -> Vec<RawKvEvent> {
        (0..STORES as u64)
            .map(|index| {
                let first = 1 + index * STORE_BLOCKS;
                let hashes: Vec<u64> = (first..first + STORE_BLOCKS).collect();
                let tokens = (0..ENGINE_BLOCK * STORE_BLOCKS as u32).collect();
                sized(store(&hashes, None, tokens, "GPU"))
            })
            .collect()
    };
    let mut timings = Vec::new();
    for config in [
        TokenlessFillConfig::disabled(),
        TokenlessFillConfig::default(),
    ] {
        let mut normalizer = ZmqEventNormalizer::new(ENGINE_BLOCK).with_tokenless_fill(config);
        let stores = device_stores();
        let start = Instant::now();
        for raw in stores {
            black_box(normalizer.normalize(raw, 0, worker));
        }
        let device = elapsed_per(start, STORES);
        let host_stores: Vec<RawKvEvent> = (1..=STORES as u64)
            .map(|hash| match config.enabled {
                true => sized(tokenless_host_store(&[hash])),
                false => sized(store(&[hash], None, (0..ENGINE_BLOCK).collect(), "CPU")),
            })
            .collect();
        let start = Instant::now();
        for raw in host_stores {
            let event = normalizer.normalize(raw, 0, worker);
            assert!(matches!(
                event.as_ref().map(|event| &event.event.data),
                Some(KvCacheEventData::Stored(store)) if store.blocks.len() == 1
            ));
            black_box(event);
        }
        timings.push((device, elapsed_per(start, STORES)));
    }
    println!(
        "  normalize a 16-block device store: {:.0} ns with the fill off, {:.0} ns recording",
        timings[0].0, timings[1].0
    );
    println!(
        "  normalize a one-block host store: {:.0} ns hashing 64 tokens, {:.0} ns filled",
        timings[0].1, timings[1].1
    );
}
