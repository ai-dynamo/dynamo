// SPDX-FileCopyrightText: Copyright (c) 2024-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
#[allow(unused_imports)]
use bytes::Bytes;
#[allow(unused_imports)]
use dynamo_scheduler::host::RouterEventSink;
#[allow(unused_imports)]
use rmp_serde as rmps;
#[allow(unused_imports)]
use std::future::Future;
#[allow(unused_imports)]
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

#[cfg(test)]
mod test_event_processing {
    use super::*;
    use dynamo_kv_events::zmq_wire::StoredBlockOptions;
    use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};

    #[tokio::test]
    async fn publisher_readiness_and_fatal_termination_are_observable_when_idle() {
        for startup_succeeds in [false, true] {
            let (tx, _rx) = mpsc::unbounded_channel();
            let (startup_tx, startup) = oneshot::channel();
            let (finish_tx, finish_rx) = oneshot::channel::<()>();
            let processor_task = tokio::spawn(async move {
                if startup_succeeds {
                    let _ = startup_tx.send(());
                    let _ = finish_rx.await;
                }
            });
            let mut publisher = KvEventPublisher {
                kv_block_size: 1,
                source: None,
                cancellation_token: CancellationToken::new(),
                worker_id: 7,
                tx,
                next_event_id: Arc::new(AtomicU64::new(0)),
                startup: Some(startup),
                processor_handle: parking_lot::Mutex::new(Some(processor_task)),
            };
            let result = tokio::time::timeout(Duration::from_secs(1), publisher.ready())
                .await
                .expect("readiness must complete without data events");
            assert_eq!(result.is_ok(), startup_succeeds);
            drop(finish_tx);
            tokio::time::timeout(Duration::from_secs(1), publisher.terminated())
                .await
                .expect("fatal termination must be observable");
        }
    }

    #[test]
    fn test_publish_batch_preserves_optional_session_ids() {
        let (tx, mut rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = KvEventPublisher {
            kv_block_size: 1,
            source: None,
            cancellation_token: CancellationToken::new(),
            worker_id: 7,
            tx,
            next_event_id: Arc::new(AtomicU64::new(0)),
            startup: None,
            processor_handle: parking_lot::Mutex::new(None),
        };
        publisher
            .publish_batch_with_session_ids(
                [Some("a"), Some("b"), None]
                    .into_iter()
                    .enumerate()
                    .map(|(i, session)| {
                        (
                            KvCacheEvent {
                                event_id: i as u64,
                                dp_rank: 2,
                                data: KvCacheEventData::Stored(KvCacheStoreData {
                                    parent_hash: None,
                                    start_position: Some(0),
                                    blocks: Vec::new(),
                                }),
                            },
                            StorageTier::Device,
                            session.map(str::to_owned),
                        )
                    })
                    .collect(),
            )
            .unwrap();
        let batch = rx.try_recv().unwrap().into_events();
        assert_eq!(batch.len(), 3);
        for (event, session) in batch.into_iter().zip([Some("a"), Some("b"), None]) {
            let event = event.into_router_event().unwrap();
            assert_eq!(event.session_id.as_deref(), session);
            assert_eq!(event.worker_id, 7);
            assert_eq!(event.event.dp_rank, 2);
        }
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn test_publish_batch_ignores_empty_and_preserves_order() {
        let (tx, mut rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = KvEventPublisher {
            kv_block_size: 1,
            source: None,
            cancellation_token: CancellationToken::new(),
            worker_id: 7,
            tx,
            next_event_id: Arc::new(AtomicU64::new(0)),
            startup: None,
            processor_handle: parking_lot::Mutex::new(None),
        };

        publisher.publish_batch(Vec::new()).unwrap();
        assert!(matches!(
            rx.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));

        publisher
            .publish_batch(vec![
                KvCacheEvent {
                    event_id: 8,
                    data: KvCacheEventData::Cleared,
                    dp_rank: 1,
                },
                KvCacheEvent {
                    event_id: 9,
                    data: KvCacheEventData::Cleared,
                    dp_rank: 2,
                },
            ])
            .unwrap();
        let batch = rx.try_recv().unwrap().into_events();
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].event.event_id, 8);
        assert_eq!(batch[0].event.dp_rank, 1);
        assert_eq!(batch[1].event.event_id, 9);
        assert_eq!(batch[1].event.dp_rank, 2);
    }

    #[test]
    fn test_publish_batch_closed_channel_returns_original_events_in_order() {
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = KvEventPublisher {
            kv_block_size: 1,
            source: None,
            cancellation_token: CancellationToken::new(),
            worker_id: 7,
            tx,
            next_event_id: Arc::new(AtomicU64::new(0)),
            startup: None,
            processor_handle: parking_lot::Mutex::new(None),
        };
        drop(rx);

        let error = publisher
            .publish_batch(vec![
                KvCacheEvent {
                    event_id: 8,
                    data: KvCacheEventData::Cleared,
                    dp_rank: 1,
                },
                KvCacheEvent {
                    event_id: 9,
                    data: KvCacheEventData::Cleared,
                    dp_rank: 2,
                },
            ])
            .unwrap_err();

        assert_eq!(error.0.len(), 2);
        assert_eq!(error.0[0].event_id, 8);
        assert_eq!(error.0[0].dp_rank, 1);
        assert_eq!(error.0[1].event_id, 9);
        assert_eq!(error.0[1].dp_rank, 2);
    }

    #[test]
    fn test_publish_wraps_events_in_batches() {
        let (tx, mut rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = KvEventPublisher {
            kv_block_size: 1,
            source: None,
            cancellation_token: CancellationToken::new(),
            worker_id: 7,
            tx,
            next_event_id: Arc::new(AtomicU64::new(0)),
            startup: None,
            processor_handle: parking_lot::Mutex::new(None),
        };

        publisher
            .publish(KvCacheEvent {
                event_id: 10,
                data: KvCacheEventData::Cleared,
                dp_rank: 2,
            })
            .unwrap();
        let batch = rx.try_recv().unwrap().into_events();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].event.event_id, 10);
        assert_eq!(batch[0].event.dp_rank, 2);

        publisher
            .publish_batch_with_storage_tiers(vec![
                (
                    KvCacheEvent {
                        event_id: 10,
                        data: KvCacheEventData::Cleared,
                        dp_rank: 2,
                    },
                    StorageTier::Device,
                ),
                (
                    KvCacheEvent {
                        event_id: 11,
                        data: KvCacheEventData::Cleared,
                        dp_rank: 3,
                    },
                    StorageTier::HostPinned,
                ),
            ])
            .unwrap();

        let batch = rx.try_recv().unwrap().into_events();
        assert_eq!(
            batch
                .iter()
                .map(|event| event.event.event_id)
                .collect::<Vec<_>>(),
            vec![10, 11]
        );
        assert_eq!(
            batch[0].placement,
            Placement::local_worker(7, 2, StorageTier::Device)
        );
        assert_eq!(
            batch[1].placement,
            Placement::local_worker(7, 3, StorageTier::HostPinned)
        );
    }

    // ---------------------------------------------------------------------
    // create_stored_block_from_parts --------------------------------------
    // ---------------------------------------------------------------------
    #[test]
    fn test_create_stored_block_from_parts() {
        let kv_block_size = 4;
        let token_ids = vec![10, 20, 30, 40];
        let blk_hash = 0xdead_beef;

        let stored = create_stored_block_from_parts(
            kv_block_size,
            blk_hash,
            &token_ids,
            StoredBlockOptions::default(),
        );

        assert_eq!(stored.block_hash.0, blk_hash);
        let expected_hash =
            compute_block_hash_for_seq(&token_ids, 4, BlockHashOptions::default())[0];
        assert_eq!(stored.tokens_hash, expected_hash);
        assert!(stored.mm_extra_info.is_none());
    }

    #[test]
    fn test_create_stored_block_from_parts_with_cache_salt() {
        let kv_block_size = 4;
        let token_ids = vec![10, 20, 30, 40];

        let stored = create_stored_block_from_parts(
            kv_block_size,
            0xdead_beef,
            &token_ids,
            StoredBlockOptions {
                cache_namespace: Some("tenant-a"),
                ..Default::default()
            },
        );

        let expected_hash = compute_block_hash_for_seq(
            &token_ids,
            kv_block_size,
            BlockHashOptions {
                cache_namespace: Some("tenant-a"),
                ..Default::default()
            },
        )[0];
        let base_hash =
            compute_block_hash_for_seq(&token_ids, kv_block_size, BlockHashOptions::default())[0];

        assert_eq!(stored.tokens_hash, expected_hash);
        assert_ne!(stored.tokens_hash, base_hash);
    }

    // ---------------------------------------------------------------------
    // create_stored_blocks -------------------------------------------------
    // ---------------------------------------------------------------------
    #[test]
    fn test_create_stored_blocks_ok() {
        let kv_block_size = 4;
        // two blocks, each of size 4
        let token_ids = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let num_block_tokens = vec![4_u64, 4_u64];
        let block_hashes = vec![111_u64, 222_u64];

        let blocks = create_stored_blocks(
            kv_block_size,
            &token_ids,
            &num_block_tokens,
            &block_hashes,
            None,
            None,
            &Arc::new(AtomicU32::new(0)),
            None,
            None,
            None,
            None,
        );

        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].block_hash.0, 111);
        assert_eq!(blocks[1].block_hash.0, 222);

        let salted_blocks = create_stored_blocks(
            kv_block_size,
            &token_ids,
            &num_block_tokens,
            &block_hashes,
            None,
            Some("tenant-a"),
            &Arc::new(AtomicU32::new(0)),
            None,
            None,
            None,
            None,
        );
        for (block, tokens) in salted_blocks
            .iter()
            .zip(token_ids.chunks(kv_block_size as usize))
        {
            let expected = compute_block_hash_for_seq(
                tokens,
                kv_block_size,
                BlockHashOptions {
                    cache_namespace: Some("tenant-a"),
                    ..Default::default()
                },
            )[0];
            assert_eq!(block.tokens_hash, expected);
        }
    }

    #[test]
    fn test_create_stored_blocks_wrong_size_triggers_warning() {
        let kv_block_size = 4;
        let token_ids = vec![1, 2, 3, 4, 5, 6, 7];
        let num_block_tokens = vec![4_u64, 3_u64];
        let block_hashes = vec![111_u64, 222_u64];
        let warning_count = Arc::new(AtomicU32::new(0));

        let blocks = create_stored_blocks(
            kv_block_size,
            &token_ids,
            &num_block_tokens,
            &block_hashes,
            None,
            None,
            &warning_count,
            None,
            None,
            None,
            None,
        );

        // should early-exit as second has mismatch
        assert!(blocks.len() == 1);
        assert!(warning_count.load(Ordering::Relaxed) == 1)
    }

    // ---------------------------------------------------------------------
    // convert_event --------------------------------------------------------
    // ---------------------------------------------------------------------
    #[test]
    fn test_convert_event_block_stored() {
        let kv_block_size = 4;
        let raw_evt = RawKvEvent::BlockStored {
            block_hashes: vec![BlockHashValue::Unsigned(10), BlockHashValue::Unsigned(11)],
            parent_block_hash: Some(BlockHashValue::Unsigned(99)),
            token_ids: vec![1, 2, 3, 4, 5, 6, 7, 8],
            block_size: 4,
            medium: None,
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
        };

        let out = convert_event(
            raw_evt,
            42,
            kv_block_size,
            WorkerWithDpRank::from_worker_id(1),
            &Arc::new(AtomicU32::new(0)),
            None,
            None,
        )
        .unwrap();
        assert!(matches!(out.event.data, KvCacheEventData::Stored(_)));
    }

    #[test]
    fn test_convert_event_with_lora_name() {
        let kv_block_size = 4;
        let token_ids = vec![1, 2, 3, 4];

        let base_evt = RawKvEvent::BlockStored {
            block_hashes: vec![BlockHashValue::Unsigned(10)],
            parent_block_hash: None,
            token_ids: token_ids.clone(),
            block_size: 4,
            medium: None,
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
        };
        let lora_evt = RawKvEvent::BlockStored {
            block_hashes: vec![BlockHashValue::Unsigned(10)],
            parent_block_hash: None,
            token_ids: token_ids.clone(),
            block_size: 4,
            medium: None,
            lora_name: Some("my-lora".to_string()),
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
        };

        let wc = Arc::new(AtomicU32::new(0));
        let base_out = convert_event(
            base_evt,
            1,
            kv_block_size,
            WorkerWithDpRank::from_worker_id(1),
            &wc,
            None,
            None,
        )
        .unwrap();
        let lora_out = convert_event(
            lora_evt,
            2,
            kv_block_size,
            WorkerWithDpRank::from_worker_id(1),
            &wc,
            None,
            None,
        )
        .unwrap();

        let base_hash = match &base_out.event.data {
            KvCacheEventData::Stored(s) => s.blocks[0].tokens_hash,
            _ => panic!("expected Stored"),
        };
        let lora_hash = match &lora_out.event.data {
            KvCacheEventData::Stored(s) => s.blocks[0].tokens_hash,
            _ => panic!("expected Stored"),
        };
        assert_ne!(
            base_hash, lora_hash,
            "LoRA blocks must produce distinct tokens_hash"
        );
    }

    #[test]
    fn test_convert_event_lora_name_none_is_base_model() {
        let kv_block_size = 4;
        let token_ids = vec![1, 2, 3, 4];
        let wc = Arc::new(AtomicU32::new(0));

        let evt1 = RawKvEvent::BlockStored {
            block_hashes: vec![BlockHashValue::Unsigned(10)],
            parent_block_hash: None,
            token_ids: token_ids.clone(),
            block_size: 4,
            medium: None,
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
        };
        let evt2 = RawKvEvent::BlockStored {
            block_hashes: vec![BlockHashValue::Unsigned(10)],
            parent_block_hash: None,
            token_ids: token_ids.clone(),
            block_size: 4,
            medium: None,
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
        };

        let out1 = convert_event(
            evt1,
            1,
            kv_block_size,
            WorkerWithDpRank::from_worker_id(1),
            &wc,
            None,
            None,
        )
        .unwrap();
        let out2 = convert_event(
            evt2,
            2,
            kv_block_size,
            WorkerWithDpRank::from_worker_id(1),
            &wc,
            None,
            None,
        )
        .unwrap();

        let hash1 = match &out1.event.data {
            KvCacheEventData::Stored(s) => s.blocks[0].tokens_hash,
            _ => panic!("expected Stored"),
        };
        let hash2 = match &out2.event.data {
            KvCacheEventData::Stored(s) => s.blocks[0].tokens_hash,
            _ => panic!("expected Stored"),
        };
        assert_eq!(
            hash1, hash2,
            "Two base-model events with same tokens should produce same hash"
        );
    }

    #[test]
    fn test_backward_compat_deserialize_map_with_lora_id_no_lora_name() {
        #[derive(serde::Serialize)]
        struct OldFormatEvent {
            #[serde(rename = "type")]
            event_type: &'static str,
            block_hashes: Vec<u64>,
            parent_block_hash: Option<u64>,
            token_ids: Vec<u32>,
            block_size: usize,
            lora_id: Option<u64>,
        }

        let payload = rmps::to_vec(&OldFormatEvent {
            event_type: "BlockStored",
            block_hashes: vec![42],
            parent_block_hash: None,
            token_ids: vec![1, 2, 3, 4],
            block_size: 4,
            lora_id: Some(5),
        })
        .unwrap();

        let event: RawKvEvent = rmps::from_slice(&payload).unwrap();
        let RawKvEvent::BlockStored { lora_name, .. } = event else {
            panic!("expected BlockStored");
        };
        assert!(
            lora_name.is_none(),
            "old-format payloads with lora_id but no lora_name should deserialize with lora_name=None"
        );
    }

    #[test]
    fn test_backward_compat_deserialize_seq_with_lora_id_no_lora_name() {
        let payload = rmps::to_vec(&(
            "BlockStored",
            vec![42_u64],
            None::<u64>,
            vec![1_u32, 2, 3, 4],
            4_usize,
            Some(5_u64), // lora_id at position 5
                         // no medium, no lora_name — simulating an old producer
        ))
        .unwrap();

        let event: RawKvEvent = rmps::from_slice(&payload).unwrap();
        let RawKvEvent::BlockStored { lora_name, .. } = event else {
            panic!("expected BlockStored");
        };
        assert!(
            lora_name.is_none(),
            "old seq-format payloads with lora_id should deserialize with lora_name=None"
        );
    }

    #[test]
    fn test_convert_event_block_removed() {
        let kv_block_size = 4;
        let raw_evt = RawKvEvent::BlockRemoved {
            block_hashes: vec![BlockHashValue::Unsigned(123), BlockHashValue::Signed(456)],
            medium: None,
            group_idx: None,
            kv_cache_spec_kind: None,
            kv_cache_spec_sliding_window: None,
            locality: None,
            ownership: None,
        };
        let out = convert_event(
            raw_evt,
            7,
            kv_block_size,
            WorkerWithDpRank::from_worker_id(1),
            &Arc::new(AtomicU32::new(0)),
            None,
            None,
        )
        .unwrap();

        assert!(matches!(out.event.data, KvCacheEventData::Removed(_)));
    }

    #[test]
    fn test_convert_event_all_blocks_cleared() {
        let kv_block_size = 4;
        let raw_evt = RawKvEvent::AllBlocksCleared { ownership: None };
        let out = convert_event(
            raw_evt,
            1,
            kv_block_size,
            WorkerWithDpRank::from_worker_id(1),
            &Arc::new(AtomicU32::new(0)),
            None,
            None,
        )
        .unwrap();
        assert!(matches!(out.event.data, KvCacheEventData::Cleared));
        assert_eq!(out.placement.residency_domain, ResidencyDomain::Worker);
    }

    #[test]
    fn test_parse_mm_hash_from_extra_key() {
        assert_eq!(
            parse_mm_hash_from_extra_key(
                "0123456789abcdef000000000000000000000000000000000000000000000000"
            ),
            Some(0x0123_4567_89ab_cdef)
        );
        assert_eq!(
            parse_mm_hash_from_extra_key(
                "0123456789abcdef00112233445566778899aabbccddeefffedcba9876543210"
            ),
            None
        );
        assert_eq!(parse_mm_hash_from_extra_key("123"), None);
        assert_eq!(parse_mm_hash_from_extra_key("not_a_hash"), None);
    }

    #[test]
    fn test_extra_keys_to_block_mm_infos() {
        let mm_hash =
            "0123456789abcdef000000000000000000000000000000000000000000000000".to_string();
        let infos = extra_keys_to_block_mm_infos(Some(vec![
            Some(vec![ExtraKeyItem::Hash(mm_hash.clone())]),
            None,
            Some(vec![
                ExtraKeyItem::Hash("invalid".to_string()),
                ExtraKeyItem::Hash(mm_hash),
            ]),
        ]))
        .expect("expected parsed MM infos");

        assert_eq!(infos.len(), 3);
        assert_eq!(
            infos[0].as_ref().unwrap().mm_objects[0].mm_hash,
            0x0123_4567_89ab_cdef
        );
        assert!(infos[1].is_none());
        assert_eq!(
            infos[2].as_ref().unwrap().mm_objects[0].mm_hash,
            0x0123_4567_89ab_cdef
        );
    }

    #[test]
    fn test_seq_block_stored_field8_supports_extra_keys() {
        let mm_hash =
            "0123456789abcdef000000000000000000000000000000000000000000000000".to_string();
        let extra_keys_payload = rmps::to_vec(&(
            "BlockStored",
            vec![10_u64],
            None::<u64>,
            vec![1_u32, 2, 3, 4],
            4_usize,
            None::<u64>,
            None::<String>,
            None::<String>,
            vec![Some(vec![mm_hash])],
        ))
        .unwrap();
        let extra_keys_event: RawKvEvent = rmps::from_slice(&extra_keys_payload).unwrap();
        let RawKvEvent::BlockStored {
            lora_name,
            block_mm_infos,
            ..
        } = extra_keys_event
        else {
            panic!("expected BlockStored");
        };
        assert!(lora_name.is_none());
        assert_eq!(
            block_mm_infos.unwrap()[0].as_ref().unwrap().mm_objects[0].mm_hash,
            0x0123_4567_89ab_cdef
        );
    }

    #[test]
    fn test_seq_block_stored_field8_supports_tuple_extra_keys() {
        let mm_hash =
            "0123456789abcdef000000000000000000000000000000000000000000000000".to_string();
        let extra_keys_payload = rmps::to_vec(&(
            "BlockStored",
            vec![10_u64],
            None::<u64>,
            vec![1_u32, 2, 3, 4],
            4_usize,
            None::<u64>,
            None::<String>,
            None::<String>,
            vec![Some(vec![(mm_hash, 7_i64)])],
        ))
        .unwrap();
        let extra_keys_event: RawKvEvent = rmps::from_slice(&extra_keys_payload).unwrap();
        let RawKvEvent::BlockStored { block_mm_infos, .. } = extra_keys_event else {
            panic!("expected BlockStored");
        };
        assert_eq!(
            block_mm_infos.unwrap()[0].as_ref().unwrap().mm_objects[0].mm_hash,
            0x0123_4567_89ab_cdef
        );
    }

    #[test]
    fn test_map_block_stored_supports_extra_keys() {
        #[derive(serde::Serialize)]
        struct MapBlockStoredEvent {
            #[serde(rename = "type")]
            event_type: &'static str,
            block_hashes: Vec<u64>,
            parent_block_hash: Option<u64>,
            token_ids: Vec<u32>,
            block_size: usize,
            lora_id: Option<u64>,
            medium: Option<String>,
            lora_name: Option<String>,
            extra_keys: Option<Vec<Option<Vec<String>>>>,
        }

        let payload = rmps::to_vec(&MapBlockStoredEvent {
            event_type: "BlockStored",
            block_hashes: vec![10],
            parent_block_hash: None,
            token_ids: vec![1, 2, 3, 4],
            block_size: 4,
            lora_id: None,
            medium: Some("GPU".to_string()),
            lora_name: None,
            extra_keys: Some(vec![Some(vec![
                "0123456789abcdef000000000000000000000000000000000000000000000000".to_string(),
            ])]),
        })
        .unwrap();

        let event: RawKvEvent = rmps::from_slice(&payload).unwrap();
        let RawKvEvent::BlockStored { block_mm_infos, .. } = event else {
            panic!("expected BlockStored");
        };
        assert_eq!(
            block_mm_infos.unwrap()[0].as_ref().unwrap().mm_objects[0].mm_hash,
            0x0123_4567_89ab_cdef
        );
    }

    #[test]
    fn test_map_block_stored_supports_tuple_extra_keys() {
        type BlockTupleExtraKeys = Option<Vec<Option<Vec<(String, i64)>>>>;

        #[derive(serde::Serialize)]
        struct MapBlockStoredEvent {
            #[serde(rename = "type")]
            event_type: &'static str,
            block_hashes: Vec<u64>,
            parent_block_hash: Option<u64>,
            token_ids: Vec<u32>,
            block_size: usize,
            lora_id: Option<u64>,
            medium: Option<String>,
            lora_name: Option<String>,
            extra_keys: BlockTupleExtraKeys,
        }

        let mm_hash =
            "0123456789abcdef000000000000000000000000000000000000000000000000".to_string();
        let payload = rmps::to_vec(&MapBlockStoredEvent {
            event_type: "BlockStored",
            block_hashes: vec![10],
            parent_block_hash: None,
            token_ids: vec![1, 2, 3, 4],
            block_size: 4,
            lora_id: None,
            medium: Some("GPU".to_string()),
            lora_name: None,
            extra_keys: Some(vec![Some(vec![(mm_hash, 3)])]),
        })
        .unwrap();

        let event: RawKvEvent = rmps::from_slice(&payload).unwrap();
        let RawKvEvent::BlockStored { block_mm_infos, .. } = event else {
            panic!("expected BlockStored");
        };
        assert_eq!(
            block_mm_infos.unwrap()[0].as_ref().unwrap().mm_objects[0].mm_hash,
            0x0123_4567_89ab_cdef
        );
    }
}

#[cfg(test)]
mod tests_startup_helpers {
    use super::*;
    use bytes::Bytes;
    use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
    use dynamo_kv_indexer::host::{
        GetWorkersRequest, KvIndexer, KvIndexerInterface, WorkerKvQueryResponse,
    };
    use dynamo_runtime::discovery::{
        Discovery, DiscoveryQuery, EventSourceQuery, MockDiscovery, SharedMockRegistry,
    };
    use dynamo_runtime::transports::zmq::sockets::{bind_pub_socket, send_multipart};
    use std::sync::{Arc, Mutex};
    use tokio::sync::oneshot;

    // Type alias to resolve clippy::type_complexity warning
    type PublishedEvents = Arc<Mutex<Vec<(String, Vec<u8>)>>>;

    //--------------------------------------------------------------------
    // A tiny stand-in for Component that just records every publish call
    //--------------------------------------------------------------------
    #[derive(Default)]
    struct MockComponent {
        published: PublishedEvents,
    }

    impl MockComponent {
        fn new() -> (Self, PublishedEvents) {
            let published = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    published: published.clone(),
                },
                published,
            )
        }
    }

    impl RouterEventSink for MockComponent {
        fn publish_event(
            &self,
            event: &RouterEvent,
        ) -> impl Future<Output = anyhow::Result<()>> + Send {
            let bytes = rmp_serde::to_vec_named(event).unwrap();
            self.published
                .lock()
                .unwrap()
                .push((KV_EVENT_SUBJECT.to_string(), bytes));
            async { Ok(()) }
        }
    }

    fn local_gpu_event(worker_id: WorkerId, event: KvCacheEvent) -> Vec<PlacementEvent> {
        vec![PlacementEvent::local_gpu(worker_id, event)]
    }

    /// A source that publishes recurrent checkpoints makes its worker known as
    /// hybrid before the engine reports anything: the first event on the wire
    /// is a tagged store that names no checkpoint, flushed without waiting
    /// for the batching timeout, and the local indexer's dump carries the
    /// worker although it holds no checkpoint.
    #[tokio::test]
    async fn recurrent_source_announces_its_worker_before_any_engine_event() {
        use dynamo_kv_events::residency::{KvCacheGroupKind, KvCacheGroupTag};

        let worker = WorkerWithDpRank::new(7, 0);
        let token = CancellationToken::new();
        let local_indexer = Arc::new(LocalKvIndexer::new(
            token.clone(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            100,
        ));
        let (component, published) = MockComponent::new();
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let next_event_id = AtomicU64::new(0);

        announce_recurrent_worker(&tx, &local_indexer, worker, &next_event_id).unwrap();
        // The engine's first event follows the announcement.
        tx.send(PublisherInput::Events(local_gpu_event(
            worker.worker_id,
            KvCacheEvent {
                event_id: next_event_id.fetch_add(1, Ordering::SeqCst),
                dp_rank: 0,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: None,
                    start_position: None,
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(100),
                        tokens_hash: LocalBlockHash(200),
                        mm_extra_info: None,
                    }],
                }),
            },
        )))
        .unwrap();
        // A batching timeout far longer than the test: only the barrier that
        // follows the announcement can flush it in time.
        tokio::spawn(start_event_processor(
            component,
            worker.worker_id,
            token.clone(),
            rx,
            Some(local_indexer.clone()),
            Some(10_000),
            EventDedupPolicy::RefCounted,
        ));

        let first = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Some((_, bytes)) = published.lock().unwrap().first().cloned() {
                    break bytes;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the announcement was not flushed ahead of the batching timeout");
        let event: RouterEvent = rmp_serde::from_slice(&first).unwrap();
        assert_eq!(event.worker_id, worker.worker_id);
        assert_eq!(
            event.kv_cache_group,
            Some(KvCacheGroupTag {
                kind: KvCacheGroupKind::RecurrentCheckpoint,
            })
        );
        assert!(matches!(
            &event.event.data,
            KvCacheEventData::Stored(store) if store.blocks.is_empty()
        ));
        // A consumer that predates the tag reads this domain as unsupported
        // and drops the event instead of indexing it as attention.
        let wire: serde_json::Value = rmp_serde::from_slice(&first).unwrap();
        assert_eq!(wire["residency_domain"], "worker+kv_cache_group");

        // The local indexer knows the worker as hybrid: its dump carries a
        // tagged store that names no checkpoint.
        let dump = local_indexer.dump_events().await.unwrap();
        assert!(dump.iter().any(|event| {
            event.worker_id == worker.worker_id
                && event.kv_cache_group.is_some()
                && matches!(
                    &event.event.data,
                    KvCacheEventData::Stored(store) if store.blocks.is_empty()
                )
        }));
        token.cancel();
    }

    /// The guards on a source that publishes recurrent checkpoints.
    #[test]
    fn recurrent_source_needs_the_local_indexer_and_a_joinable_group_list() {
        let source =
            |recurrent_groups: Option<Vec<u32>>, mm_request_cache_scope| KvEventSourceConfig::Zmq {
                endpoint: "ipc://events".to_string(),
                topic: String::new(),
                image_token_id: None,
                video_token_id: None,
                expected_rank: None,
                liveness: None,
                engine_owned_mm_identity: false,
                mm_request_cache_scope,
                idempotent_stores: false,
                recurrent_groups,
                hash_lookahead_tokens: None,
                partial_tails: false,
                recovery: None,
            };
        let check = |groups: Option<Vec<u32>>, local_indexer: bool| {
            publishes_recurrent_checkpoints(Some(&source(groups, false)), local_indexer)
        };
        assert!(!publishes_recurrent_checkpoints(None, false).unwrap());
        assert!(!check(None, false).unwrap());
        assert!(check(Some(vec![0, 1]), true).unwrap());
        assert!(check(Some((0..32).collect()), true).unwrap());
        // No local indexer: a restarted router could not recover the worker's checkpoints.
        assert!(check(Some(vec![0, 1]), false).is_err());
        // The normalizer joins between 1 and 32 groups.
        assert!(check(Some(Vec::new()), true).is_err());
        assert!(check(Some((0..33).collect()), true).is_err());
        assert!(!publishes_recurrent_checkpoints(Some(&source(None, true)), false).unwrap());
        let incompatible = source(Some(vec![0, 1]), true);
        let err = publishes_recurrent_checkpoints(Some(&incompatible), true).unwrap_err();
        assert!(
            err.to_string()
                .contains("cannot be combined with mm_request_cache_scope")
        );
    }

    #[tokio::test]
    async fn unexpected_zmq_listener_exit_retracts_advertised_source() {
        let discovery = Arc::new(MockDiscovery::new(Some(1), SharedMockRegistry::new()));
        let kv_state_endpoint = EndpointId {
            namespace: "ns".to_string(),
            component: "worker".to_string(),
            name: "generate".to_string(),
        };
        let source_instance = discovery
            .register(DiscoverySpec::EventSource {
                scope: EventScope::Endpoint {
                    endpoint: kv_state_endpoint.clone(),
                },
                topic: KV_EVENT_SUBJECT.to_string(),
                publisher_id: 11,
                metadata: serde_json::json!({}),
            })
            .await
            .unwrap();
        let source_query = || {
            DiscoveryQuery::EventSources(EventSourceQuery::endpoint_topic(
                kv_state_endpoint.clone(),
                KV_EVENT_SUBJECT,
            ))
        };
        assert_eq!(discovery.list(source_query()).await.unwrap().len(), 1);

        let cancellation_token = CancellationToken::new();
        let processor_token = cancellation_token.clone();
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let cleanup_discovery = discovery.clone();
        let processor = tokio::spawn(async move {
            let (publisher, _) = MockComponent::new();
            start_event_processor(
                publisher,
                1,
                processor_token,
                rx,
                None,
                None,
                EventDedupPolicy::RefCounted,
            )
            .await;
            cleanup_discovery.unregister(source_instance).await.unwrap();
        });
        let listener_handle = tokio::spawn(async {});

        let unexpected = supervise_zmq_listener(
            listener_handle,
            "ipc://events".to_string(),
            String::new(),
            cancellation_token.clone(),
        )
        .await;

        assert!(unexpected);
        assert!(cancellation_token.is_cancelled());
        tokio::time::timeout(Duration::from_secs(1), processor)
            .await
            .expect("event processor did not stop after listener failure")
            .unwrap();
        assert!(discovery.list(source_query()).await.unwrap().is_empty());
        drop(tx);
    }

    #[tokio::test]
    async fn silent_zmq_listener_remains_healthy_until_normal_shutdown() {
        let cancellation_token = CancellationToken::new();
        let (exit_tx, exit_rx) = oneshot::channel();
        let listener_handle = tokio::spawn(async move {
            let _ = exit_rx.await;
        });
        let supervisor = tokio::spawn(supervise_zmq_listener(
            listener_handle,
            "ipc://events".to_string(),
            String::new(),
            cancellation_token.clone(),
        ));

        tokio::task::yield_now().await;
        assert!(!cancellation_token.is_cancelled());
        assert!(!supervisor.is_finished());

        cancellation_token.cancel();
        exit_tx.send(()).unwrap();
        assert!(!supervisor.await.unwrap());
    }

    //--------------------------------------------------------------------
    // Test start_event_processor
    //--------------------------------------------------------------------
    #[tokio::test]
    async fn test_start_event_processor() {
        let (component, published) = MockComponent::new();

        let event = KvCacheEvent {
            event_id: 1,
            data: KvCacheEventData::Removed(KvCacheRemoveData {
                block_hashes: vec![ExternalSequenceBlockHash(1), ExternalSequenceBlockHash(2)],
            }),
            dp_rank: 0,
        };

        let token = CancellationToken::new();
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        tx.send(local_gpu_event(1, event).into()).unwrap();
        drop(tx);

        let handle = tokio::spawn(start_event_processor(
            component,
            1,
            token,
            rx,
            None,
            Some(10_000),
            EventDedupPolicy::RefCounted,
        ));

        tokio::time::timeout(tokio::time::Duration::from_secs(1), handle)
            .await
            .unwrap()
            .unwrap();

        let published = published.lock().unwrap();
        assert_eq!(published.len(), 1);
        let (subject, _) = &published[0];
        assert_eq!(subject, KV_EVENT_SUBJECT);
    }

    //--------------------------------------------------------------------
    // Test start_event_processor with local indexer
    //--------------------------------------------------------------------
    #[tokio::test]
    async fn test_start_event_processor_with_local_indexer() {
        let (component, published) = MockComponent::new();

        // Create a local indexer
        let token = CancellationToken::new();
        let metrics = Arc::new(KvIndexerMetrics::new_unregistered());
        let local_indexer = Arc::new(LocalKvIndexer::new(token.clone(), 4, metrics, 100));

        // Create BlockStored event
        let event = KvCacheEvent {
            event_id: 1,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: vec![
                    KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(100),
                        tokens_hash: LocalBlockHash(200),
                        mm_extra_info: None,
                    },
                    KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(101),
                        tokens_hash: LocalBlockHash(201),
                        mm_extra_info: None,
                    },
                ],
            }),
            dp_rank: 0,
        };

        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        tx.send(local_gpu_event(1, event).into()).unwrap();
        drop(tx);

        // Start event processor with local indexer
        let handle = tokio::spawn(start_event_processor(
            component,
            1,
            token.clone(),
            rx,
            Some(local_indexer.clone()), // arc::clone just increments atomic counters
            Some(10_000),
            EventDedupPolicy::RefCounted,
        ));

        // Wait for processing
        tokio::time::timeout(tokio::time::Duration::from_secs(1), handle)
            .await
            .unwrap()
            .unwrap();

        // Verify event was published to NATS (same as test_start_event_processor)
        {
            let published_events = published.lock().unwrap();
            assert_eq!(published_events.len(), 1);
            let (subject, _) = &published_events[0];
            assert_eq!(subject, KV_EVENT_SUBJECT);
        } // drop lock

        // Verify event was applied to local indexer
        // We can check by querying the workers that have blocks
        let get_workers_tx = local_indexer.get_workers_sender();
        let mut found = false;
        for _ in 0..20 {
            // Try up to 20 times (200ms total)
            let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
            get_workers_tx
                .send(GetWorkersRequest { resp: resp_tx })
                .await
                .unwrap();
            let workers: Vec<u64> = resp_rx.await.unwrap();

            if workers.contains(&1) {
                found = true;
                break;
            }

            // Wait before retrying
            tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
        }

        // Worker 1 should be in the set (we used worker_id=1)
        assert!(
            found,
            "Worker 1 was not found in the indexer after processing"
        );

        // Cleanup
        token.cancel();
    }

    //--------------------------------------------------------------------
    // Test BlockRemoved event with local indexer
    //--------------------------------------------------------------------
    #[tokio::test]
    async fn test_event_processor_block_removed_with_local_indexer() {
        let (component, published) = MockComponent::new();

        let token = CancellationToken::new();
        let metrics = Arc::new(KvIndexerMetrics::new_unregistered());
        let local_indexer = Arc::new(LocalKvIndexer::new(token.clone(), 4, metrics, 100));

        // First, store a block
        let store_event = KvCacheEvent {
            event_id: 1,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: vec![KvCacheStoredBlockData {
                    block_hash: ExternalSequenceBlockHash(100),
                    tokens_hash: LocalBlockHash(200),
                    mm_extra_info: None,
                }],
            }),
            dp_rank: 0,
        };

        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        tx.send(local_gpu_event(1, store_event).into()).unwrap();

        // Start event processor with local indexer
        let handle = tokio::spawn(start_event_processor(
            component,
            1,
            token.clone(),
            rx,
            Some(local_indexer.clone()),
            Some(10_000),
            EventDedupPolicy::RefCounted,
        ));

        // Then remove same event
        let remove_event = KvCacheEvent {
            event_id: 2,
            data: KvCacheEventData::Removed(KvCacheRemoveData {
                block_hashes: vec![ExternalSequenceBlockHash(100)],
            }),
            dp_rank: 0,
        };
        tx.send(local_gpu_event(1, remove_event).into()).unwrap();
        drop(tx);

        tokio::time::timeout(tokio::time::Duration::from_secs(1), handle)
            .await
            .unwrap()
            .unwrap();

        // Local indexer should have no block
        let mut no_blocks = false;
        for _ in 0..20 {
            // Try up to 20 times (200ms total)
            let scores = local_indexer
                .find_matches(vec![LocalBlockHash(200)])
                .await
                .unwrap();
            if scores.scores.is_empty() {
                no_blocks = true;
                break;
            }
            tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
        }
        assert!(no_blocks, "worker should have no blocks after removal");

        // Global kvindexer should have recieved two events (create/remove)
        let published = published.lock().unwrap();
        assert_eq!(
            published.len(),
            2,
            "expected 2 published events, found {}",
            published.len()
        );

        token.cancel();
    }

    //--------------------------------------------------------------------
    // Test AllBlocksCleared event with local indexer
    //--------------------------------------------------------------------
    #[tokio::test]
    async fn test_event_processor_all_blocks_cleared_with_local_indexer() {
        let (component, published) = MockComponent::new();

        let token = CancellationToken::new();
        let metrics = Arc::new(KvIndexerMetrics::new_unregistered());
        let local_indexer = Arc::new(LocalKvIndexer::new(token.clone(), 4, metrics, 100));

        // Store a block
        let store_event = KvCacheEvent {
            event_id: 1,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: vec![KvCacheStoredBlockData {
                    block_hash: ExternalSequenceBlockHash(100),
                    tokens_hash: LocalBlockHash(200),
                    mm_extra_info: None,
                }],
            }),
            dp_rank: 0,
        };

        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        tx.send(local_gpu_event(1, store_event).into()).unwrap();

        // Clear all blocks
        let clear_event = KvCacheEvent {
            event_id: 2,
            data: KvCacheEventData::Cleared,
            dp_rank: 0,
        };
        tx.send(local_gpu_event(1, clear_event).into()).unwrap();
        drop(tx);

        // Create event processor and wait
        let handle = tokio::spawn(start_event_processor(
            component,
            1,
            token.clone(),
            rx,
            Some(local_indexer.clone()),
            Some(10_000),
            EventDedupPolicy::RefCounted,
        ));

        tokio::time::timeout(tokio::time::Duration::from_secs(1), handle)
            .await
            .unwrap()
            .unwrap();

        // Local indexer should have no block
        let mut no_blocks = false;
        for _ in 0..20 {
            // Try up to 20 times (200ms total)
            let scores = local_indexer
                .find_matches(vec![LocalBlockHash(200)])
                .await
                .unwrap();
            if scores.scores.is_empty() {
                no_blocks = true;
                break;
            }
            tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
        }
        assert!(no_blocks, "worker should have no blocks after clearing");

        // Global kvindexer should have recieved two events (create/remove)
        let published = published.lock().unwrap();
        assert_eq!(
            published.len(),
            2,
            "expected 2 published events, found {}",
            published.len()
        );

        token.cancel();
    }

    //--------------------------------------------------------------------
    // Test that local indexer failure doesn't break NATS publishing
    //--------------------------------------------------------------------
    #[tokio::test]
    async fn test_event_processor_local_indexer_failure_continues() {
        let (component, published) = MockComponent::new();

        let token = CancellationToken::new();
        let metrics = Arc::new(KvIndexerMetrics::new_unregistered());
        let local_indexer = Arc::new(LocalKvIndexer::new(token.clone(), 4, metrics, 100));

        // cancel indexer immediately to simulate failure
        token.cancel();

        let event = KvCacheEvent {
            event_id: 1,
            data: KvCacheEventData::Removed(KvCacheRemoveData {
                block_hashes: vec![ExternalSequenceBlockHash(1)],
            }),
            dp_rank: 0,
        };

        let new_token = CancellationToken::new();
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        tx.send(local_gpu_event(1, event).into()).unwrap();
        drop(tx);

        // Despite local indexer being cancelled, event processor should continue
        let handle = tokio::spawn(start_event_processor(
            component,
            1,
            new_token,
            rx,
            Some(local_indexer),
            Some(10_000),
            EventDedupPolicy::RefCounted,
        ));

        tokio::time::timeout(tokio::time::Duration::from_secs(1), handle)
            .await
            .unwrap()
            .unwrap();

        // Verify event was still published to NATS despite local indexer failure
        let published_events = published.lock().unwrap();
        assert_eq!(published_events.len(), 1);
    }

    //--------------------------------------------------------------------
    // Test start_zmq_listener with a real ZMQ publisher
    //--------------------------------------------------------------------
    #[rstest::rstest]
    #[case::legacy(false)]
    #[case::heartbeat_source(true)]
    #[tokio::test]
    async fn test_start_zmq_listener_pushes_to_channel(#[case] heartbeat_source: bool) {
        #[derive(serde::Serialize)]
        #[serde(tag = "type")]
        enum MapKvEvent {
            BlockStored {
                block_hashes: Vec<u64>,
                parent_block_hash: Option<u64>,
                token_ids: Vec<u32>,
                block_size: usize,
                group_idx: Option<u32>,
                kv_cache_spec_kind: Option<&'static str>,
            },
            BlockRemoved {
                block_hashes: Vec<u64>,
            },
        }

        // Prepare channel that listener should fill
        let (tx, mut rx) = mpsc::unbounded_channel::<PublisherInput>();

        // Keep the unique IPC directory alive until the sockets shut down.
        let (_ipc_dir, endpoint) = unique_ipc_endpoint();
        let topic = "".to_string(); // subscribe to all

        // Publisher side - set up first
        let pub_socket = bind_pub_socket(&endpoint).await.unwrap();

        // Cancellation token so we can stop the listener
        let token = dynamo_runtime::CancellationToken::new();
        // Event ID counter for the test listener
        let next_event_id = Arc::new(AtomicU64::new(0));

        // Spawn async listener (connects to publisher bound above)
        let listener_handle = tokio::spawn({
            let token = token.clone();
            start_zmq_listener(
                endpoint.to_string(),
                topic,
                1,
                tx,
                token,
                4,
                next_event_id,
                None,
                None,
                Some(0),
                heartbeat_source.then_some((0, std::time::Duration::from_millis(500))),
                false,
                false,
                false,
                None,
                None,
                false,
                None,
            )
        });

        // Build synthetic 3-frame message: [topic, seq(8B), payload]
        let seq: u64 = 77;

        let events = vec![
            MapKvEvent::BlockStored {
                block_hashes: vec![41],
                parent_block_hash: None,
                token_ids: vec![0, 1, 2, 3],
                block_size: 4,
                group_idx: Some(1),
                kv_cache_spec_kind: Some("mamba"),
            },
            MapKvEvent::BlockStored {
                block_hashes: vec![42],
                parent_block_hash: None,
                token_ids: vec![0, 1, 2, 3],
                block_size: 4,
                group_idx: None,
                kv_cache_spec_kind: None,
            },
            MapKvEvent::BlockRemoved {
                block_hashes: vec![42],
            },
        ];

        let batch = (0.0, events, Some(0_i32));

        let payload = Bytes::from(rmps::to_vec_named(&batch).unwrap());

        let frames = vec![
            Bytes::from("").to_vec(),
            Bytes::from(seq.to_be_bytes().to_vec()).to_vec(),
            payload.clone().to_vec(),
        ];

        // Republish on a 50ms interval until the listener forwards an event
        // (or the 5s deadline trips). ZMQ PUB drops messages destined for
        // subscribers whose SUBSCRIBE handshake has not yet completed, so a
        // one-shot send + fixed sleep is racy on contended runners.
        let event_batch = tokio::time::timeout(tokio::time::Duration::from_secs(5), async {
            let mut publish_interval =
                tokio::time::interval(tokio::time::Duration::from_millis(50));
            loop {
                tokio::select! {
                    event_batch = rx.recv() => {
                        return event_batch.expect("listener channel closed").into_events();
                    }
                    _ = publish_interval.tick() => {
                        send_multipart(&pub_socket, frames.clone())
                            .await
                            .expect("failed to send ZMQ test event");
                    }
                }
            }
        })
        .await
        .expect("timed out waiting for listener event");

        assert_eq!(
            event_batch.len(),
            2,
            "one native payload must produce one input containing all accepted events"
        );
        let event = &event_batch[0].event;
        assert_eq!(event.event_id, 0);

        let KvCacheEventData::Stored(KvCacheStoreData {
            parent_hash,
            start_position,
            blocks,
        }) = &event.data
        else {
            panic!("expected KvCacheStoreData");
        };

        assert!(parent_hash.is_none());
        assert!(start_position.is_none());
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].block_hash.0, 42);

        let KvCacheEventData::Removed(removed) = &event_batch[1].event.data else {
            panic!("expected KvCacheRemoveData");
        };
        assert_eq!(removed.block_hashes, vec![ExternalSequenceBlockHash(42)]);

        // The first accepted batch confirms the subscription is established.
        // Neither another rank nor an unlabeled batch may reach this rank-zero
        // source (unlabeled batches otherwise default to rank zero).
        for rank in [Some(1_i32), None] {
            send_multipart(
                &pub_socket,
                vec![
                    Vec::new(),
                    (seq + 1).to_be_bytes().to_vec(),
                    rmps::to_vec_named(&(
                        0.0,
                        vec![MapKvEvent::BlockRemoved {
                            block_hashes: vec![999],
                        }],
                        rank,
                    ))
                    .unwrap(),
                ],
            )
            .await
            .expect("failed to send foreign-rank ZMQ test event");
        }

        // Heartbeat-aware sources invalidate residency on a transport gap;
        // legacy advisory streams continue with the received events.
        let gap_frames = vec![
            Bytes::from("").to_vec(),
            Bytes::from((seq + 2).to_be_bytes().to_vec()).to_vec(),
            payload.to_vec(),
        ];
        send_multipart(&pub_socket, gap_frames)
            .await
            .expect("failed to send gapped ZMQ test event");
        let recovery = tokio::time::timeout(tokio::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("timed out waiting for gap recovery")
            .expect("listener channel closed")
            .into_events();
        let offset = usize::from(heartbeat_source);
        assert_eq!(recovery.len(), 2 + offset);
        if heartbeat_source {
            assert!(matches!(recovery[0].event.data, KvCacheEventData::Cleared));
        }
        assert!(matches!(
            recovery[offset].event.data,
            KvCacheEventData::Stored(_)
        ));
        assert!(matches!(
            recovery[offset + 1].event.data,
            KvCacheEventData::Removed(_)
        ));
        for (index, event) in recovery.iter().enumerate() {
            assert_eq!(event.event.event_id, 2 + index as u64);
            assert_eq!(event.event.dp_rank, 0);
        }

        if heartbeat_source {
            let expired = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
                .await
                .expect("heartbeat expiry must clear residency")
                .expect("listener channel closed")
                .into_events();
            assert!(matches!(expired[0].event.data, KvCacheEventData::Cleared));
        }

        // Stop the listener
        token.cancel();
        let _ = listener_handle.await;
    }

    /// A worker that publishes sub-block tails: the listener tags the
    /// engine's tail store, and a frontend index built with
    /// `kv_index_partial_tails` credits it after the event-plane round trip.
    /// An index built without the option drops the tail instead of indexing
    /// it as a full block.
    #[tokio::test]
    async fn test_start_zmq_listener_publishes_tails_a_tail_index_credits() {
        use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
        use dynamo_kv_router::config::KvRouterConfig;
        use dynamo_runtime::distributed::DistributedConfig;
        use dynamo_runtime::pipeline::ModeSelectors;
        use dynamo_runtime::{DistributedRuntime, Runtime};

        const BLOCK: u32 = 8;
        let (tx, mut rx) = mpsc::unbounded_channel::<PublisherInput>();
        let (_ipc_dir, endpoint) = unique_ipc_endpoint();
        let pub_socket = bind_pub_socket(&endpoint).await.unwrap();
        let token = dynamo_runtime::CancellationToken::new();
        let listener_handle = tokio::spawn(start_zmq_listener(
            endpoint.to_string(),
            String::new(),
            1,
            tx,
            token.clone(),
            BLOCK,
            Arc::new(AtomicU64::new(0)),
            None,
            None,
            Some(0),
            None,
            false,
            false,
            false,
            None,
            None,
            true,
            None,
        ));

        // A full block, then a one-unit tail below it, as vLLM publishes with
        // `--prefix-match-unit 4`.
        let tokens: Vec<u32> = (0..13).collect();
        let events = vec![
            serde_json::json!({"type": "BlockStored", "block_hashes": [100],
                "parent_block_hash": null, "token_ids": &tokens[..8], "block_size": 8}),
            serde_json::json!({"type": "BlockStored", "block_hashes": [11],
                "parent_block_hash": 100, "token_ids": &tokens[8..12], "block_size": 4}),
        ];
        let payload = rmps::to_vec_named(&(0.0, events, Some(0_i32))).unwrap();
        let frames = vec![Vec::new(), 5_u64.to_be_bytes().to_vec(), payload];

        let mut published = Vec::new();
        tokio::time::timeout(Duration::from_secs(5), async {
            let mut publish_interval = tokio::time::interval(Duration::from_millis(50));
            while published.len() < 2 {
                tokio::select! {
                    input = rx.recv() => {
                        published.extend(input.expect("listener channel closed").into_events());
                    }
                    _ = publish_interval.tick(), if published.is_empty() => {
                        send_multipart(&pub_socket, frames.clone()).await.unwrap();
                    }
                }
            }
        })
        .await
        .expect("timed out waiting for the listener's events");
        token.cancel();
        let _ = listener_handle.await;

        // What the frontend's subscriber decodes from the event plane.
        let router_events: Vec<RouterEvent> = published
            .into_iter()
            .map(|event| {
                let event = event.into_router_event_for_worker(1);
                rmps::from_slice(&rmps::to_vec_named(&event).unwrap()).unwrap()
            })
            .collect();
        let [full, tail] = router_events.as_slice() else {
            panic!("expected the full block and the tail");
        };
        assert_eq!(full.partial_tail_unit, None);
        assert_eq!(tail.partial_tail_unit, std::num::NonZeroU32::new(4));
        let KvCacheEventData::Stored(tail_store) = &tail.event.data else {
            panic!("expected a tail store");
        };
        let tail_hash = tail_store.blocks[0].tokens_hash;

        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let worker = WorkerWithDpRank::new(1, 0);
        for kv_index_partial_tails in [false, true] {
            let component = drt
                .namespace(format!("test-ns-worker-tails-{kv_index_partial_tails}"))
                .unwrap()
                .component("router")
                .unwrap();
            let config = KvRouterConfig {
                use_kv_events: true,
                kv_index_partial_tails,
                ..Default::default()
            };
            let no_selectors: ModeSelectors = Arc::new(|_| None);
            let indexer = dynamo_state_sync::indexer::build(
                &component,
                &config,
                BLOCK,
                None,
                CancellationToken::new(),
                None,
                no_selectors,
            )
            .await
            .unwrap();
            for event in &router_events {
                indexer.try_apply_event(event.clone()).await.unwrap();
            }
            indexer.flush_residency_events().await.unwrap();

            // Had the tail gone in as a full block, this would match two.
            let full_then_tail = vec![
                compute_block_hash_for_seq(&tokens[..8], BLOCK, BlockHashOptions::default())[0],
                tail_hash,
            ];
            let scores = indexer.find_matches(full_then_tail).await.unwrap().scores;
            assert_eq!(scores.get(&worker), Some(&1), "on={kv_index_partial_tails}");

            let mut tiered = indexer
                .find_tiered_matches(compute_block_hash_for_seq(
                    &tokens,
                    BLOCK,
                    BlockHashOptions::default(),
                ))
                .await
                .unwrap();
            indexer.credit_partial_tails(&mut tiered, &tokens, BLOCK, BlockHashOptions::default());
            let credited = tiered
                .partial_tail_tokens
                .get(&(worker, StorageTier::Device))
                .copied();
            assert_eq!(
                credited,
                kv_index_partial_tails.then_some(4),
                "on={kv_index_partial_tails}"
            );
        }
    }

    /// A source that declares its recurrent groups: the listener joins the
    /// engine's per-group stores into one tagged checkpoint store, and the
    /// group stores that complete nothing take no event id.
    #[tokio::test]
    async fn test_start_zmq_listener_joins_recurrent_groups() {
        #[derive(serde::Serialize)]
        struct MapBlockStored {
            #[serde(rename = "type")]
            event_type: &'static str,
            block_hashes: Vec<u64>,
            parent_block_hash: Option<u64>,
            token_ids: Vec<u32>,
            block_size: usize,
            group_idx: Option<u32>,
            kv_cache_spec_kind: Option<&'static str>,
        }
        let store = |hash, group_idx: Option<u32>| MapBlockStored {
            event_type: "BlockStored",
            block_hashes: vec![hash],
            parent_block_hash: None,
            token_ids: vec![0, 1, 2, 3],
            block_size: 4,
            group_idx,
            kv_cache_spec_kind: group_idx.map(|_| "mamba"),
        };

        let (tx, mut rx) = mpsc::unbounded_channel::<PublisherInput>();
        let (_ipc_dir, endpoint) = unique_ipc_endpoint();
        let pub_socket = bind_pub_socket(&endpoint).await.unwrap();
        let token = dynamo_runtime::CancellationToken::new();
        let listener_handle = tokio::spawn(start_zmq_listener(
            endpoint.to_string(),
            String::new(),
            1,
            tx,
            token.clone(),
            4,
            Arc::new(AtomicU64::new(0)),
            None,
            None,
            Some(0),
            None,
            false,
            false,
            false,
            Some(vec![0, 1, 2]),
            None,
            false,
            None,
        ));

        // The engine reports each of the three recurrent groups on its own,
        // then an attention block.
        let events = vec![
            store(41, Some(0)),
            store(41, Some(1)),
            store(41, Some(2)),
            store(42, None),
        ];
        let frames = vec![
            Vec::new(),
            77_u64.to_be_bytes().to_vec(),
            rmps::to_vec_named(&(0.0, events, Some(0_i32))).unwrap(),
        ];
        // Republish until the subscription is established, as the test above does.
        let event_batch = tokio::time::timeout(tokio::time::Duration::from_secs(5), async {
            let mut publish_interval =
                tokio::time::interval(tokio::time::Duration::from_millis(50));
            loop {
                tokio::select! {
                    event_batch = rx.recv() => {
                        return event_batch.expect("listener channel closed").into_events();
                    }
                    _ = publish_interval.tick() => {
                        send_multipart(&pub_socket, frames.clone())
                            .await
                            .expect("failed to send ZMQ test event");
                    }
                }
            }
        })
        .await
        .expect("timed out waiting for listener event");

        assert_eq!(event_batch.len(), 2);
        let checkpoint = &event_batch[0];
        assert_eq!(checkpoint.event.event_id, 0);
        assert_eq!(
            checkpoint.placement.kv_cache_group,
            Some(dynamo_kv_events::residency::KvCacheGroupTag {
                kind: dynamo_kv_events::residency::KvCacheGroupKind::RecurrentCheckpoint,
            })
        );
        let KvCacheEventData::Stored(KvCacheStoreData { blocks, .. }) = &checkpoint.event.data
        else {
            panic!("expected KvCacheStoreData");
        };
        assert_eq!(blocks[0].block_hash.0, 41);

        let attention = &event_batch[1];
        assert_eq!(attention.event.event_id, 1);
        assert_eq!(attention.placement.kv_cache_group, None);
        let KvCacheEventData::Stored(KvCacheStoreData { blocks, .. }) = &attention.event.data
        else {
            panic!("expected KvCacheStoreData");
        };
        assert_eq!(blocks[0].block_hash.0, 42);

        token.cancel();
        let _ = listener_handle.await;
    }

    /// Unknown media (e.g. vLLM 0.26.0 `FS`) must be filtered in `preprocess`, not
    /// dropped later in conversion. A conversion-time drop would still burn a
    /// next_event_id (the listener increments it before `normalize_preprocessed`),
    /// leaving an id gap the event processor misreads as an engine drop. Two GPU
    /// stores bracketing an FS store must therefore land on consecutive event ids
    /// (0, 1) — direct proof the filtered FS store consumed no id.
    #[tokio::test]
    async fn test_start_zmq_listener_filters_unknown_medium_without_burning_event_id() {
        #[derive(serde::Serialize)]
        #[serde(tag = "type")]
        enum MediumKvEvent {
            BlockStored {
                block_hashes: Vec<u64>,
                parent_block_hash: Option<u64>,
                token_ids: Vec<u32>,
                block_size: usize,
                medium: Option<&'static str>,
                group_idx: Option<u32>,
                kv_cache_spec_kind: Option<&'static str>,
            },
        }

        let (tx, mut rx) = mpsc::unbounded_channel::<PublisherInput>();
        let (_ipc_dir, endpoint) = unique_ipc_endpoint();
        let pub_socket = bind_pub_socket(&endpoint).await.unwrap();
        let token = dynamo_runtime::CancellationToken::new();
        let listener_handle = tokio::spawn({
            let token = token.clone();
            start_zmq_listener(
                endpoint,
                String::new(),
                1,
                tx,
                token,
                4,
                Arc::new(AtomicU64::new(0)),
                None,
                None,
                None,
                None,
                false,
                false,
                false,
                None,
                None,
                false,
                None,
            )
        });

        let stored = |hash: u64, medium: &'static str| MediumKvEvent::BlockStored {
            block_hashes: vec![hash],
            parent_block_hash: None,
            token_ids: vec![0, 1, 2, 3],
            block_size: 4,
            medium: Some(medium),
            group_idx: None,
            kv_cache_spec_kind: None,
        };

        // One native batch: GPU, unknown-medium FS, GPU.
        let batch = (
            0.0,
            vec![stored(51, "GPU"), stored(52, "FS"), stored(53, "GPU")],
            Some(0_i32),
        );
        let payload = rmps::to_vec_named(&batch).unwrap();
        let frames = vec![Vec::new(), 0_u64.to_be_bytes().to_vec(), payload];

        let event_batch = tokio::time::timeout(tokio::time::Duration::from_secs(5), async {
            let mut publish_interval =
                tokio::time::interval(tokio::time::Duration::from_millis(50));
            loop {
                tokio::select! {
                    event_batch = rx.recv() => {
                        return event_batch.expect("listener channel closed").into_events();
                    }
                    _ = publish_interval.tick() => {
                        send_multipart(&pub_socket, frames.clone())
                            .await
                            .expect("failed to send ZMQ test event");
                    }
                }
            }
        })
        .await
        .expect("timed out waiting for listener event");

        // Only the two GPU stores survive; the FS store is filtered in preprocess.
        assert_eq!(
            event_batch.len(),
            2,
            "unknown-medium FS store must be filtered, leaving two GPU stores"
        );
        // Consecutive ids prove the filtered FS store consumed no next_event_id.
        assert_eq!(event_batch[0].event.event_id, 0);
        assert_eq!(event_batch[1].event.event_id, 1);
        let stored_hash = |placement: &PlacementEvent| {
            let KvCacheEventData::Stored(KvCacheStoreData { blocks, .. }) = &placement.event.data
            else {
                panic!("expected KvCacheStoreData");
            };
            assert_eq!(blocks.len(), 1);
            blocks[0].block_hash.0
        };
        assert_eq!(stored_hash(&event_batch[0]), 51);
        assert_eq!(stored_hash(&event_batch[1]), 53);

        token.cancel();
        let _ = listener_handle.await;
    }

    #[tokio::test]
    async fn test_start_zmq_listener_skips_fully_filtered_native_batch() {
        #[derive(serde::Serialize)]
        #[serde(tag = "type")]
        enum FilterTestEvent {
            BlockStored {
                block_hashes: Vec<u64>,
                parent_block_hash: Option<u64>,
                token_ids: Vec<u32>,
                block_size: usize,
                group_idx: Option<u32>,
                kv_cache_spec_kind: Option<&'static str>,
            },
            BlockRemoved {
                block_hashes: Vec<u64>,
            },
        }

        let (tx, mut rx) = mpsc::unbounded_channel::<PublisherInput>();
        let (_ipc_dir, endpoint) = unique_ipc_endpoint();
        let pub_socket = bind_pub_socket(&endpoint).await.unwrap();
        let token = dynamo_runtime::CancellationToken::new();
        let listener_handle = tokio::spawn({
            let token = token.clone();
            start_zmq_listener(
                endpoint,
                String::new(),
                1,
                tx,
                token,
                4,
                Arc::new(AtomicU64::new(0)),
                None,
                None,
                None,
                None,
                false,
                false,
                false,
                None,
                None,
                false,
                None,
            )
        });

        let sentinel_batch = (
            0.0,
            vec![FilterTestEvent::BlockRemoved {
                block_hashes: vec![40],
            }],
            Some(0_i32),
        );
        let sentinel_payload = rmps::to_vec_named(&sentinel_batch).unwrap();
        let sentinel_frames = vec![Vec::new(), 0_u64.to_be_bytes().to_vec(), sentinel_payload];

        // Establish that the SUB socket is connected before making a negative
        // assertion about the filtered payload.
        let sentinel = tokio::time::timeout(tokio::time::Duration::from_secs(5), async {
            let mut publish_interval =
                tokio::time::interval(tokio::time::Duration::from_millis(50));
            loop {
                tokio::select! {
                    event_batch = rx.recv() => {
                        return event_batch.expect("listener channel closed").into_events();
                    }
                    _ = publish_interval.tick() => {
                        send_multipart(&pub_socket, sentinel_frames.clone())
                            .await
                            .expect("failed to send ZMQ sentinel event");
                    }
                }
            }
        })
        .await
        .expect("timed out waiting for ZMQ sentinel event");
        assert_eq!(sentinel.len(), 1);
        let KvCacheEventData::Removed(data) = &sentinel[0].event.data else {
            panic!("expected removed sentinel event");
        };
        assert_eq!(data.block_hashes, vec![ExternalSequenceBlockHash(40)]);

        let filtered_batch = (
            0.0,
            vec![FilterTestEvent::BlockStored {
                block_hashes: vec![41],
                parent_block_hash: None,
                token_ids: vec![0, 1, 2, 3],
                block_size: 4,
                group_idx: Some(1),
                kv_cache_spec_kind: Some("mamba"),
            }],
            Some(0_i32),
        );
        let filtered_payload = rmps::to_vec_named(&filtered_batch).unwrap();
        send_multipart(
            &pub_socket,
            vec![Vec::new(), 1_u64.to_be_bytes().to_vec(), filtered_payload],
        )
        .await
        .unwrap();

        assert!(
            tokio::time::timeout(tokio::time::Duration::from_millis(250), rx.recv())
                .await
                .is_err(),
            "a fully filtered source list must not enqueue an empty input"
        );

        token.cancel();
        let _ = listener_handle.await;
    }

    #[tokio::test]
    async fn test_start_zmq_listener_connects_before_publisher_bind() {
        let (tx, mut rx) = mpsc::unbounded_channel::<PublisherInput>();
        // Keep the unique IPC directory alive until the sockets shut down.
        let (_ipc_dir, endpoint) = unique_ipc_endpoint();
        let topic = String::new();
        let token = dynamo_runtime::CancellationToken::new();
        let next_event_id = Arc::new(AtomicU64::new(0));

        let listener_handle = tokio::spawn({
            let token = token.clone();
            let endpoint = endpoint.clone();
            start_zmq_listener(
                endpoint,
                topic,
                1,
                tx,
                token,
                4,
                next_event_id,
                None,
                None,
                None,
                None,
                false,
                false,
                false,
                None,
                None,
                false,
                None,
            )
        });

        tokio::time::sleep(tokio::time::Duration::from_millis(150)).await;
        let pub_socket = bind_pub_socket(&endpoint).await.unwrap();
        let batch = KvEventBatch {
            ts: 0.0,
            events: vec![RawKvEvent::BlockStored {
                block_hashes: vec![BlockHashValue::Unsigned(64)],
                parent_block_hash: None,
                token_ids: vec![4, 5, 6, 7],
                block_size: 4,
                medium: None,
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
            }],
            data_parallel_rank: Some(0),
        };
        let payload = rmps::to_vec(&batch).unwrap();

        let event = tokio::time::timeout(tokio::time::Duration::from_secs(5), async {
            let mut publish_interval =
                tokio::time::interval(tokio::time::Duration::from_millis(50));
            loop {
                tokio::select! {
                    event_batch = rx.recv() => {
                        return event_batch.expect("listener channel closed").into_events();
                    }
                    _ = publish_interval.tick() => {
                        send_multipart(
                            &pub_socket,
                            vec![Vec::new(), 12u64.to_be_bytes().to_vec(), payload.clone()],
                        )
                        .await
                        .expect("failed to send ZMQ test event");
                    }
                }
            }
        })
        .await
        .expect("timed out waiting for listener event");

        assert_eq!(event.len(), 1);
        let KvCacheEventData::Stored(KvCacheStoreData { blocks, .. }) = &event[0].event.data else {
            panic!("expected KvCacheStoreData");
        };
        assert_eq!(blocks[0].block_hash.0, 64);

        token.cancel();
        let _ = listener_handle.await;
    }

    fn unique_ipc_endpoint() -> (tempfile::TempDir, String) {
        let dir = tempfile::tempdir().expect("failed to create temporary ZMQ directory");
        let endpoint = format!("ipc://{}", dir.path().join("events.sock").display());
        (dir, endpoint)
    }

    //--------------------------------------------------------------------
    // Test distributed recovery: Router queries worker's LocalKvIndexer after outage
    //--------------------------------------------------------------------
    #[tokio::test]
    async fn test_distributed_kvindexer_recovery_from_outage() {
        let worker_1_id = 1u64;
        let block_size = 4u32;
        let token = CancellationToken::new();

        // === SETUP: Worker Components ===
        let (worker_component, worker_published) = MockComponent::new();
        let local_indexer_1 = Arc::new(LocalKvIndexer::new(
            token.clone(),
            block_size,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            100, // buffer size
        ));

        let (worker_tx, worker_rx) = mpsc::unbounded_channel::<PublisherInput>();

        // Start worker's event processor
        tokio::spawn(start_event_processor(
            worker_component,
            worker_1_id,
            token.clone(),
            worker_rx,
            Some(local_indexer_1.clone()),
            Some(10), // 10ms batching timeout
            EventDedupPolicy::RefCounted,
        ));

        // === SETUP: Router Components ===
        let router_indexer = Arc::new(KvIndexer::new(
            token.clone(),
            block_size,
            Arc::new(KvIndexerMetrics::new_unregistered()),
        ));

        // === STEP 1: Normal Operation ===
        let event_1 = KvCacheEvent {
            event_id: 1,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: vec![
                    KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(100),
                        tokens_hash: LocalBlockHash(200),
                        mm_extra_info: None,
                    },
                    KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(101),
                        tokens_hash: LocalBlockHash(201),
                        mm_extra_info: None,
                    },
                ],
            }),
            dp_rank: 0,
        };

        worker_tx
            .send(local_gpu_event(worker_1_id, event_1.clone()).into())
            .unwrap();
        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;

        // Forward the worker's published event to the router.
        let (subject, bytes) = {
            let published = worker_published.lock().unwrap();
            assert_eq!(published.len(), 1, "Worker should have published 1 event");
            (published[0].0.clone(), published[0].1.clone())
        }; // drop worker_published before await
        assert_eq!(subject, KV_EVENT_SUBJECT);

        let router_event: RouterEvent = rmp_serde::from_slice(&bytes).unwrap();
        router_indexer
            .event_sender()
            .send(router_event)
            .await
            .unwrap();

        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;

        // assert: Router's indexer has event
        let get_workers_tx = router_indexer.get_workers_sender();
        let mut router_has_worker = false;
        for _ in 0..20 {
            let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
            get_workers_tx
                .send(GetWorkersRequest { resp: resp_tx })
                .await
                .unwrap();
            let workers: Vec<u64> = resp_rx.await.unwrap();
            if workers.contains(&worker_1_id) {
                router_has_worker = true;
                break;
            }
            tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
        }
        assert!(
            router_has_worker,
            "Router should see worker 1 after normal operation"
        );

        // assert: Worker's local indexer buffered event
        match local_indexer_1.get_events_in_id_range(Some(1), None).await {
            WorkerKvQueryResponse::Events { events, .. } => {
                assert_eq!(events.len(), 1, "Local indexer should buffer 1 event");
            }
            other => panic!("Expected buffered events, got {other:?}"),
        }

        // === STEP 2 & 3: Simulate Outage - Stop forwarding to router ===
        let event_2 = KvCacheEvent {
            event_id: 2,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: vec![
                    KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(100), // Shared prefix
                        tokens_hash: LocalBlockHash(200),
                        mm_extra_info: None,
                    },
                    KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(102), // New block
                        tokens_hash: LocalBlockHash(202),
                        mm_extra_info: None,
                    },
                ],
            }),
            dp_rank: 0,
        };

        worker_tx
            .send(local_gpu_event(worker_1_id, event_2.clone()).into())
            .unwrap(); // send to worker but not to router
        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;

        // assert: Worker published event_2 to "NATS" (MockComponent)
        {
            let published = worker_published.lock().unwrap();
            assert_eq!(
                published.len(),
                2,
                "Worker should have published 2 events total"
            );
        }

        // assert: Worker's local indexer has both events
        match local_indexer_1.get_events_in_id_range(Some(1), None).await {
            WorkerKvQueryResponse::Events { events, .. } => {
                assert_eq!(
                    events.len(),
                    2,
                    "Local indexer should have both events during outage"
                );
            }
            other => panic!("Expected buffered events, got {other:?}"),
        }

        // assert: Router DOESN'T have event_2
        let block_hashes_2 = vec![LocalBlockHash(200), LocalBlockHash(202)];
        let overlap = router_indexer
            .find_matches(block_hashes_2.clone())
            .await
            .unwrap();
        let router_overlap = overlap
            .scores
            .get(&dynamo_router_protocol::worker::WorkerWithDpRank::from_worker_id(worker_1_id))
            .copied()
            .unwrap_or(0);
        assert_eq!(
            router_overlap, 1,
            "Router should only see 1 shared block (not the new block from event_2)"
        );

        // === STEP 4 & 5: Recovery - Query worker's local indexer for missed events ===
        // In practice, the subscriber detects gaps and triggers recovery automatically.
        // Here we simulate that by querying for events after event_id=1.
        let last_known_id = 1u64; // Router only received event_1
        let response = local_indexer_1
            .get_events_in_id_range(Some(last_known_id + 1), None)
            .await;
        let missed_events = match response {
            dynamo_kv_indexer::host::WorkerKvQueryResponse::Events { events: e, .. } => e,
            dynamo_kv_indexer::host::WorkerKvQueryResponse::TreeDump { events: e, .. } => e,
            dynamo_kv_indexer::host::WorkerKvQueryResponse::Error(message) => {
                panic!("Unexpected error response: {message}")
            }
            other => panic!("Unexpected response: {:?}", other),
        };
        assert_eq!(
            missed_events.len(),
            1,
            "Should get 1 missed event (event_2 with id=2)"
        );

        // Step 5: Apply missed events to router
        for router_event in missed_events {
            router_indexer
                .event_sender()
                .send(router_event)
                .await
                .unwrap();
        }

        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;

        // assert: Router now has complete state
        let overlap = router_indexer.find_matches(block_hashes_2).await.unwrap();
        let router_overlap_after = overlap
            .scores
            .get(&dynamo_router_protocol::worker::WorkerWithDpRank::from_worker_id(worker_1_id))
            .copied()
            .unwrap_or(0);
        assert_eq!(
            router_overlap_after, 2,
            "Router should now see both blocks after recovery"
        );

        token.cancel();
    }
}

#[cfg(test)]
mod worker_metrics_tests {
    use std::time::Duration;

    use anyhow::Result;
    use dynamo_state_sync::load::ActiveLoad;

    use super::super::worker_metrics::{WorkerMetricsPublisher, WorkerMetricsSink};

    struct ChannelSink(tokio::sync::mpsc::UnboundedSender<ActiveLoad>);

    #[async_trait::async_trait]
    impl WorkerMetricsSink for ChannelSink {
        async fn publish(&self, active_load: ActiveLoad) -> Result<()> {
            self.0
                .send(active_load)
                .map_err(|_| anyhow::anyhow!("metrics test channel closed"))
        }
    }

    #[tokio::test]
    async fn publish_debounces_updates_independently_per_rank() {
        let publisher = WorkerMetricsPublisher::new().unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        publisher.start_metrics_publishing_with(ChannelSink(tx), 42);

        publisher.publish(Some(0), None, Some(100)).unwrap();
        publisher.publish(Some(1), None, Some(200)).unwrap();
        publisher.publish(Some(0), None, Some(300)).unwrap();

        let mut published = Vec::new();
        for _ in 0..2 {
            published.push(
                tokio::time::timeout(Duration::from_millis(100), rx.recv())
                    .await
                    .expect("timed out waiting for rank metrics")
                    .expect("metrics publishing task stopped"),
            );
        }
        published.sort_unstable_by_key(|load| load.dp_rank);

        assert_eq!(published[0].worker_id, 42);
        assert_eq!(published[0].dp_rank, 0);
        assert_eq!(published[0].kv_used_blocks, Some(300));
        assert_eq!(published[1].worker_id, 42);
        assert_eq!(published[1].dp_rank, 1);
        assert_eq!(published[1].kv_used_blocks, Some(200));

        assert!(
            tokio::time::timeout(Duration::from_millis(10), rx.recv())
                .await
                .is_err(),
            "same-rank updates should be coalesced"
        );
    }
}

#[cfg(all(test, feature = "integration"))]
mod test_integration_publisher {
    use super::*;
    use dynamo_runtime::distributed_test_utils::create_test_drt_async;
    use dynamo_runtime::transports::event_plane::{EventPublisher, EventSubscriber};
    use dynamo_state_sync::load::ActiveLoad;
    use dynamo_state_sync::load::KV_METRICS_SUBJECT;

    #[tokio::test]
    #[ignore] // Mark as ignored as requested, because CI's integrations still don't have NATS
    async fn test_metrics_publishing_behavior() -> Result<()> {
        // Set up runtime and namespace
        let drt = create_test_drt_async().await;
        let endpoint = drt
            .namespace("ns2001".to_string())?
            .component("worker")?
            .endpoint("generate");

        // Create a subscriber for the metrics events
        let mut subscriber = EventSubscriber::for_endpoint(&endpoint, KV_METRICS_SUBJECT)
            .await
            .unwrap()
            .typed::<ActiveLoad>();

        // Create WorkerMetricsPublisher
        let publisher = WorkerMetricsPublisher::new().unwrap();
        let worker_id = 1234;

        // Start event-plane metrics publishing
        let event_publisher = EventPublisher::for_endpoint(&endpoint, KV_METRICS_SUBJECT).await?;
        publisher.start_metrics_publishing(event_publisher, worker_id);

        // Allow some time for the background task to start
        tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;

        // Test 1: Publish 10 different metrics with 0.5ms intervals
        // Only the last one should be published after 1ms of stability
        for i in 0..10 {
            let value = (i * 100) as u64;
            publisher.publish(None, None, Some(value)).unwrap();
            tokio::time::sleep(tokio::time::Duration::from_micros(100)).await;
        }

        // Wait a bit more than 1ms to ensure the last metric is published
        tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;

        // Verify we receive exactly one event with the last metric values
        let result =
            tokio::time::timeout(tokio::time::Duration::from_millis(500), subscriber.next())
                .await
                .unwrap();

        let (_envelope, event) = result.unwrap().unwrap(); // Unwrap the Option and the Result
        assert_eq!(event.worker_id, worker_id);
        assert_eq!(event.active_decode_blocks, None); // Worker publisher sends kv_used_blocks
        assert_eq!(event.active_prefill_tokens, None); // Worker doesn't publish prefill tokens
        assert_eq!(event.kv_used_blocks, Some(900));

        // Ensure no more events are waiting
        let no_msg =
            tokio::time::timeout(tokio::time::Duration::from_millis(50), subscriber.next()).await;
        assert!(no_msg.is_err(), "Expected no more messages, but found one");

        // Test 2: Publish 10 more metrics with same active_decode_blocks - should not trigger publish
        for _ in 0..10 {
            publisher.publish(None, None, Some(900)).unwrap(); // Keep same as last published
            tokio::time::sleep(tokio::time::Duration::from_micros(100)).await;
        }

        // Wait to ensure no events are published
        tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;

        // Verify no events are received
        let no_msg =
            tokio::time::timeout(tokio::time::Duration::from_millis(50), subscriber.next()).await;
        assert!(
            no_msg.is_err(),
            "Expected no messages when load metrics don't change"
        );

        drt.shutdown();

        Ok(())
    }
}

#[cfg(test)]
mod event_processor_tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio_util::sync::CancellationToken;

    /// Mock publisher that collects published events
    #[derive(Debug, Clone)]
    struct MockPublisher {
        events: Arc<Mutex<Vec<RouterEvent>>>,
        batches: Arc<Mutex<Vec<Vec<RouterEvent>>>>,
    }

    impl MockPublisher {
        fn new() -> Self {
            Self {
                events: Arc::new(Mutex::new(Vec::new())),
                batches: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn get_events(&self) -> Vec<RouterEvent> {
            self.events.lock().unwrap().clone()
        }

        fn get_batches(&self) -> Vec<Vec<RouterEvent>> {
            self.batches.lock().unwrap().clone()
        }
    }

    impl super::super::sinks::RouterEventBatchSink for MockPublisher {
        fn publish_events(
            &self,
            events: &[RouterEvent],
        ) -> impl Future<Output = Result<()>> + Send {
            self.events.lock().unwrap().extend_from_slice(events);
            self.batches.lock().unwrap().push(events.to_vec());
            async { Ok(()) }
        }
    }

    fn local_gpu_event(event: KvCacheEvent) -> Vec<PlacementEvent> {
        vec![PlacementEvent::local_gpu(1, event)]
    }

    fn local_gpu_batch(events: Vec<KvCacheEvent>) -> Vec<PlacementEvent> {
        events
            .into_iter()
            .map(|event| PlacementEvent::local_gpu(1, event))
            .collect()
    }

    fn local_host_event(event: KvCacheEvent) -> Vec<PlacementEvent> {
        vec![PlacementEvent::new(
            Placement::local_worker(1, event.dp_rank, StorageTier::HostPinned),
            event,
        )]
    }

    fn stored_event(
        event_id: u64,
        parent_hash: Option<u64>,
        block_hash: u64,
        dp_rank: u32,
    ) -> KvCacheEvent {
        KvCacheEvent {
            event_id,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: parent_hash.map(ExternalSequenceBlockHash),
                start_position: None,
                blocks: vec![KvCacheStoredBlockData {
                    block_hash: ExternalSequenceBlockHash(block_hash),
                    tokens_hash: LocalBlockHash(block_hash),
                    mm_extra_info: None,
                }],
            }),
            dp_rank,
        }
    }

    fn removed_event(event_id: u64, block_hash: u64, dp_rank: u32) -> KvCacheEvent {
        KvCacheEvent {
            event_id,
            data: KvCacheEventData::Removed(KvCacheRemoveData {
                block_hashes: vec![ExternalSequenceBlockHash(block_hash)],
            }),
            dp_rank,
        }
    }

    #[tokio::test]
    async fn recovery_barrier_waits_for_the_index_like_live_ingestion() {
        use dynamo_kv_indexer::host::{KvIndexerInterface, KvIndexerMetrics, LocalKvIndexer};
        for (is_rejected, is_offline) in [(false, false), (true, false), (false, true)] {
            let indexer_cancel = CancellationToken::new();
            if is_offline {
                indexer_cancel.cancel();
            }
            let indexer = Arc::new(LocalKvIndexer::new(
                indexer_cancel,
                4,
                Arc::new(KvIndexerMetrics::new_unregistered()),
                16,
            ));
            let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
            let cancel = CancellationToken::new();
            let publisher = MockPublisher::new();
            let task = tokio::spawn(run_event_processor_loop(
                publisher.clone(),
                1,
                cancel.clone(),
                rx,
                Some(indexer.clone()),
                Some(60_000),
                DEFAULT_MAX_BATCH_BLOCKS,
                EventDedupPolicy::RefCounted,
            ));
            let (done, ack) = tokio::sync::oneshot::channel();
            // A missing parent reaches the index and is rejected there, as on the live path.
            let parent = is_rejected.then_some(999);
            tx.send(local_gpu_batch(vec![stored_event(0, parent, 10, 0)]).into())
                .unwrap();
            tx.send(PublisherInput::Barrier(done)).unwrap();
            let result = tokio::time::timeout(Duration::from_secs(5), ack)
                .await
                .unwrap()
                .unwrap();
            if is_offline {
                assert!(result.is_err());
                // The listener must still be able to publish its terminal status.
                assert!(!cancel.is_cancelled());
            } else {
                result.unwrap();
                // No flush/sleep: the barrier means the index finished the batch,
                // even with an otherwise long publisher batching timeout.
                let matches = indexer
                    .find_matches(vec![LocalBlockHash(10)])
                    .await
                    .unwrap();
                assert_eq!(matches.scores.is_empty(), is_rejected);
            }
            drop(tx);
            task.await.unwrap();
        }
    }

    #[tokio::test]
    async fn test_native_list_coalesces_singleton_stores_without_timeout() {
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let handle = tokio::spawn(run_event_processor_loop(
            publisher.clone(),
            1,
            CancellationToken::new(),
            rx,
            None,
            None,
            DEFAULT_MAX_BATCH_BLOCKS,
            EventDedupPolicy::RefCounted,
        ));

        tx.send(
            local_gpu_batch(vec![
                stored_event(0, None, 10, 0),
                stored_event(1, Some(10), 11, 0),
                stored_event(2, Some(11), 12, 0),
            ])
            .into(),
        )
        .unwrap();
        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();
        assert_eq!(events.len(), 1);
        let KvCacheEventData::Stored(data) = &events[0].event.data else {
            panic!("expected stored event");
        };
        assert_eq!(data.blocks.len(), 3);
    }

    #[tokio::test]
    async fn test_idempotent_stores_publish_each_blocks_only_remove() {
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let handle = tokio::spawn(run_event_processor_loop(
            publisher.clone(),
            1,
            CancellationToken::new(),
            rx,
            None,
            None,
            DEFAULT_MAX_BATCH_BLOCKS,
            EventDedupPolicy::SetLike,
        ));

        // SGLang announces a block more than once and removes it once: a host block after an
        // auxiliary backup, a device block when a storage backend re-announces a split parent.
        tx.send(local_host_event(stored_event(0, None, 10, 0)).into())
            .unwrap();
        tx.send(local_host_event(stored_event(1, None, 10, 0)).into())
            .unwrap();
        tx.send(local_host_event(removed_event(2, 10, 0)).into())
            .unwrap();
        tx.send(local_gpu_event(stored_event(3, None, 20, 0)).into())
            .unwrap();
        tx.send(local_gpu_event(stored_event(4, None, 20, 0)).into())
            .unwrap();
        tx.send(local_gpu_event(removed_event(5, 20, 0)).into())
            .unwrap();
        drop(tx);
        handle.await.unwrap();

        let remove_tiers: Vec<StorageTier> = publisher
            .get_events()
            .into_iter()
            .filter(|event| matches!(event.event.data, KvCacheEventData::Removed(_)))
            .map(|event| event.storage_tier)
            .collect();
        assert_eq!(remove_tiers, [StorageTier::HostPinned, StorageTier::Device]);
    }

    #[tokio::test]
    async fn test_native_list_merges_removals_and_preserves_type_order() {
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let handle = tokio::spawn(run_event_processor_loop(
            publisher.clone(),
            1,
            CancellationToken::new(),
            rx,
            None,
            None,
            DEFAULT_MAX_BATCH_BLOCKS,
            EventDedupPolicy::RefCounted,
        ));

        tx.send(
            local_gpu_batch(vec![
                removed_event(0, 20, 0),
                removed_event(1, 21, 0),
                stored_event(2, None, 22, 0),
            ])
            .into(),
        )
        .unwrap();
        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();
        assert_eq!(events.len(), 2);
        let KvCacheEventData::Removed(removed) = &events[0].event.data else {
            panic!("expected removed event first");
        };
        assert_eq!(removed.block_hashes.len(), 2);
        assert!(matches!(events[1].event.data, KvCacheEventData::Stored(_)));
        assert_eq!(events[0].event.event_id, 1);
        assert_eq!(events[1].event.event_id, 2);
    }

    #[tokio::test]
    async fn test_native_list_flushes_all_structural_boundaries_in_order() {
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let handle = tokio::spawn(run_event_processor_loop(
            publisher.clone(),
            1,
            CancellationToken::new(),
            rx,
            None,
            None,
            DEFAULT_MAX_BATCH_BLOCKS,
            EventDedupPolicy::RefCounted,
        ));

        let host_removed = removed_event(5, 51, 1);
        let clear = KvCacheEvent {
            event_id: 7,
            data: KvCacheEventData::Cleared,
            dp_rank: 1,
        };
        tx.send(
            vec![
                PlacementEvent::local_gpu(1, stored_event(0, None, 10, 0)),
                PlacementEvent::local_gpu(1, stored_event(1, Some(10), 11, 0)),
                // Broken chain.
                PlacementEvent::local_gpu(1, stored_event(2, Some(99), 12, 0)),
                // Type boundary.
                PlacementEvent::local_gpu(1, removed_event(3, 12, 0)),
                // DP-rank boundary.
                PlacementEvent::local_gpu(1, removed_event(4, 50, 1)),
                // Storage-tier boundary.
                PlacementEvent::new(
                    Placement::local_worker(1, 1, StorageTier::HostPinned),
                    host_removed,
                ),
                // A second physical lower tier remains in the Worker domain.
                PlacementEvent::new(
                    Placement::local_worker(1, 1, StorageTier::Disk),
                    removed_event(6, 52, 1),
                ),
                // Clear boundary.
                PlacementEvent::new(Placement::local_worker(1, 1, StorageTier::Device), clear),
            ]
            .into(),
        )
        .unwrap();
        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();
        assert_eq!(events.len(), 7);
        assert!(matches!(events[0].event.data, KvCacheEventData::Stored(_)));
        let KvCacheEventData::Stored(first) = &events[0].event.data else {
            unreachable!();
        };
        assert_eq!(first.blocks.len(), 2);
        assert!(matches!(events[1].event.data, KvCacheEventData::Stored(_)));
        assert_eq!(events[2].event.dp_rank, 0);
        assert_eq!(events[3].event.dp_rank, 1);
        assert_eq!(events[3].storage_tier, StorageTier::Device);
        assert_eq!(events[4].storage_tier, StorageTier::HostPinned);
        assert_eq!(events[5].storage_tier, StorageTier::Disk);
        assert!(matches!(events[6].event.data, KvCacheEventData::Cleared));
        assert!(
            events
                .iter()
                .all(|event| { event.resolved_residency_domain() == Ok(ResidencyDomain::Worker) })
        );
        assert_eq!(
            events[6].reset_scope(),
            Ok(Some(ResetScope::Domain(ResidencyDomain::Worker)))
        );
        assert_eq!(
            events
                .iter()
                .map(|event| event.event.event_id)
                .collect::<Vec<_>>(),
            vec![1, 2, 3, 4, 5, 6, 7]
        );
        assert_eq!(publisher.get_batches().len(), 1);
        assert_eq!(publisher.get_batches()[0], events);
    }

    #[tokio::test]
    async fn test_no_timeout_flushes_each_native_list_independently() {
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let handle = tokio::spawn(run_event_processor_loop(
            publisher.clone(),
            1,
            CancellationToken::new(),
            rx,
            None,
            None,
            DEFAULT_MAX_BATCH_BLOCKS,
            EventDedupPolicy::RefCounted,
        ));

        tx.send(local_gpu_event(removed_event(0, 30, 0)).into())
            .unwrap();
        tx.send(local_gpu_event(removed_event(1, 31, 0)).into())
            .unwrap();
        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();
        assert_eq!(events.len(), 2);
        assert_eq!(publisher.get_batches().len(), 2);
        assert!(events.iter().all(|event| {
            matches!(&event.event.data, KvCacheEventData::Removed(data) if data.block_hashes.len() == 1)
        }));
    }

    #[tokio::test]
    async fn test_timeout_merges_compatible_tails_across_native_lists() {
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let handle = tokio::spawn(run_event_processor_loop(
            publisher.clone(),
            1,
            CancellationToken::new(),
            rx,
            None,
            Some(1_000),
            DEFAULT_MAX_BATCH_BLOCKS,
            EventDedupPolicy::RefCounted,
        ));

        tx.send(local_gpu_event(removed_event(0, 40, 0)).into())
            .unwrap();
        tx.send(local_gpu_event(removed_event(1, 41, 0)).into())
            .unwrap();
        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();
        assert_eq!(events.len(), 1);
        let KvCacheEventData::Removed(data) = &events[0].event.data else {
            panic!("expected removed event");
        };
        assert_eq!(data.block_hashes.len(), 2);
    }

    #[tokio::test]
    async fn test_size_cap_flushes_between_events_in_native_list() {
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let handle = tokio::spawn(run_event_processor_loop(
            publisher.clone(),
            1,
            CancellationToken::new(),
            rx,
            None,
            Some(1_000),
            DEFAULT_MAX_BATCH_BLOCKS,
            EventDedupPolicy::RefCounted,
        ));

        let events = (0..=DEFAULT_MAX_BATCH_BLOCKS * 2)
            .map(|i| {
                let parent_hash = if i > 0 { Some((i - 1) as u64) } else { None };
                stored_event(i as u64, parent_hash, i as u64, 0)
            })
            .collect();
        tx.send(local_gpu_batch(events).into()).unwrap();
        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();
        assert_eq!(events.len(), 3);
        assert_eq!(
            events
                .iter()
                .map(|event| event.event.event_id)
                .collect::<Vec<_>>(),
            vec![1, 2, 3]
        );

        let stored = events
            .iter()
            .map(|event| {
                let KvCacheEventData::Stored(data) = &event.event.data else {
                    panic!("expected stored event");
                };
                data
            })
            .collect::<Vec<_>>();
        assert_eq!(
            stored
                .iter()
                .map(|data| data.blocks.len())
                .collect::<Vec<_>>(),
            vec![DEFAULT_MAX_BATCH_BLOCKS, DEFAULT_MAX_BATCH_BLOCKS, 1]
        );
        assert_eq!(stored[0].parent_hash, None);
        assert_eq!(
            stored[1].parent_hash,
            Some(ExternalSequenceBlockHash(
                DEFAULT_MAX_BATCH_BLOCKS as u64 - 1
            ))
        );
        assert_eq!(
            stored[2].parent_hash,
            Some(ExternalSequenceBlockHash(
                (DEFAULT_MAX_BATCH_BLOCKS * 2) as u64 - 1
            ))
        );
        assert_eq!(
            stored
                .iter()
                .flat_map(|data| data.blocks.iter().map(|block| block.block_hash.0))
                .collect::<Vec<_>>(),
            (0..=DEFAULT_MAX_BATCH_BLOCKS as u64 * 2).collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn test_size_cap_does_not_split_one_source_event() {
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let handle = tokio::spawn(run_event_processor_loop(
            publisher.clone(),
            1,
            CancellationToken::new(),
            rx,
            None,
            Some(1_000),
            DEFAULT_MAX_BATCH_BLOCKS,
            EventDedupPolicy::RefCounted,
        ));

        let block_count = DEFAULT_MAX_BATCH_BLOCKS + 1;
        let event = KvCacheEvent {
            event_id: 0,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: (0..block_count)
                    .map(|i| KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(i as u64),
                        tokens_hash: LocalBlockHash(i as u64),
                        mm_extra_info: None,
                    })
                    .collect(),
            }),
            dp_rank: 0,
        };
        tx.send(local_gpu_event(event).into()).unwrap();
        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();
        assert_eq!(events.len(), 1);
        let KvCacheEventData::Stored(data) = &events[0].event.data else {
            panic!("expected stored event");
        };
        assert_eq!(data.blocks.len(), block_count);
    }

    /// Test that pushing N removed events results in batched output
    /// Uses a 10ms timeout to ensure events are batched (events sent rapidly)
    #[tokio::test]
    async fn test_run_event_processor_loop_batches_removed_events_20() {
        test_removed_events_batching(20, Some(10)).await; // 20 events, 10ms timeout
    }

    #[tokio::test]
    async fn test_run_event_processor_loop_batches_removed_events_10() {
        test_removed_events_batching(10, Some(10)).await; // 10 events, 10ms timeout
    }

    #[tokio::test]
    async fn test_run_event_processor_loop_batches_removed_events_5() {
        test_removed_events_batching(5, Some(10)).await; // 5 events, 10ms timeout
    }

    #[tokio::test]
    async fn test_run_event_processor_loop_batches_removed_events_3() {
        test_removed_events_batching(3, Some(10)).await; // 3 events, 10ms timeout
    }

    /// Helper function to test removed events batching with configurable count and timeout
    async fn test_removed_events_batching(event_count: usize, timeout_ms: Option<u64>) {
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let publisher_clone = publisher.clone();
        let cancellation_token = CancellationToken::new();

        let handle = tokio::spawn(async move {
            run_event_processor_loop(
                publisher_clone,
                1,
                cancellation_token,
                rx,
                None,
                timeout_ms,
                DEFAULT_MAX_BATCH_BLOCKS,
                EventDedupPolicy::RefCounted,
            )
            .await
        });

        for i in 0..event_count {
            let event = KvCacheEvent {
                event_id: i as u64,
                data: KvCacheEventData::Removed(KvCacheRemoveData {
                    block_hashes: vec![ExternalSequenceBlockHash(i as u64)],
                }),
                dp_rank: 0,
            };
            tx.send(local_gpu_event(event).into()).unwrap();
            // Yield to allow event processor to process the event
            tokio::task::yield_now().await;
        }

        // Wait for timeout to elapse so all events flush together as one batch
        // Add small buffer to ensure flush happens before channel close
        tokio::time::sleep(tokio::time::Duration::from_millis(
            timeout_ms.unwrap_or(0) + 1,
        ))
        .await;

        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();

        assert!(
            !events.is_empty(),
            "Should have received at least one event"
        );

        // With a long timeout (100ms) and rapid event sending, all events should batch into few output events
        // (first event may flush separately, rest should batch together)
        assert!(
            events.len() <= 2,
            "With long timeout ({timeout_ms:?}), all {event_count} events should batch into at most 2 output events (got {})",
            events.len()
        );

        let total_hashes: usize = events
            .iter()
            .map(|e| {
                if let KvCacheEventData::Removed(data) = &e.event.data {
                    data.block_hashes.len()
                } else {
                    0
                }
            })
            .sum();
        assert_eq!(
            total_hashes, event_count,
            "All {} block hashes should be accounted for",
            event_count
        );
    }

    /// Test sequential stored events accumulate with different counts
    /// Uses a longer timeout (100ms) to ensure events have time to batch
    #[tokio::test]
    async fn test_run_event_processor_loop_batches_stored_events_20() {
        test_stored_events_batching(20, Some(100)).await; // 20 events, 100ms timeout
    }

    #[tokio::test]
    async fn test_run_event_processor_loop_batches_stored_events_10() {
        test_stored_events_batching(10, Some(100)).await; // 10 events, 100ms timeout
    }

    #[tokio::test]
    async fn test_run_event_processor_loop_batches_stored_events_5() {
        test_stored_events_batching(5, Some(100)).await; // 5 events, 100ms timeout
    }

    #[tokio::test]
    async fn test_run_event_processor_loop_batches_stored_events_3() {
        test_stored_events_batching(3, Some(100)).await; // 3 events, 100ms timeout
    }

    /// Helper function to test stored events batching with configurable count and timeout
    async fn test_stored_events_batching(event_count: usize, timeout_ms: Option<u64>) {
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let publisher_clone = publisher.clone();
        let cancellation_token = CancellationToken::new();

        let handle = tokio::spawn(async move {
            run_event_processor_loop(
                publisher_clone,
                1,
                cancellation_token,
                rx,
                None,
                timeout_ms,
                DEFAULT_MAX_BATCH_BLOCKS,
                EventDedupPolicy::RefCounted,
            )
            .await
        });

        for i in 0..event_count {
            // For sequential batching, each event's parent_hash should be the previous event's block_hash
            let parent_hash = if i == 0 {
                Some(ExternalSequenceBlockHash(0)) // First event has parent_hash = 0
            } else {
                Some(ExternalSequenceBlockHash((i - 1) as u64)) // Subsequent events reference previous block
            };

            let event = KvCacheEvent {
                event_id: i as u64,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash,
                    start_position: None,
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(i as u64),
                        tokens_hash: LocalBlockHash(i as u64 * 100),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank: 0,
            };
            tx.send(local_gpu_event(event).into()).unwrap();
            // Small sleep to allow event processor to batch events
            tokio::time::sleep(tokio::time::Duration::from_micros(100)).await;
        }

        // Give the processor time to process all events before closing the channel
        tokio::time::sleep(tokio::time::Duration::from_millis(2)).await;

        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();

        assert!(
            !events.is_empty(),
            "Should have received at least one event"
        );

        // With a long timeout, events should be batched. Either 1 or can be at most 2, if the first event flushes separately due to initial timestamp.
        assert!(
            events.len() <= 2,
            "With long timeout ({timeout_ms:?}) and sequential parent hashes, all {event_count} events should batch into at most 2 output events (got {})",
            events.len()
        );
        if events.len() == 2 {
            // If we got 2 events, the first one should contain only the first block, and the second should contain the rest
            if let KvCacheEventData::Stored(data) = &events[0].event.data {
                assert_eq!(
                    data.blocks.len(),
                    1,
                    "If 2 events, first event should have 1 block (got {})",
                    data.blocks.len()
                );
            } else {
                panic!("Expected Stored event");
            }
        }

        let total_blocks: usize = events
            .iter()
            .map(|e| {
                if let KvCacheEventData::Stored(data) = &e.event.data {
                    data.blocks.len()
                } else {
                    0
                }
            })
            .sum();
        assert_eq!(
            total_blocks, event_count,
            "All {} blocks should be accounted for",
            event_count
        );
    }

    /// Test non-sequential stored events trigger flush
    #[tokio::test]
    async fn test_run_event_processor_loop_non_sequential_flush() {
        let timeout_ms = Some(100); // 100ms timeout

        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let publisher_clone = publisher.clone();
        let cancellation_token = CancellationToken::new();

        let handle = tokio::spawn(async move {
            run_event_processor_loop(
                publisher_clone,
                1,
                cancellation_token,
                rx,
                None,
                timeout_ms,
                DEFAULT_MAX_BATCH_BLOCKS,
                EventDedupPolicy::RefCounted,
            )
            .await
            // SLEEP HERE?! so that events are not batched!
        });

        for i in 0..3 {
            let event = KvCacheEvent {
                event_id: i as u64,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: Some(ExternalSequenceBlockHash((i + 1) as u64 * 100)),
                    start_position: None,
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(i as u64),
                        tokens_hash: LocalBlockHash(i as u64 * 100),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank: 0,
            };
            tx.send(local_gpu_event(event).into()).unwrap();
        }

        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();

        assert!(!events.is_empty(), "Should have received events");

        // With non-sequential parent hashes, each event should trigger a flush
        // So we expect 3 separate events
        assert_eq!(
            events.len(),
            3,
            "Non-sequential events should trigger flush, resulting in 3 separate events"
        );

        let total_blocks: usize = events
            .iter()
            .map(|e| {
                if let KvCacheEventData::Stored(data) = &e.event.data {
                    data.blocks.len()
                } else {
                    0
                }
            })
            .sum();
        assert_eq!(total_blocks, 3, "All 3 blocks should be accounted for");
    }

    /// Test that reusing an older parent hash breaks the current sequential batch.
    #[tokio::test]
    async fn test_run_event_processor_loop_reused_parent_hash_breaks_chain() {
        let timeout_ms = Some(100); // 100ms timeout

        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let publisher_clone = publisher.clone();
        let cancellation_token = CancellationToken::new();

        let handle = tokio::spawn(async move {
            run_event_processor_loop(
                publisher_clone,
                1,
                cancellation_token,
                rx,
                None,
                timeout_ms,
                DEFAULT_MAX_BATCH_BLOCKS,
                EventDedupPolicy::RefCounted,
            )
            .await
        });

        tx.send(
            local_gpu_event(KvCacheEvent {
                event_id: 0,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: None,
                    start_position: Some(10),
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(1),
                        tokens_hash: LocalBlockHash(100),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank: 0,
            })
            .into(),
        )
        .unwrap();
        tokio::task::yield_now().await;

        tx.send(
            local_gpu_event(KvCacheEvent {
                event_id: 1,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: Some(ExternalSequenceBlockHash(1)),
                    start_position: Some(11_111),
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(2),
                        tokens_hash: LocalBlockHash(200),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank: 0,
            })
            .into(),
        )
        .unwrap();
        tokio::task::yield_now().await;

        tx.send(
            local_gpu_event(KvCacheEvent {
                event_id: 2,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: Some(ExternalSequenceBlockHash(1)),
                    start_position: Some(20),
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(3),
                        tokens_hash: LocalBlockHash(300),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank: 0,
            })
            .into(),
        )
        .unwrap();

        tokio::time::sleep(tokio::time::Duration::from_millis(2)).await;

        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();

        assert_eq!(
            events.len(),
            2,
            "Reused parent hash should flush the current batch before starting a new one"
        );

        if let KvCacheEventData::Stored(data) = &events[0].event.data {
            assert_eq!(
                data.blocks.len(),
                2,
                "First batch should keep the valid chain"
            );
            assert_eq!(
                data.parent_hash, None,
                "First batch should preserve the original root parent"
            );
            assert_eq!(
                data.start_position,
                Some(10),
                "First batch should preserve the original start position"
            );
        } else {
            panic!("Expected first event to be Stored");
        }

        if let KvCacheEventData::Stored(data) = &events[1].event.data {
            assert_eq!(
                data.blocks.len(),
                1,
                "Second batch should contain only the inconsistent event"
            );
            assert_eq!(
                data.parent_hash,
                Some(ExternalSequenceBlockHash(1)),
                "Second batch should preserve the reused parent hash"
            );
            assert_eq!(
                data.start_position,
                Some(20),
                "Second batch should keep the new root's start position"
            );
        } else {
            panic!("Expected second event to be Stored");
        }
    }

    /// Test that with short timeout and slow input, events are NOT batched
    /// Parametrized over different timeout values: 0ms, 0.1ms, 0.2ms
    /// All use 2ms delay between events, so each event times out before the next arrives
    #[tokio::test]
    async fn test_run_event_processor_loop_no_batching_with_slow_input_0ms() {
        test_no_batching_with_slow_input(None).await; // disabled (no timeout)
    }

    #[tokio::test]
    async fn test_run_event_processor_loop_no_batching_with_slow_input_0_1ms() {
        test_no_batching_with_slow_input(Some(1)).await; // 1ms timeout (was 0.1ms in us)
    }

    #[tokio::test]
    async fn test_run_event_processor_loop_no_batching_with_slow_input_0_2ms() {
        test_no_batching_with_slow_input(Some(2)).await; // 2ms timeout (was 0.2ms in us)
    }

    /// Helper function to test no batching with slow input
    async fn test_no_batching_with_slow_input(timeout_ms: Option<u64>) {
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let publisher_clone = publisher.clone();
        let cancellation_token = CancellationToken::new();

        let handle = tokio::spawn(async move {
            run_event_processor_loop(
                publisher_clone,
                1,
                cancellation_token,
                rx,
                None,
                timeout_ms,
                DEFAULT_MAX_BATCH_BLOCKS,
                EventDedupPolicy::RefCounted,
            )
            .await
        });

        // Send 5 removed events with 2ms delay between each
        // Since timeout is <= 0.2ms, each event should timeout and be sent individually
        for i in 0..5 {
            let event = KvCacheEvent {
                event_id: i as u64,
                data: KvCacheEventData::Removed(KvCacheRemoveData {
                    block_hashes: vec![ExternalSequenceBlockHash(i as u64)],
                }),
                dp_rank: 0,
            };
            tx.send(local_gpu_event(event).into()).unwrap();
            // Wait 2ms between events (much longer than the timeout)
            // This ensures each event times out before the next one arrives
            tokio::time::sleep(tokio::time::Duration::from_millis(2)).await;
        }

        // Give the processor time to process the last event
        tokio::time::sleep(tokio::time::Duration::from_millis(2)).await;

        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();

        assert!(!events.is_empty(), "Should have received events");

        // With slow input (2ms delay) and short timeout, most events should be sent individually
        // We expect at least 3 separate events (showing reduced batching)
        assert!(
            events.len() >= 3,
            "With slow input (2ms delay) and timeout={timeout_ms:?}, should have at least 3 separate events (got {})",
            events.len()
        );

        let total_hashes: usize = events
            .iter()
            .map(|e| {
                if let KvCacheEventData::Removed(data) = &e.event.data {
                    data.block_hashes.len()
                } else {
                    0
                }
            })
            .sum();
        assert_eq!(
            total_hashes, 5,
            "All 5 block hashes should be accounted for"
        );
    }

    /// Test that switching between Removed and Stored events causes immediate flush
    #[tokio::test]
    async fn test_event_type_switching_causes_flush() {
        let timeout_ms = Some(100); // 100ms timeout

        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let publisher_clone = publisher.clone();
        let cancellation_token = CancellationToken::new();

        let handle = tokio::spawn(async move {
            run_event_processor_loop(
                publisher_clone,
                1,
                cancellation_token,
                rx,
                None,
                timeout_ms,
                DEFAULT_MAX_BATCH_BLOCKS,
                EventDedupPolicy::RefCounted,
            )
            .await
        });

        // Send a Removed event
        tx.send(
            local_gpu_event(KvCacheEvent {
                event_id: 0,
                data: KvCacheEventData::Removed(KvCacheRemoveData {
                    block_hashes: vec![ExternalSequenceBlockHash(0)],
                }),
                dp_rank: 0,
            })
            .into(),
        )
        .unwrap();

        // Small sleep
        tokio::time::sleep(tokio::time::Duration::from_micros(100)).await;

        // Send a Stored event (should cause flush of the Removed event)
        tx.send(
            local_gpu_event(KvCacheEvent {
                event_id: 1,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: Some(ExternalSequenceBlockHash(0)),
                    start_position: None,
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(1),
                        tokens_hash: LocalBlockHash(100),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank: 0,
            })
            .into(),
        )
        .unwrap();

        // Give time for processing
        tokio::time::sleep(tokio::time::Duration::from_millis(2)).await;

        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();

        // Should have 2 events: one Removed, one Stored (not batched together)
        assert_eq!(
            events.len(),
            2,
            "Switching from Removed to Stored should cause immediate flush, resulting in 2 separate events"
        );
    }

    #[tokio::test]
    async fn test_host_tier_events_are_published_and_preserved() {
        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let publisher_clone = publisher.clone();
        let cancellation_token = CancellationToken::new();

        let handle = tokio::spawn(async move {
            run_event_processor_loop(
                publisher_clone,
                1,
                cancellation_token,
                rx,
                None,
                Some(100),
                DEFAULT_MAX_BATCH_BLOCKS,
                EventDedupPolicy::RefCounted,
            )
            .await
        });

        tx.send(
            local_host_event(KvCacheEvent {
                event_id: 0,
                data: KvCacheEventData::Removed(KvCacheRemoveData {
                    block_hashes: vec![ExternalSequenceBlockHash(42)],
                }),
                dp_rank: 0,
            })
            .into(),
        )
        .unwrap();

        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();
        assert_eq!(
            events.len(),
            1,
            "Expected a single published host-tier event"
        );
        assert_eq!(events[0].storage_tier, StorageTier::HostPinned);

        let KvCacheEventData::Removed(data) = &events[0].event.data else {
            panic!("Expected Removed event");
        };
        assert_eq!(data.block_hashes, vec![ExternalSequenceBlockHash(42)]);
    }

    #[tokio::test]
    async fn test_storage_tier_change_causes_flush() {
        let timeout_ms = Some(100);

        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let publisher_clone = publisher.clone();
        let cancellation_token = CancellationToken::new();

        let handle = tokio::spawn(async move {
            run_event_processor_loop(
                publisher_clone,
                1,
                cancellation_token,
                rx,
                None,
                timeout_ms,
                DEFAULT_MAX_BATCH_BLOCKS,
                EventDedupPolicy::RefCounted,
            )
            .await
        });

        tx.send(
            local_host_event(KvCacheEvent {
                event_id: 0,
                data: KvCacheEventData::Removed(KvCacheRemoveData {
                    block_hashes: vec![ExternalSequenceBlockHash(1)],
                }),
                dp_rank: 0,
            })
            .into(),
        )
        .unwrap();
        tokio::task::yield_now().await;

        tx.send(
            local_gpu_event(KvCacheEvent {
                event_id: 1,
                data: KvCacheEventData::Removed(KvCacheRemoveData {
                    block_hashes: vec![ExternalSequenceBlockHash(2)],
                }),
                dp_rank: 0,
            })
            .into(),
        )
        .unwrap();

        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();
        assert_eq!(
            events.len(),
            2,
            "Changing storage tier should flush the current batch"
        );
        assert_eq!(events[0].storage_tier, StorageTier::HostPinned);
        assert_eq!(events[1].storage_tier, StorageTier::Device);
    }

    /// Test that dp_rank change causes immediate flush
    #[tokio::test]
    async fn test_dp_rank_change_causes_flush() {
        let timeout_ms = Some(100); // 100ms timeout

        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let publisher_clone = publisher.clone();
        let cancellation_token = CancellationToken::new();

        let handle = tokio::spawn(async move {
            run_event_processor_loop(
                publisher_clone,
                1,
                cancellation_token,
                rx,
                None,
                timeout_ms,
                DEFAULT_MAX_BATCH_BLOCKS,
                EventDedupPolicy::RefCounted,
            )
            .await
        });

        // Send events with dp_rank=0
        for i in 0..3 {
            tx.send(
                local_gpu_event(KvCacheEvent {
                    event_id: i as u64,
                    data: KvCacheEventData::Removed(KvCacheRemoveData {
                        block_hashes: vec![ExternalSequenceBlockHash(i as u64)],
                    }),
                    dp_rank: 0,
                })
                .into(),
            )
            .unwrap();
            tokio::task::yield_now().await;
        }

        // Send events with dp_rank=1 (should cause flush of previous batch)
        for i in 3..6 {
            tx.send(
                local_gpu_event(KvCacheEvent {
                    event_id: i as u64,
                    data: KvCacheEventData::Removed(KvCacheRemoveData {
                        block_hashes: vec![ExternalSequenceBlockHash(i as u64)],
                    }),
                    dp_rank: 1,
                })
                .into(),
            )
            .unwrap();
            tokio::task::yield_now().await;
        }

        // Give time for processing
        tokio::time::sleep(tokio::time::Duration::from_millis(2)).await;

        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();

        // Should have 2 events: one for dp_rank=0 batch, one for dp_rank=1 batch
        assert_eq!(
            events.len(),
            2,
            "dp_rank change should cause immediate flush, resulting in 2 separate events"
        );

        // Verify all 6 block hashes are accounted for
        let total_hashes: usize = events
            .iter()
            .map(|e| {
                if let KvCacheEventData::Removed(data) = &e.event.data {
                    data.block_hashes.len()
                } else {
                    0
                }
            })
            .sum();
        assert_eq!(
            total_hashes, 6,
            "All 6 block hashes should be accounted for"
        );

        // Verify dp_rank is correct for each batch
        assert_eq!(
            events[0].event.dp_rank, 0,
            "First batch should have dp_rank=0"
        );
        assert_eq!(
            events[1].event.dp_rank, 1,
            "Second batch should have dp_rank=1"
        );
    }

    /// Test that flushed events have correct metadata (event_id, dp_rank)
    /// This verifies that metadata is NOT overwritten before flush
    #[tokio::test]
    async fn test_flushed_events_have_correct_metadata() {
        let timeout_ms = Some(100); // 100ms timeout

        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let publisher_clone = publisher.clone();
        let cancellation_token = CancellationToken::new();

        let handle = tokio::spawn(async move {
            run_event_processor_loop(
                publisher_clone,
                1,
                cancellation_token,
                rx,
                None,
                timeout_ms,
                DEFAULT_MAX_BATCH_BLOCKS,
                EventDedupPolicy::RefCounted,
            )
            .await
        });

        // Send first batch: 3 events with dp_rank=0, event_ids 10-12
        for i in 0..3 {
            tx.send(
                local_gpu_event(KvCacheEvent {
                    event_id: 10 + i as u64,
                    data: KvCacheEventData::Removed(KvCacheRemoveData {
                        block_hashes: vec![ExternalSequenceBlockHash(i as u64)],
                    }),
                    dp_rank: 0,
                })
                .into(),
            )
            .unwrap();
            tokio::task::yield_now().await;
        }

        // Send second batch: 2 events with dp_rank=1, event_ids 20-21
        // This should flush the first batch with dp_rank=0
        for i in 0..2 {
            tx.send(
                local_gpu_event(KvCacheEvent {
                    event_id: 20 + i as u64,
                    data: KvCacheEventData::Removed(KvCacheRemoveData {
                        block_hashes: vec![ExternalSequenceBlockHash((i + 3) as u64)],
                    }),
                    dp_rank: 1,
                })
                .into(),
            )
            .unwrap();
            tokio::task::yield_now().await;
        }

        tokio::time::sleep(tokio::time::Duration::from_millis(2)).await;

        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();

        assert_eq!(
            events.len(),
            2,
            "Should have 2 events (one per dp_rank batch)"
        );

        // First event should have dp_rank=0 and monotonic batch event_id=1
        assert_eq!(
            events[0].event.dp_rank, 0,
            "First batch should have dp_rank=0"
        );
        assert_eq!(
            events[0].event.event_id, 1,
            "First batch should have monotonic event_id=1"
        );

        // Second event should have dp_rank=1 and monotonic batch event_id=2
        assert_eq!(
            events[1].event.dp_rank, 1,
            "Second batch should have dp_rank=1"
        );
        assert_eq!(
            events[1].event.event_id, 2,
            "Second batch should have monotonic event_id=2"
        );
    }

    /// Test that events after a long idle period flush immediately (stale timer).
    /// This gives low latency for sparse important events after idle periods.
    /// After the initial stale flush, subsequent rapid events batch normally.
    #[tokio::test]
    async fn test_first_event_after_idle_flushes_immediately_then_batches() {
        let timeout_ms = Some(50); // 50ms timeout

        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let publisher_clone = publisher.clone();
        let cancellation_token = CancellationToken::new();

        let handle = tokio::spawn(async move {
            run_event_processor_loop(
                publisher_clone,
                1,
                cancellation_token,
                rx,
                None,
                timeout_ms,
                DEFAULT_MAX_BATCH_BLOCKS,
                EventDedupPolicy::RefCounted,
            )
            .await
        });

        // Wait longer than timeout to simulate idle period (timer becomes stale)
        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;

        // Send 3 events rapidly - first should flush immediately (stale timer),
        // remaining 2 should batch together
        for i in 0..3 {
            tx.send(
                local_gpu_event(KvCacheEvent {
                    event_id: i as u64,
                    data: KvCacheEventData::Removed(KvCacheRemoveData {
                        block_hashes: vec![ExternalSequenceBlockHash(i as u64)],
                    }),
                    dp_rank: 0,
                })
                .into(),
            )
            .unwrap();
            tokio::task::yield_now().await;
        }

        // Wait for timeout to elapse so remaining batch flushes
        tokio::time::sleep(tokio::time::Duration::from_millis(60)).await;

        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();

        // First event flushes immediately (stale timer), remaining 2 batch together
        assert_eq!(
            events.len(),
            2,
            "First event should flush immediately (stale), remaining 2 should batch"
        );

        // First event has 1 hash, second event (batch) has 2 hashes
        let first_len = if let KvCacheEventData::Removed(data) = &events[0].event.data {
            data.block_hashes.len()
        } else {
            0
        };
        let second_len = if let KvCacheEventData::Removed(data) = &events[1].event.data {
            data.block_hashes.len()
        } else {
            0
        };
        assert_eq!(first_len, 1, "First event should have 1 hash");
        assert_eq!(second_len, 2, "Second event (batched) should have 2 hashes");
    }

    /// Test that stored events with dp_rank change have correct metadata
    #[tokio::test]
    async fn test_stored_events_with_dp_rank_change_correct_metadata() {
        let timeout_ms = Some(100); // 100ms timeout

        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let publisher_clone = publisher.clone();
        let cancellation_token = CancellationToken::new();

        let handle = tokio::spawn(async move {
            run_event_processor_loop(
                publisher_clone,
                1,
                cancellation_token,
                rx,
                None,
                timeout_ms,
                DEFAULT_MAX_BATCH_BLOCKS,
                EventDedupPolicy::RefCounted,
            )
            .await
        });

        // Send first batch: 2 sequential stored events with dp_rank=0, event_ids 100-101
        tx.send(
            local_gpu_event(KvCacheEvent {
                event_id: 100,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: Some(ExternalSequenceBlockHash(0)),
                    start_position: None,
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(1),
                        tokens_hash: LocalBlockHash(100),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank: 0,
            })
            .into(),
        )
        .unwrap();
        tokio::task::yield_now().await;

        tx.send(
            local_gpu_event(KvCacheEvent {
                event_id: 101,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: Some(ExternalSequenceBlockHash(1)),
                    start_position: None,
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(2),
                        tokens_hash: LocalBlockHash(200),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank: 0,
            })
            .into(),
        )
        .unwrap();
        tokio::task::yield_now().await;

        // Send second batch: 1 event with dp_rank=1, event_id=200
        // This should flush the first batch with dp_rank=0, event_id=101
        tx.send(
            local_gpu_event(KvCacheEvent {
                event_id: 200,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: Some(ExternalSequenceBlockHash(0)),
                    start_position: None,
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(100),
                        tokens_hash: LocalBlockHash(1000),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank: 1,
            })
            .into(),
        )
        .unwrap();

        tokio::time::sleep(tokio::time::Duration::from_millis(2)).await;

        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();

        assert_eq!(
            events.len(),
            2,
            "Should have 2 events (one per dp_rank batch)"
        );

        // First batch: dp_rank=0, monotonic event_id=1
        assert_eq!(
            events[0].event.dp_rank, 0,
            "First batch should have dp_rank=0"
        );
        assert_eq!(
            events[0].event.event_id, 1,
            "First batch should have monotonic event_id=1"
        );

        // Second batch: dp_rank=1, monotonic event_id=2
        assert_eq!(
            events[1].event.dp_rank, 1,
            "Second batch should have dp_rank=1"
        );
        assert_eq!(
            events[1].event.event_id, 2,
            "Second batch should have monotonic event_id=2"
        );

        // Verify block counts
        if let KvCacheEventData::Stored(data) = &events[0].event.data {
            assert_eq!(data.blocks.len(), 2, "First batch should have 2 blocks");
        } else {
            panic!("Expected Stored event");
        }
        if let KvCacheEventData::Stored(data) = &events[1].event.data {
            assert_eq!(data.blocks.len(), 1, "Second batch should have 1 block");
        } else {
            panic!("Expected Stored event");
        }
    }

    /// Test that extending a batch does NOT change parent_hash
    /// First event with parent_hash=None should keep it None even if subsequent events have Some(X)
    #[tokio::test]
    async fn test_batch_parent_hash_preserved_when_extending() {
        let timeout_ms = Some(100); // 100ms timeout

        let (tx, rx) = mpsc::unbounded_channel::<PublisherInput>();
        let publisher = MockPublisher::new();
        let publisher_clone = publisher.clone();
        let cancellation_token = CancellationToken::new();

        let handle = tokio::spawn(async move {
            run_event_processor_loop(
                publisher_clone,
                1,
                cancellation_token,
                rx,
                None,
                timeout_ms,
                DEFAULT_MAX_BATCH_BLOCKS,
                EventDedupPolicy::RefCounted,
            )
            .await
        });

        // First event: parent_hash=None, block_hash=1
        tx.send(
            local_gpu_event(KvCacheEvent {
                event_id: 0,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: None, // Root block with no parent
                    start_position: Some(10),
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(1),
                        tokens_hash: LocalBlockHash(100),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank: 0,
            })
            .into(),
        )
        .unwrap();
        tokio::task::yield_now().await;

        // Second event: parent_hash=Some(1), block_hash=2 (sequential)
        tx.send(
            local_gpu_event(KvCacheEvent {
                event_id: 1,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: Some(ExternalSequenceBlockHash(1)), // Points to previous block
                    start_position: Some(999),
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(2),
                        tokens_hash: LocalBlockHash(200),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank: 0,
            })
            .into(),
        )
        .unwrap();
        tokio::task::yield_now().await;

        // Third event: parent_hash=Some(2), block_hash=3 (sequential)
        tx.send(
            local_gpu_event(KvCacheEvent {
                event_id: 2,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: Some(ExternalSequenceBlockHash(2)),
                    start_position: Some(1_234),
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(3),
                        tokens_hash: LocalBlockHash(300),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank: 0,
            })
            .into(),
        )
        .unwrap();

        tokio::time::sleep(tokio::time::Duration::from_millis(2)).await;

        drop(tx);
        handle.await.unwrap();

        let events = publisher.get_events();

        assert_eq!(
            events.len(),
            1,
            "All 3 sequential events should batch into 1"
        );

        // The batch should have parent_hash=None (preserved from first event)
        if let KvCacheEventData::Stored(data) = &events[0].event.data {
            assert_eq!(data.blocks.len(), 3, "Batch should have 3 blocks");
            assert_eq!(
                data.parent_hash, None,
                "Batch parent_hash should remain None (from first event), NOT overwritten by subsequent events"
            );
            assert_eq!(
                data.start_position,
                Some(10),
                "Batch start_position should remain anchored to the first event"
            );
        } else {
            panic!("Expected Stored event");
        }
    }
}

#[cfg(test)]
mod event_plane_batch_tests {
    use super::*;
    use dynamo_kv_events::event::{
        KvCacheEvent, KvCacheEventData, KvCacheRemoveData, KvCacheStoreData,
        KvCacheStoredBlockData, RouterEvent,
    };
    use dynamo_kv_hashing::multimodal::{BlockExtraInfo, BlockMmObjectInfo};
    use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
    use dynamo_runtime::config::environment_names::zmq_broker as broker_env;
    use dynamo_runtime::distributed::DistributedConfig;
    use dynamo_runtime::transports::event_plane::{
        EventPublisher, EventSubscriber, EventTransportKind, MsgpackCodec,
    };
    use dynamo_runtime::{DistributedRuntime, Runtime};

    use super::super::sinks::{
        EventPlanePublisher, MAX_EVENT_PLANE_KV_EVENT_BATCH_BLOCKS,
        MAX_EVENT_PLANE_KV_EVENTS_PER_BATCH, RouterEventBatchSink, event_plane_event_batches,
    };

    fn router_event(event_id: u64) -> RouterEvent {
        removed_router_event(event_id, 1)
    }

    fn removed_router_event(event_id: u64, block_count: usize) -> RouterEvent {
        RouterEvent::new(
            7,
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Removed(KvCacheRemoveData {
                    block_hashes: (0..block_count)
                        .map(|index| ExternalSequenceBlockHash(event_id * 100_000 + index as u64))
                        .collect(),
                }),
                dp_rank: (event_id % 2) as u32,
            },
        )
    }

    fn stored_router_event(event_id: u64, block_count: usize) -> RouterEvent {
        stored_router_event_with_mm(event_id, block_count, false)
    }

    fn stored_router_event_with_mm(
        event_id: u64,
        block_count: usize,
        with_mm: bool,
    ) -> RouterEvent {
        RouterEvent::new(
            7,
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: None,
                    start_position: None,
                    blocks: (0..block_count)
                        .map(|index| KvCacheStoredBlockData {
                            block_hash: ExternalSequenceBlockHash(
                                event_id * 100_000 + index as u64,
                            ),
                            tokens_hash: LocalBlockHash(event_id * 100_000 + index as u64),
                            mm_extra_info: with_mm.then(|| BlockExtraInfo {
                                mm_objects: vec![BlockMmObjectInfo {
                                    mm_hash: event_id * 100_000 + index as u64,
                                    offsets: vec![(0, 16)],
                                }],
                            }),
                        })
                        .collect(),
                }),
                dp_rank: (event_id % 2) as u32,
            },
        )
    }

    fn production_stored_batch(with_mm: bool) -> Vec<RouterEvent> {
        assert_eq!(
            MAX_EVENT_PLANE_KV_EVENT_BATCH_BLOCKS % DEFAULT_MAX_BATCH_BLOCKS,
            0
        );
        (0..MAX_EVENT_PLANE_KV_EVENT_BATCH_BLOCKS / DEFAULT_MAX_BATCH_BLOCKS)
            .map(|event_id| {
                stored_router_event_with_mm(event_id as u64, DEFAULT_MAX_BATCH_BLOCKS, with_mm)
            })
            .collect()
    }

    fn encoded_wire_size(events: &[RouterEvent]) -> usize {
        let codec = MsgpackCodec;
        let payload = codec.encode_payload(&events).unwrap();
        codec
            .encode_envelope_parts(u64::MAX, u64::MAX, u64::MAX, KV_EVENT_SUBJECT, &payload)
            .unwrap()
            .len()
    }

    fn cleared_router_event(event_id: u64) -> RouterEvent {
        RouterEvent::new(
            7,
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Cleared,
                dp_rank: (event_id % 2) as u32,
            },
        )
    }

    #[test]
    fn production_event_plane_batches_fit_default_nats_payload() {
        const NATS_DEFAULT_MAX_PAYLOAD_BYTES: usize = 1024 * 1024;

        let plain_wire_size = encoded_wire_size(&production_stored_batch(false));
        assert!(
            plain_wire_size < NATS_DEFAULT_MAX_PAYLOAD_BYTES,
            "plain production batch encoded to {plain_wire_size} bytes"
        );

        let multimodal_wire_size = encoded_wire_size(&production_stored_batch(true));
        assert!(
            multimodal_wire_size < NATS_DEFAULT_MAX_PAYLOAD_BYTES,
            "single-object multimodal production batch encoded to {multimodal_wire_size} bytes"
        );

        for with_mm in [false, true] {
            let sparse_events = (0..MAX_EVENT_PLANE_KV_EVENT_BATCH_BLOCKS as u64)
                .map(|event_id| stored_router_event_with_mm(event_id, 1, with_mm))
                .collect::<Vec<_>>();
            assert!(
                encoded_wire_size(&sparse_events) > NATS_DEFAULT_MAX_PAYLOAD_BYTES,
                "sparse multimodal={with_mm} fixture should exceed the NATS payload limit without the event cap"
            );
            let batches = event_plane_event_batches(
                &sparse_events,
                MAX_EVENT_PLANE_KV_EVENTS_PER_BATCH,
                MAX_EVENT_PLANE_KV_EVENT_BATCH_BLOCKS,
            )
            .collect::<Vec<_>>();

            assert_eq!(batches.len(), 64);
            assert!(
                batches.iter().all(|batch| {
                    batch.len() <= MAX_EVENT_PLANE_KV_EVENTS_PER_BATCH
                        && encoded_wire_size(batch) < NATS_DEFAULT_MAX_PAYLOAD_BYTES
                }),
                "sparse multimodal={with_mm} batch exceeded an event or NATS payload cap"
            );
        }
    }

    #[test]
    fn translated_event_plane_batches_fit_default_nats_payload() {
        use dynamo_kv_events::event::{BlockIdMapping, BlockIdMappingUpdate};

        const NATS_DEFAULT_MAX_PAYLOAD_BYTES: usize = 1024 * 1024;
        let mut events = production_stored_batch(true);
        for event in &mut events {
            let KvCacheEventData::Stored(data) = &mut event.event.data else {
                unreachable!();
            };
            let mut stored = Vec::new();
            for block in &mut data.blocks {
                // Canonical hashes, engine IDs, and media labels are full-width
                // u64 values, unlike the small IDs in the generic fixture.
                block.block_hash.0 |= 1 << 63;
                block.tokens_hash.0 |= 1 << 63;
                block.mm_extra_info.as_mut().unwrap().mm_objects[0].mm_hash |= 1 << 63;
                stored.push(BlockIdMapping {
                    native: ExternalSequenceBlockHash(block.block_hash.0 ^ (1 << 62)),
                    routing: block.block_hash,
                });
            }
            event.block_id_mapping = Some(Box::new(BlockIdMappingUpdate {
                stored,
                removed: Vec::new(),
            }));
        }
        assert!(encoded_wire_size(&events) > NATS_DEFAULT_MAX_PAYLOAD_BYTES);
        let batches = event_plane_event_batches(
            &events,
            MAX_EVENT_PLANE_KV_EVENTS_PER_BATCH,
            MAX_EVENT_PLANE_KV_EVENT_BATCH_BLOCKS,
        )
        .collect::<Vec<_>>();
        assert_eq!(batches.len(), 2);
        assert_eq!(
            batches.iter().map(|batch| batch.len()).sum::<usize>(),
            events.len()
        );
        for batch in batches {
            let size = encoded_wire_size(batch);
            assert!(
                size < NATS_DEFAULT_MAX_PAYLOAD_BYTES,
                "translated batch encoded to {size} bytes"
            );
        }
    }

    #[test]
    fn event_plane_batching_counts_stored_and_removed_blocks() {
        let events = vec![
            stored_router_event(1, 2),
            removed_router_event(2, 2),
            cleared_router_event(3),
            removed_router_event(4, 1),
        ];

        let batches = event_plane_event_batches(&events, usize::MAX, 4).collect::<Vec<_>>();

        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0], &events[..3]);
        assert_eq!(batches[1], &events[3..]);
    }

    #[test]
    fn event_plane_batching_allows_one_oversized_event() {
        let events = vec![removed_router_event(1, 5), removed_router_event(2, 1)];

        let batches = event_plane_event_batches(&events, usize::MAX, 4).collect::<Vec<_>>();

        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0], &events[..1]);
        assert_eq!(batches[1], &events[1..]);
    }

    #[test]
    fn event_plane_batching_enforces_production_block_cap() {
        let events = vec![
            removed_router_event(1, MAX_EVENT_PLANE_KV_EVENT_BATCH_BLOCKS),
            router_event(2),
        ];

        let batches = event_plane_event_batches(
            &events,
            MAX_EVENT_PLANE_KV_EVENTS_PER_BATCH,
            MAX_EVENT_PLANE_KV_EVENT_BATCH_BLOCKS,
        )
        .collect::<Vec<_>>();

        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0], &events[..1]);
        assert_eq!(batches[1].len(), 1);
    }

    #[test]
    fn event_plane_batching_enforces_production_event_cap() {
        let events = (0..=MAX_EVENT_PLANE_KV_EVENTS_PER_BATCH as u64)
            .map(router_event)
            .collect::<Vec<_>>();

        let batches = event_plane_event_batches(
            &events,
            MAX_EVENT_PLANE_KV_EVENTS_PER_BATCH,
            MAX_EVENT_PLANE_KV_EVENT_BATCH_BLOCKS,
        )
        .collect::<Vec<_>>();

        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].len(), MAX_EVENT_PLANE_KV_EVENTS_PER_BATCH);
        assert_eq!(batches[1].len(), 1);
    }

    #[derive(Clone, Default)]
    struct SingletonSink {
        events: Arc<std::sync::Mutex<Vec<RouterEvent>>>,
    }

    impl RouterEventSink for SingletonSink {
        fn publish_event(
            &self,
            event: &RouterEvent,
        ) -> impl Future<Output = anyhow::Result<()>> + Send {
            self.events.lock().unwrap().push(event.clone());
            async { Ok(()) }
        }
    }

    #[tokio::test]
    async fn singleton_batch_sink_preserves_singleton_publication() {
        let sink = SingletonSink::default();
        let events = vec![router_event(1), router_event(2), router_event(3)];

        RouterEventBatchSink::publish_events(&sink, &events)
            .await
            .unwrap();

        assert_eq!(*sink.events.lock().unwrap(), events);
    }

    #[derive(Clone)]
    struct FailingSingletonSink {
        attempted_event_ids: Arc<std::sync::Mutex<Vec<u64>>>,
        failing_event_ids: Arc<Vec<u64>>,
    }

    impl RouterEventSink for FailingSingletonSink {
        fn publish_event(
            &self,
            event: &RouterEvent,
        ) -> impl Future<Output = anyhow::Result<()>> + Send {
            let event_id = event.event.event_id;
            self.attempted_event_ids.lock().unwrap().push(event_id);
            let should_fail = self.failing_event_ids.contains(&event_id);
            async move {
                if should_fail {
                    anyhow::bail!("synthetic publish failure for event {event_id}");
                }
                Ok(())
            }
        }
    }

    #[tokio::test]
    async fn batch_sink_reports_each_failure_and_attempts_later_events() {
        let attempted_event_ids = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = FailingSingletonSink {
            attempted_event_ids: Arc::clone(&attempted_event_ids),
            failing_event_ids: Arc::new(vec![2, 4]),
        };
        let events = (1..=4).map(router_event).collect::<Vec<_>>();

        let error = RouterEventBatchSink::publish_events(&sink, &events)
            .await
            .unwrap_err();

        assert_eq!(*attempted_event_ids.lock().unwrap(), vec![1, 2, 3, 4]);
        assert_eq!(
            error.to_string(),
            "2 publish attempt(s) failed; 2 event(s) dropped; first error: synthetic publish failure for event 2"
        );
    }

    #[tokio::test]
    async fn event_plane_publisher_roundtrips_batch_through_production_codec() {
        temp_env::async_with_vars(
            [
                (broker_env::DYN_ZMQ_BROKER_URL, None::<&str>),
                (broker_env::DYN_ZMQ_BROKER_ENABLED, None::<&str>),
            ],
            async {
                let runtime = Runtime::from_current().expect("create runtime handle");
                let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
                    .await
                    .expect("create distributed runtime");
                let component = drt
                    .namespace("kv-event-batch-codec-test")
                    .expect("create namespace")
                    .component("worker")
                    .expect("create component");
                let endpoint = component.endpoint("generate");
                let publisher = EventPublisher::for_endpoint_with_transport(
                    &endpoint,
                    KV_EVENT_SUBJECT,
                    EventTransportKind::Zmq,
                )
                .await
                .expect("create publisher");
                let mut subscriber = EventSubscriber::for_endpoint_with_transport(
                    &endpoint,
                    KV_EVENT_SUBJECT,
                    EventTransportKind::Zmq,
                )
                .await
                .expect("create subscriber")
                .typed::<Vec<RouterEvent>>();
                let sink = EventPlanePublisher(publisher);
                let events = vec![router_event(1), router_event(2), router_event(3)];

                let received = tokio::time::timeout(Duration::from_secs(5), async {
                    loop {
                        RouterEventBatchSink::publish_events(&sink, &events)
                            .await
                            .expect("publish event batch");
                        match tokio::time::timeout(Duration::from_millis(100), subscriber.next())
                            .await
                        {
                            Ok(Some(Ok((_envelope, received)))) => break received,
                            Ok(Some(Err(error))) => panic!("receive event batch: {error}"),
                            Ok(None) => panic!("event-plane stream closed"),
                            Err(_) => tokio::time::sleep(Duration::from_millis(10)).await,
                        }
                    }
                })
                .await
                .expect("subscriber should receive an event batch");

                assert_eq!(received, events);
                drt.shutdown();
            },
        )
        .await;
    }
}
