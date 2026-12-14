// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `LocalKvIndexer` and worker KV query tests. They stay here with `local.rs` and the
//! request-plane DTOs until that slice moves to `dynamo-kv-indexer`.

// ============================================================================
// LocalKvIndexer tests
// ============================================================================

mod local_indexer_tests {
    use std::sync::Arc;
    use std::time::Duration;

    use tokio::time;
    use tokio_util::sync::CancellationToken;

    use crate::prelude::*;
    use crate::testing::make_store_event_with_dp_rank;
    use crate::*;

    fn make_local_store_event(event_id: u64, block_hash: u64) -> RouterEvent {
        RouterEvent::new(
            0,
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: None,
                    start_position: None,
                    blocks: vec![KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(block_hash),
                        tokens_hash: LocalBlockHash(block_hash),
                        mm_extra_info: None,
                    }],
                }),
                dp_rank: 0,
            },
        )
    }

    fn make_local_remove_event(event_id: u64, block_hashes: &[u64]) -> RouterEvent {
        RouterEvent::new(
            0,
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Removed(KvCacheRemoveData {
                    block_hashes: block_hashes
                        .iter()
                        .copied()
                        .map(ExternalSequenceBlockHash)
                        .collect(),
                }),
                dp_rank: 0,
            },
        )
    }

    fn make_local_clear_event(event_id: u64) -> RouterEvent {
        RouterEvent {
            worker_id: 0,
            state_source: None,
            session_id: None,
            block_id_mapping: None,
            kv_cache_group: None,
            storage_tier: StorageTier::Device,
            residency_domain: WireResidencyDomain::default(),
            event: KvCacheEvent {
                event_id,
                data: KvCacheEventData::Cleared,
                dp_rank: 0,
            },
        }
    }

    #[tokio::test]
    async fn test_local_indexer_get_events_in_id_range_all_cases() {
        // Create indexer with small buffer (5 events max)
        let indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            5,
        );

        // Helper to create a test event
        let make_event = |id: u64| {
            RouterEvent::new(
                0,
                KvCacheEvent {
                    event_id: id,
                    data: KvCacheEventData::Stored(KvCacheStoreData {
                        parent_hash: None,
                        start_position: None,
                        blocks: vec![KvCacheStoredBlockData {
                            block_hash: ExternalSequenceBlockHash(id * 100),
                            tokens_hash: LocalBlockHash(id * 200),
                            mm_extra_info: None,
                        }],
                    }),
                    dp_rank: 0,
                },
            )
        };

        // Add 10 events (IDs 5-14), buffer keeps last 5: events 10-14
        for id in 5..15 {
            indexer
                .apply_event_with_buffer(make_event(id))
                .await
                .unwrap();
        }

        // Wait for events to be processed
        indexer.flush().await;

        let extract_events = |resp: WorkerKvQueryResponse| -> Vec<RouterEvent> {
            match resp {
                WorkerKvQueryResponse::Events { events: e, .. } => e,
                WorkerKvQueryResponse::TreeDump { events: e, .. } => e,
                _ => panic!("Unexpected response type: {:?}", resp),
            }
        };

        let extract_last_event_id = |resp: &WorkerKvQueryResponse| -> Option<u64> {
            match resp {
                WorkerKvQueryResponse::Events { last_event_id, .. } => Some(*last_event_id),
                WorkerKvQueryResponse::TreeDump { last_event_id, .. } => Some(*last_event_id),
                _ => None,
            }
        };

        let get_ids = |events: Vec<RouterEvent>| -> Vec<u64> {
            events.iter().map(|e| e.event.event_id).collect()
        };

        // Verify buffer state
        let buffer_events = indexer.get_all_events_in_buffer();
        assert_eq!(get_ids(buffer_events), vec![10, 11, 12, 13, 14]);

        // Buffer hits return the contiguous suffix through the buffered tail.
        let result = indexer.get_events_in_id_range(Some(11), None).await;
        assert_eq!(
            get_ids(extract_events(result.clone())),
            vec![11, 12, 13, 14]
        );
        assert_eq!(extract_last_event_id(&result), Some(14));

        let result = indexer.get_events_in_id_range(Some(10), Some(14)).await;
        assert_eq!(
            get_ids(extract_events(result.clone())),
            vec![10, 11, 12, 13, 14]
        );
        assert_eq!(extract_last_event_id(&result), Some(14));

        let result = indexer.get_events_in_id_range(Some(11), Some(12)).await;
        assert_eq!(
            get_ids(extract_events(result.clone())),
            vec![11, 12, 13, 14]
        );
        assert_eq!(extract_last_event_id(&result), Some(14));

        let result = indexer.get_events_in_id_range(Some(11), Some(20)).await;
        assert_eq!(
            get_ids(extract_events(result.clone())),
            vec![11, 12, 13, 14]
        );
        assert_eq!(extract_last_event_id(&result), Some(14));

        let result = indexer.get_events_in_id_range(Some(12), Some(12)).await;
        assert_eq!(get_ids(extract_events(result.clone())), vec![12, 13, 14]);
        assert_eq!(extract_last_event_id(&result), Some(14));

        // Tree dump path tests
        let result = indexer.get_events_in_id_range(None, None).await;
        match result {
            WorkerKvQueryResponse::TreeDump {
                events,
                last_event_id,
                ..
            } => {
                assert_eq!(events.len(), 10);
                assert_eq!(last_event_id, 14);
            }
            other => panic!("Expected TreeDump, got: {other:?}"),
        }

        let result = indexer.get_events_in_id_range(Some(7), None).await;
        match result {
            WorkerKvQueryResponse::TreeDump {
                events,
                last_event_id,
                ..
            } => {
                assert_eq!(events.len(), 10);
                assert_eq!(last_event_id, 14);
            }
            other => panic!("Expected TreeDump, got: {other:?}"),
        }

        // Edge cases
        let result = indexer.get_events_in_id_range(Some(15), Some(10)).await;
        assert!(matches!(result, WorkerKvQueryResponse::InvalidRange { .. }));

        let result = indexer.get_events_in_id_range(Some(100), Some(200)).await;
        assert!(matches!(result, WorkerKvQueryResponse::TooNew { .. }));

        let empty_indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            5,
        );
        let result = empty_indexer.get_events_in_id_range(None, None).await;
        match result {
            WorkerKvQueryResponse::TreeDump {
                last_event_id,
                events,
                ..
            } => {
                assert_eq!(
                    last_event_id, 0,
                    "empty buffer should return last_event_id=0"
                );
                assert!(events.is_empty(), "empty indexer should have no events");
            }
            other => panic!("Expected TreeDump, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn test_local_indexer_buffer_response_starts_at_last_all_domain_clear() {
        let indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            16,
        );

        for event in [
            make_local_store_event(10, 10),
            make_local_clear_event(11),
            make_local_store_event(12, 12),
            make_local_store_event(13, 13),
            make_local_clear_event(14),
            make_local_store_event(15, 15),
        ] {
            indexer.apply_event_with_buffer(event).await.unwrap();
        }
        indexer.flush().await;

        let event_ids = |response: WorkerKvQueryResponse| -> (Vec<u64>, u64) {
            match response {
                WorkerKvQueryResponse::Events {
                    events,
                    last_event_id,
                } => (
                    events.iter().map(|event| event.event.event_id).collect(),
                    last_event_id,
                ),
                other => panic!("Expected Events, got: {other:?}"),
            }
        };

        let (ids, last_event_id) = event_ids(indexer.get_events_in_id_range(Some(10), None).await);
        assert_eq!(ids, vec![14, 15]);
        assert_eq!(last_event_id, 15);

        let (ids, last_event_id) = event_ids(indexer.get_events_in_id_range(Some(12), None).await);
        assert_eq!(ids, vec![14, 15]);
        assert_eq!(last_event_id, 15);

        let (ids, last_event_id) = event_ids(indexer.get_events_in_id_range(Some(15), None).await);
        assert_eq!(ids, vec![15]);
        assert_eq!(last_event_id, 15);
    }

    #[tokio::test]
    async fn test_local_indexer_buffer_and_serialization() {
        let worker_id = 42u64;
        let token = CancellationToken::new();
        let metrics = Arc::new(KvIndexerMetrics::new_unregistered());
        let local_indexer = Arc::new(LocalKvIndexer::new(token, 4, metrics, 100));

        let test_event = RouterEvent::new(
            worker_id,
            KvCacheEvent {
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
            },
        );

        local_indexer
            .apply_event_with_buffer(test_event)
            .await
            .unwrap();

        local_indexer.flush().await;

        let buffered_events = local_indexer.get_all_events_in_buffer();
        assert_eq!(buffered_events.len(), 1);
        assert_eq!(buffered_events[0].worker_id, worker_id);

        // Test serialization round-trip
        let response = WorkerKvQueryResponse::Events {
            events: buffered_events,
            last_event_id: 1,
        };
        let serialized = serde_json::to_vec(&response).unwrap();
        let deserialized: WorkerKvQueryResponse = serde_json::from_slice(&serialized).unwrap();

        let (events, last_event_id) = match deserialized {
            WorkerKvQueryResponse::Events {
                events,
                last_event_id,
            } => (events, last_event_id),
            _ => panic!("Expected Events variant"),
        };
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].worker_id, worker_id);
        assert_eq!(last_event_id, 1);
    }

    #[tokio::test]
    async fn test_local_indexer_does_not_buffer_failed_send() {
        let local_indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            5,
        );

        let test_event = RouterEvent::new(
            7,
            KvCacheEvent {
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
            },
        );

        let event_tx = local_indexer.event_sender();
        local_indexer.shutdown();
        event_tx.closed().await;

        let result = local_indexer.apply_event_with_buffer(test_event).await;
        assert!(matches!(result, Err(KvRouterError::IndexerOffline)));
        assert_eq!(local_indexer.buffer_len(), 0);

        match local_indexer.get_events_in_id_range(None, None).await {
            WorkerKvQueryResponse::TreeDumpFailed {
                last_event_id,
                message,
            } => {
                assert_eq!(last_event_id, 0);
                assert_eq!(message, "Indexer is offline");
            }
            other => panic!("Expected TreeDumpFailed, got: {other:?}"),
        }
    }

    /// The session table on synthetic instants: `ms(n)` is `n` milliseconds after a fixed start.
    fn session_table(
        capacity: usize,
    ) -> (
        crate::local::WorkerSessionTable,
        impl Fn(u64) -> std::time::Instant,
    ) {
        let start = std::time::Instant::now();
        (
            crate::local::WorkerSessionTable::with_capacity(capacity.try_into().unwrap()),
            move |millis| start + Duration::from_millis(millis),
        )
    }

    fn snapshot_rows(
        table: &crate::local::WorkerSessionTable,
        max_idle: Option<Duration>,
        at: std::time::Instant,
    ) -> (Vec<crate::local::WorkerSessionRow>, usize) {
        let mut rows = Vec::new();
        let read = table.snapshot(max_idle, at, &mut rows);
        (rows, read)
    }

    fn snapshot_ids(
        table: &crate::local::WorkerSessionTable,
        max_idle: Option<Duration>,
        at: std::time::Instant,
    ) -> Vec<String> {
        let mut ids: Vec<String> = snapshot_rows(table, max_idle, at)
            .0
            .into_iter()
            .map(|row| row.session_id.to_string())
            .collect();
        ids.sort();
        ids
    }

    #[test]
    fn worker_session_idle_time_starts_when_its_last_request_ends() {
        let (mut table, ms) = session_table(8);
        let idle = |table: &crate::local::WorkerSessionTable, at| {
            let (rows, _) = snapshot_rows(table, None, at);
            assert_eq!(rows.len(), 1);
            rows[0].idle
        };

        let generation = table.begin("s", Some(0), 10, 1, ms(0)).generation;
        table.begin("s", Some(0), 10, 1, ms(0));
        assert_eq!(idle(&table, ms(30)), Duration::ZERO);
        table.end("s", generation, ms(30));
        assert_eq!(idle(&table, ms(35)), Duration::ZERO);
        table.end("s", generation, ms(40));
        assert_eq!(idle(&table, ms(70)), Duration::from_millis(30));

        // Older stamp keeps the newer binding and still counts as activity.
        table.begin("s", Some(3), 5, 1, ms(80));
        let row = snapshot_rows(&table, None, ms(85)).0.remove(0);
        assert_eq!(
            (row.sequence, row.dp_rank, row.idle),
            (10, Some(0), Duration::ZERO)
        );
        table.end("s", generation, ms(90));
        assert_eq!(idle(&table, ms(95)), Duration::from_millis(5));
    }

    #[test]
    fn worker_session_table_evicts_lru_and_ignores_stale_generation_end() {
        let (mut table, ms) = session_table(2);
        let first_s = table.begin("s", Some(0), 1, 1, ms(0));
        assert!(first_s.evicted.is_none());
        let a = table.begin("a", Some(0), 1, 1, ms(1));
        table.end("a", a.generation, ms(1));
        // Evicts the LRU entry (`s`, even while in flight) and returns its id for post-lock drop.
        let b = table.begin("b", Some(0), 1, 1, ms(2));
        assert_eq!(b.evicted.as_deref(), Some("s"));
        table.end("b", b.generation, ms(2));
        assert_eq!(snapshot_ids(&table, None, ms(3)), ["a", "b"]);

        // Re-inserting `s` bumps `a` (LRU) and assigns a new generation so ending the old
        // request does not decrement the new entry's in-flight count.
        let second_s = table.begin("s", Some(0), 2, 1, ms(4));
        assert_eq!(second_s.evicted.as_deref(), Some("a"));
        assert_ne!(first_s.generation, second_s.generation);
        table.end("s", first_s.generation, ms(10));
        let idle_of_s = |table: &crate::local::WorkerSessionTable, at| {
            snapshot_rows(table, None, at)
                .0
                .into_iter()
                .find(|row| &*row.session_id == "s")
                .map(|row| row.idle)
        };
        assert_eq!(idle_of_s(&table, ms(50)), Some(Duration::ZERO));
        table.end("s", second_s.generation, ms(60));
        assert_eq!(idle_of_s(&table, ms(100)), Some(Duration::from_millis(40)));
    }

    #[test]
    fn worker_session_snapshot_filters_and_stops_early() {
        let limit = Some(Duration::from_secs(10));
        let finished = |table: &mut crate::local::WorkerSessionTable, session: &str, at| {
            let generation = table.begin(session, Some(0), 1, 1, at).generation;
            table.end(session, generation, at);
        };

        // Exact idle boundary (`>=` excluded, `<` included) and in-flight never expired.
        let (mut table, ms) = session_table(8);
        finished(&mut table, "idle", ms(0));
        table.begin("busy", Some(0), 2, 1, ms(0));
        assert_eq!(snapshot_ids(&table, None, ms(20)), ["busy", "idle"]);
        assert_eq!(
            snapshot_ids(&table, Some(Duration::from_millis(20)), ms(20)),
            ["busy"]
        );
        assert_eq!(
            snapshot_ids(&table, Some(Duration::from_millis(21)), ms(20)),
            ["busy", "idle"]
        );

        // Early-stop scans past expired entries while an older in-flight session remains,
        // then stops at the first expired entry once all in-flight sessions are seen.
        let (mut table, ms) = session_table(64);
        let long = table.begin("long", Some(0), 1, 1, ms(0)).generation;
        for i in 0..20 {
            finished(&mut table, &format!("expired-{i}"), ms(i));
        }
        finished(&mut table, "live", ms(100_000));
        table.begin("busy", Some(0), 1, 1, ms(100_001));
        let (rows, read) = snapshot_rows(&table, limit, ms(105_000));
        assert_eq!(rows.len(), 3);
        assert_eq!(read, table.len());

        table.end("long", long, ms(105_000));
        assert_eq!(
            snapshot_ids(&table, limit, ms(106_000)),
            ["busy", "live", "long"]
        );
        assert_eq!(snapshot_rows(&table, limit, ms(106_000)).1, 4);
        assert_eq!(snapshot_rows(&table, None, ms(106_000)).1, table.len());

        // An evicted in-flight session is no longer waited for by snapshot early-stop.
        let (mut table, ms) = session_table(2);
        table.begin("evicted", Some(0), 1, 1, ms(0));
        finished(&mut table, "a", ms(1));
        finished(&mut table, "b", ms(1));
        let (rows, read) = snapshot_rows(&table, limit, ms(60_000));
        assert!(rows.is_empty());
        assert_eq!(read, 1);

        // Clock slack: an out-of-order timestamp within SNAPSHOT_ORDER_SLACK does not hide a
        // live session behind an expired one.
        let (mut table, ms) = session_table(8);
        let a = table.begin("a", Some(0), 1, 1, ms(0)).generation;
        let b = table.begin("b", Some(0), 1, 1, ms(0)).generation;
        table.end("b", b, ms(1_000));
        table.end("a", a, ms(400));
        assert_eq!(snapshot_ids(&table, limit, ms(10_500)), ["b"]);
    }

    #[test]
    fn session_snapshot_query_does_not_decode_on_a_reader_without_the_kind() {
        #[derive(serde::Deserialize, Default, Debug)]
        #[serde(rename_all = "snake_case")]
        enum LegacyKind {
            #[default]
            Recovery,
            StateAgentRecovery,
            Status,
        }
        #[derive(serde::Deserialize, Debug)]
        #[allow(dead_code)]
        struct LegacyWorkerKvQueryRequest {
            worker_id: WorkerId,
            dp_rank: DpRank,
            start_event_id: Option<u64>,
            end_event_id: Option<u64>,
            #[serde(default)]
            supports_tree_dump_failed: bool,
            #[serde(default)]
            kind: LegacyKind,
        }

        let request = WorkerKvQueryRequest {
            worker_id: 7,
            dp_rank: 0,
            start_event_id: None,
            end_event_id: None,
            supports_tree_dump_failed: true,
            kind: WorkerKvQueryKind::SessionSnapshot {
                max_idle_ms: Some(60_000),
            },
        };
        let msgpack = rmp_serde::to_vec_named(&request).unwrap();
        let json = serde_json::to_vec(&request).unwrap();
        assert!(rmp_serde::from_slice::<LegacyWorkerKvQueryRequest>(&msgpack).is_err());
        assert!(serde_json::from_slice::<LegacyWorkerKvQueryRequest>(&json).is_err());

        for decoded in [
            rmp_serde::from_slice::<WorkerKvQueryRequest>(&msgpack).unwrap(),
            serde_json::from_slice::<WorkerKvQueryRequest>(&json).unwrap(),
        ] {
            assert!(matches!(
                decoded.kind,
                WorkerKvQueryKind::SessionSnapshot {
                    max_idle_ms: Some(60_000)
                }
            ));
        }
        let unlimited: WorkerKvQueryKind =
            serde_json::from_str(r#"{"session_snapshot":{}}"#).unwrap();
        assert!(matches!(
            unlimited,
            WorkerKvQueryKind::SessionSnapshot { max_idle_ms: None }
        ));
    }

    #[test]
    fn legacy_named_messagepack_query_defaults_explicit_dump_failure_capability_off() {
        #[derive(serde::Serialize)]
        struct LegacyWorkerKvQueryRequest {
            worker_id: WorkerId,
            dp_rank: DpRank,
            start_event_id: Option<u64>,
            end_event_id: Option<u64>,
        }

        let encoded = rmp_serde::to_vec_named(&LegacyWorkerKvQueryRequest {
            worker_id: 7,
            dp_rank: 3,
            start_event_id: None,
            end_event_id: Some(9),
        })
        .unwrap();
        let decoded: WorkerKvQueryRequest = rmp_serde::from_slice(&encoded).unwrap();

        assert_eq!(decoded.worker_id, 7);
        assert_eq!(decoded.dp_rank, 3);
        assert_eq!(decoded.end_event_id, Some(9));
        assert!(!decoded.supports_tree_dump_failed);
    }

    #[tokio::test]
    async fn test_local_indexer_remove_worker_dp_rank_only_clears_target_rank() {
        let local_indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            5,
        );

        local_indexer
            .apply_event_with_buffer(make_store_event_with_dp_rank(7, &[101], 0))
            .await
            .unwrap();
        local_indexer
            .apply_event_with_buffer(make_store_event_with_dp_rank(7, &[202], 1))
            .await
            .unwrap();
        local_indexer.flush().await;

        local_indexer.remove_worker_dp_rank(7, 0).await;
        local_indexer.flush().await;

        let events = local_indexer.dump_events().await.unwrap();
        let mut rank0 = events
            .iter()
            .filter(|event| event.worker_id == 7 && event.event.dp_rank == 0)
            .collect::<Vec<_>>();
        let mut rank1 = events
            .iter()
            .filter(|event| event.worker_id == 7 && event.event.dp_rank == 1)
            .collect::<Vec<_>>();
        rank0.sort_by_key(|event| event.event.event_id);
        rank1.sort_by_key(|event| event.event.event_id);

        assert!(rank0.is_empty());
        assert_eq!(rank1.len(), 1);
        assert!(matches!(
            &rank1[0].event.data,
            KvCacheEventData::Stored(data)
                if data.blocks.first().map(|block| block.block_hash.0) == Some(202)
        ));
    }

    #[tokio::test]
    async fn test_local_indexer_coalesces_concurrent_tree_dumps() {
        let indexer = Arc::new(LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            5,
        ));
        indexer.set_dump_build_delay(Some(Duration::from_millis(50)));

        let first = {
            let indexer = indexer.clone();
            tokio::spawn(async move { indexer.get_events_in_id_range(None, None).await })
        };
        tokio::time::sleep(Duration::from_millis(10)).await;
        let second = {
            let indexer = indexer.clone();
            tokio::spawn(async move { indexer.get_events_in_id_range(None, None).await })
        };

        let first = first.await.unwrap();
        let second = second.await.unwrap();

        assert!(matches!(first, WorkerKvQueryResponse::TreeDump { .. }));
        assert!(matches!(second, WorkerKvQueryResponse::TreeDump { .. }));
        assert_eq!(indexer.dump_build_count(), 1);
    }

    fn tree_dump_parts(response: WorkerKvQueryResponse) -> (Vec<RouterEvent>, u64) {
        match response {
            WorkerKvQueryResponse::TreeDump {
                events,
                last_event_id,
                ..
            } => (events, last_event_id),
            other => panic!("Expected TreeDump, got: {other:?}"),
        }
    }

    async fn wait_for_dump_build(indexer: &LocalKvIndexer, count: usize) {
        while indexer.dump_build_count() < count {
            tokio::task::yield_now().await;
        }
    }

    #[tokio::test(start_paused = true)]
    async fn test_local_indexer_coalesced_waiter_covers_events_seen_before_waiting() {
        let indexer = Arc::new(LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            16,
        ));
        indexer
            .apply_event_with_buffer(make_local_store_event(1, 101))
            .await
            .unwrap();
        indexer.flush().await;
        indexer.set_dump_build_delay(Some(Duration::from_millis(50)));

        let builder = {
            let indexer = indexer.clone();
            tokio::spawn(async move { indexer.get_events_in_id_range(None, None).await })
        };
        wait_for_dump_build(&indexer, 1).await;

        // The waiter observes these before joining the build based at event 1, so its
        // response must extend through them rather than reuse the builder's response.
        for (event_id, block_hash) in [(2, 202), (3, 303)] {
            indexer
                .apply_event_with_buffer(make_local_store_event(event_id, block_hash))
                .await
                .unwrap();
        }
        let waiter = {
            let indexer = indexer.clone();
            tokio::spawn(async move { indexer.get_events_in_id_range(None, None).await })
        };

        let (builder_events, builder_last_event_id) = tree_dump_parts(builder.await.unwrap());
        let (waiter_events, waiter_last_event_id) = tree_dump_parts(waiter.await.unwrap());

        assert_eq!(indexer.dump_build_count(), 1);
        assert_eq!(builder_last_event_id, 1);
        assert_eq!(waiter_last_event_id, 3);
        assert_eq!(waiter_events.len(), builder_events.len() + 2);
        assert_eq!(&waiter_events[..builder_events.len()], &builder_events[..]);
        assert_eq!(
            waiter_events[builder_events.len()..]
                .iter()
                .map(|event| event.event.event_id)
                .collect::<Vec<_>>(),
            vec![2, 3]
        );
    }

    // Real time: the clear waits on the indexer's OS thread, during which a paused clock
    // would auto-advance past the build delay and let the build finish before the clear.
    #[tokio::test]
    async fn test_local_indexer_invalidated_build_serves_requester_without_caching() {
        let indexer = Arc::new(LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            16,
        ));
        indexer
            .apply_event_with_buffer(make_local_store_event(1, 101))
            .await
            .unwrap();
        indexer.flush().await;
        indexer.set_dump_build_delay(Some(Duration::from_millis(200)));

        let builder = {
            let indexer = indexer.clone();
            tokio::spawn(async move { indexer.get_events_in_id_range(None, None).await })
        };
        wait_for_dump_build(&indexer, 1).await;
        indexer
            .apply_event_with_buffer(make_local_clear_event(2))
            .await
            .unwrap();

        // The dump is still a valid recovery point at its base; the clear replays after it.
        let (_, last_event_id) = tree_dump_parts(builder.await.unwrap());
        assert_eq!(last_event_id, 1);
        assert_eq!(indexer.dump_build_count(), 1);
        assert!(!indexer.has_cached_recovery_snapshot());

        indexer.set_dump_build_delay(None);
        let (_, last_event_id) = tree_dump_parts(indexer.get_events_in_id_range(None, None).await);
        assert_eq!(last_event_id, 2);
        assert_eq!(indexer.dump_build_count(), 2);
    }

    #[tokio::test]
    async fn test_local_indexer_frees_expired_snapshot_without_query() {
        // Buffer of 4 gives an append budget of 2 events past the snapshot base.
        let indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            4,
        );
        indexer
            .apply_event_with_buffer(make_local_store_event(1, 101))
            .await
            .unwrap();
        indexer.flush().await;
        let _ = indexer.get_events_in_id_range(None, None).await;

        for event_id in 2..=3 {
            indexer
                .apply_event_with_buffer(make_local_store_event(event_id, event_id * 101))
                .await
                .unwrap();
            assert!(indexer.has_cached_recovery_snapshot());
        }
        indexer
            .apply_event_with_buffer(make_local_store_event(4, 404))
            .await
            .unwrap();
        assert!(!indexer.has_cached_recovery_snapshot());
    }

    #[tokio::test(start_paused = true)]
    async fn test_local_indexer_reuses_cached_tree_dump_without_time_expiry() {
        let indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            5,
        );
        indexer
            .apply_event_with_buffer(make_local_store_event(1, 101))
            .await
            .unwrap();
        indexer.flush().await;

        let first = indexer.get_events_in_id_range(None, None).await;
        time::advance(Duration::from_secs(60)).await;
        let second = indexer.get_events_in_id_range(None, None).await;

        assert!(matches!(first, WorkerKvQueryResponse::TreeDump { .. }));
        assert!(matches!(second, WorkerKvQueryResponse::TreeDump { .. }));
        assert_eq!(indexer.dump_build_count(), 1);
    }

    #[tokio::test]
    async fn test_local_indexer_rebuilds_when_cumulative_append_budget_exceeded() {
        let indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            5,
        );
        indexer
            .apply_event_with_buffer(make_local_store_event(1, 101))
            .await
            .unwrap();
        indexer.flush().await;

        let _ = indexer.get_events_in_id_range(None, None).await;
        assert_eq!(indexer.dump_build_count(), 1);

        indexer
            .apply_event_with_buffer(make_local_store_event(2, 202))
            .await
            .unwrap();
        let _ = indexer.get_events_in_id_range(None, None).await;
        assert_eq!(indexer.dump_build_count(), 1);

        indexer
            .apply_event_with_buffer(make_local_store_event(3, 303))
            .await
            .unwrap();
        let _ = indexer.get_events_in_id_range(None, None).await;
        assert_eq!(indexer.dump_build_count(), 1);

        indexer
            .apply_event_with_buffer(make_local_store_event(4, 404))
            .await
            .unwrap();
        let _ = indexer.get_events_in_id_range(None, None).await;
        assert_eq!(indexer.dump_build_count(), 2);
    }

    #[tokio::test]
    async fn test_local_indexer_appends_safe_tail_to_cached_dump() {
        let indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            5,
        );
        indexer
            .apply_event_with_buffer(make_local_store_event(1, 101))
            .await
            .unwrap();
        indexer.flush().await;

        let first = indexer.get_events_in_id_range(None, None).await;
        assert!(matches!(first, WorkerKvQueryResponse::TreeDump { .. }));
        assert_eq!(indexer.dump_build_count(), 1);

        indexer
            .apply_event_with_buffer(make_local_remove_event(2, &[101]))
            .await
            .unwrap();

        match indexer.get_events_in_id_range(None, None).await {
            WorkerKvQueryResponse::TreeDump {
                events,
                last_event_id,
                ..
            } => {
                assert_eq!(last_event_id, 2);
                assert!(events.iter().any(|event| event.event.event_id == 2));
                assert!(
                    events
                        .iter()
                        .any(|event| matches!(event.event.data, KvCacheEventData::Removed(_)))
                );
            }
            other => panic!("Expected TreeDump, got: {other:?}"),
        }
        assert_eq!(indexer.dump_build_count(), 1);
    }

    #[tokio::test]
    async fn test_local_indexer_invalidates_cache_on_clear() {
        let indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            5,
        );
        indexer
            .apply_event_with_buffer(make_local_store_event(1, 101))
            .await
            .unwrap();
        indexer.flush().await;

        let _ = indexer.get_events_in_id_range(None, None).await;
        assert_eq!(indexer.dump_build_count(), 1);

        indexer
            .apply_event_with_buffer(make_local_clear_event(2))
            .await
            .unwrap();

        let _ = indexer.get_events_in_id_range(None, None).await;
        assert_eq!(indexer.dump_build_count(), 2);
    }

    #[tokio::test]
    async fn test_local_indexer_invalidates_cache_on_event_gap() {
        let indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            5,
        );
        indexer
            .apply_event_with_buffer(make_local_store_event(1, 101))
            .await
            .unwrap();
        indexer.flush().await;

        let _ = indexer.get_events_in_id_range(None, None).await;
        assert_eq!(indexer.dump_build_count(), 1);

        indexer
            .apply_event_with_buffer(make_local_store_event(3, 303))
            .await
            .unwrap();

        let _ = indexer.get_events_in_id_range(None, None).await;
        assert_eq!(indexer.dump_build_count(), 2);
    }

    #[tokio::test]
    async fn test_local_indexer_invalidates_cache_on_missing_tail_coverage() {
        let indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            1,
        );
        indexer
            .apply_event_with_buffer(make_local_store_event(1, 101))
            .await
            .unwrap();
        indexer.flush().await;

        let _ = indexer.get_events_in_id_range(None, None).await;
        assert_eq!(indexer.dump_build_count(), 1);

        indexer
            .apply_event_with_buffer(make_local_store_event(2, 202))
            .await
            .unwrap();
        indexer
            .apply_event_with_buffer(make_local_store_event(3, 303))
            .await
            .unwrap();

        let _ = indexer.get_events_in_id_range(None, None).await;
        assert_eq!(indexer.dump_build_count(), 2);
    }

    #[tokio::test]
    async fn test_local_indexer_failed_dump_is_not_cached() {
        let indexer = LocalKvIndexer::new(
            CancellationToken::new(),
            4,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            5,
        );

        let dump_tx = indexer.snapshot_event_sender();
        indexer.shutdown();
        dump_tx.closed().await;

        let first = indexer.get_events_in_id_range(None, None).await;
        let second = indexer.get_events_in_id_range(None, None).await;

        assert_eq!(indexer.dump_build_count(), 2);
        assert!(matches!(
            first,
            WorkerKvQueryResponse::TreeDumpFailed {
                last_event_id: 0,
                ..
            }
        ));
        assert!(matches!(
            second,
            WorkerKvQueryResponse::TreeDumpFailed {
                last_event_id: 0,
                ..
            }
        ));
    }
}
