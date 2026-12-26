// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Duration;

use dynamo_kv_events::event::KvCacheEventData;
use dynamo_kv_events::zmq_wire::{
    EventDedupFilter, EventDedupPolicy, ZmqEventNormalizer, decode_event_batch,
};
use dynamo_kv_indexer::host::{Indexer, SessionPrefixIndexer, SessionUpdateSender};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use serde_json::json;

use super::batching::BatchingState;

#[tokio::test]
async fn canonical_session_stores_survive_dedup_and_final_eviction() {
    for threads in [1, 2] {
        for policy in [EventDedupPolicy::SetLike, EventDedupPolicy::RefCounted] {
            let sessions = Arc::new(SessionPrefixIndexer::new());
            let mut indexer = dynamo_kv_indexer::create_indexer(4, threads);
            match &mut indexer {
                Indexer::Single {
                    primary,
                    lower_tier,
                    session_updates,
                    ..
                } => {
                    *session_updates = Some(SessionUpdateSender::for_legacy(
                        sessions.clone(),
                        primary.clone(),
                        lower_tier.clone(),
                    ));
                }
                Indexer::Concurrent {
                    primary,
                    lower_tier,
                    session_updates,
                    ..
                } => {
                    *session_updates = Some(SessionUpdateSender::for_concurrent(
                        sessions.clone(),
                        primary.clone(),
                        lower_tier.clone(),
                    ));
                }
                Indexer::Rattle {
                    primary,
                    lower_tier,
                    session_updates,
                    ..
                } => {
                    *session_updates = Some(SessionUpdateSender::for_rattle(
                        sessions.clone(),
                        primary.clone(),
                        lower_tier.clone(),
                    ));
                }
                _ => unreachable!(),
            }
            let worker = WorkerWithDpRank::new(7, 0);
            let mut normalizer = ZmqEventNormalizer::new(4)
                .with_engine_owned_mm_identity(true)
                .with_mm_request_cache_scope(true);
            let mut batching = BatchingState::new(64, policy);
            let mut dedup = EventDedupFilter::new();
            let mut expected = Vec::new();
            for (session, ids) in [
                (Some("a"), vec![101, 102]),
                (Some("b"), vec![101, 102]),
                (Some("c"), vec![201, 202]),
                (Some("d"), vec![201, 202, 203]),
                (None, vec![101, 102]),
                (None, vec![201, 202, 203]),
            ] {
                let wire = if let Some(session) = session {
                    json!({
                        "type": "BlockStored", "block_hashes": ids,
                        "parent_block_hash": null, "block_size": 4,
                        "token_ids": (1..=ids.len() as u32 * 4).collect::<Vec<_>>(),
                        "session_id": session,
                        "cache_salt": "tenant-a",
                        "request_cache_salt": "tenant-a",
                    })
                } else {
                    json!({"type": "BlockRemoved", "block_hashes": ids})
                };
                let bytes = rmp_serde::to_vec_named(&(0.0, vec![wire], None::<i32>)).unwrap();
                let raw = decode_event_batch(&bytes).unwrap().events.remove(0);
                let event = normalizer.normalize(raw, 1, worker).unwrap();
                let mut published = Vec::new();
                batching
                    .push(event, &None, worker.worker_id, &mut dedup, &mut published)
                    .await;
                batching
                    .flush(&None, worker.worker_id, &mut dedup, &mut published)
                    .await;
                for event in published {
                    if let Some(session) = session {
                        let KvCacheEventData::Stored(store) = &event.event.data else {
                            panic!("session {session} lost its store");
                        };
                        assert_eq!(store.blocks.len(), ids.len());
                        let lineage = store
                            .blocks
                            .iter()
                            .map(|block| block.block_hash)
                            .collect::<Vec<_>>();
                        expected.push((session, lineage));
                    }
                    indexer.try_apply_event(event).await.unwrap();
                }
                let dump = indexer.dump_events().await.unwrap();
                let final_removal = session.is_none() && ids[0] == 201;
                if final_removal {
                    assert!(dump.is_empty(), "outer dedup retained a canonical block");
                } else {
                    assert!(!dump.is_empty());
                }
                tokio::time::timeout(Duration::from_secs(1), async {
                    loop {
                        if expected.iter().all(|(session, lineage)| {
                            sessions
                                .get_session_block_lineage(session, worker, None)
                                .is_ok_and(|actual| {
                                    if final_removal {
                                        actual.is_empty()
                                    } else {
                                        actual == vec![lineage.clone()]
                                    }
                                })
                        }) {
                            break;
                        }
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect("session lineage must follow published stores and removals");
            }
            assert_eq!(expected.len(), 4);
        }
    }
}
