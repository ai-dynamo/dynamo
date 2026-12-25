// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::test_util::{flush, store_event};
use super::*;
use crate::KvIndexerInterface;
use crate::prelude::{
    KvCacheEvent, LocalBlockHash, ResidencyDomain, StorageTier, WorkerWithDpRank,
};
#[cfg(feature = "export")]
use crate::{METRIC_EVENT_CLEARED, METRIC_STATUS_OK};

/// Recovery replaces a rank by resetting it and admitting the source's dump
/// (`replace_rank`). Recurrent presence has to come back with it, or a
/// restarted router scores hybrid workers as dense.
#[tokio::test]
async fn recurrent_presence_survives_dump_and_rank_replacement() {
    use crate::prelude::{
        ExternalSequenceBlockHash, KvCacheGroupKind, KvCacheGroupTag, KvCacheStoreData,
        KvCacheStoredBlockData,
    };

    let worker = WorkerWithDpRank::new(9, 0);
    let tagged = |event_id: u64, hashes: &[u64]| {
        RouterEvent::with_storage_tier(
            worker.worker_id,
            KvCacheEvent {
                event_id,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: None,
                    start_position: None,
                    blocks: hashes
                        .iter()
                        .map(|&hash| KvCacheStoredBlockData {
                            block_hash: ExternalSequenceBlockHash(hash),
                            tokens_hash: LocalBlockHash(0),
                            mm_extra_info: None,
                        })
                        .collect(),
                }),
                dp_rank: worker.dp_rank,
            },
            StorageTier::Device,
        )
        .with_kv_cache_group(KvCacheGroupTag {
            kind: KvCacheGroupKind::RecurrentCheckpoint,
        })
    };
    let has_checkpoint = |indexer: &Indexer, hash: u64| {
        let Indexer::Single { lower_tier, .. } = indexer else {
            panic!("single indexer");
        };
        let mut held = false;
        lower_tier.group_residency().device_records().visit(
            ExternalSequenceBlockHash(hash),
            u64::MAX,
            |workers| held = workers.contains(&worker),
        );
        held
    };

    // A tagged event is queued on the worker's checkpoint lane; the dump
    // waits for the lanes, so it needs no flush before it.
    let source = create_indexer(4, 1);
    source.try_apply_event(tagged(1, &[77])).await.unwrap();
    let dump = source.dump_events().await.unwrap();
    assert!(has_checkpoint(&source, 77));
    assert!(!has_checkpoint(&source, 88));

    let target = create_indexer(4, 1);
    target.try_apply_event(tagged(1, &[99])).await.unwrap();
    flush(&target).await;
    assert!(has_checkpoint(&target, 99));

    // The reset returns once the lane has cleared the rank, and the
    // dump is queued behind it.
    target
        .reset_worker_dp_rank_and_wait(worker.worker_id, worker.dp_rank)
        .await
        .unwrap();
    assert!(!has_checkpoint(&target, 99));
    // The replay returns with the dump's checkpoints applied: no flush.
    target.replay_dump(dump).await.unwrap();
    assert!(has_checkpoint(&target, 77));
    assert!(!has_checkpoint(&target, 88));
    assert!(!has_checkpoint(&target, 99));
}

#[rstest::rstest]
#[tokio::test]
async fn retired_rank_does_not_leave_a_recurrent_layout_in_peer_dumps(
    #[values(1, 2)] threads: usize,
) {
    let index = create_indexer(4, threads);
    let rank = WorkerWithDpRank::new(7, 0);
    let sibling = WorkerWithDpRank::new(7, 1);
    index.declare_recurrent_layout(rank);
    index.declare_recurrent_layout(sibling);
    let has_layout = |events: &[RouterEvent], worker: WorkerWithDpRank| {
        events.iter().any(|event| {
            event.kv_cache_group.is_some()
                && event.worker_id == worker.worker_id
                && event.event.dp_rank == worker.dp_rank
        })
    };
    index.reset_worker_dp_rank_and_wait(7, 0).await.unwrap();
    assert!(has_layout(&index.dump_events().await.unwrap(), rank));

    index.remove_worker_dp_rank_and_wait(7, 0).await.unwrap();
    // The replacement only publishes attention blocks.
    index
        .try_apply_event(store_event(7, 0, 1, &[], &[77], StorageTier::Device))
        .await
        .unwrap();
    let dump = index.dump_events().await.unwrap();
    assert!(!has_layout(&dump, rank));
    assert!(has_layout(&dump, sibling));
    assert!(dump.iter().any(|event| event.worker_id == 7
        && event.event.dp_rank == 0
        && event.kv_cache_group.is_none()));
}

/// A tagged event whose residency domain does not resolve is counted as
/// unsupported: on the recovery ingest path, where the checkpoint lanes
/// do not take it first and drop it uncounted, in a replayed dump, and
/// by a worker's own index. Every indexer of the process counts into one
/// total, so the cases run here one after the other: none can pass on
/// another's count.
#[tokio::test]
async fn a_tagged_event_with_an_unresolved_domain_is_counted() {
    use crate::prelude::{
        KvCacheGroupKind, KvCacheGroupTag, KvCacheStoreData, WireResidencyDomain,
    };

    let indexer = create_indexer(4, 1);
    let mut tagged = RouterEvent::with_storage_tier(
        9,
        KvCacheEvent {
            event_id: 1,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: Vec::new(),
            }),
            dp_rank: 0,
        },
        StorageTier::Device,
    )
    .with_kv_cache_group(KvCacheGroupTag {
        kind: KvCacheGroupKind::RecurrentCheckpoint,
    });
    tagged.residency_domain = WireResidencyDomain::Unknown("future_domain+kv_cache_group".into());

    // Other tests may count into the same total, so only its rise is
    // checked, once per case.
    let before = crate::metrics::ignored_residency_events();
    indexer.try_apply_event(tagged.clone()).await.unwrap();
    let after_router = crate::metrics::ignored_residency_events();
    assert!(after_router > before);
    // A replay queues the tagged events of a dump itself.
    indexer.replay_dump(vec![tagged.clone()]).await.unwrap();
    let after_replay = crate::metrics::ignored_residency_events();
    assert!(after_replay > after_router);
    flush(&indexer).await;
    if let Indexer::Single { lower_tier, .. } = &indexer {
        assert!(!lower_tier.group_residency().is_active());
    }

    let local = crate::LocalKvIndexer::new(
        CancellationToken::new(),
        4,
        Arc::new(KvIndexerMetrics::new_unregistered()),
        16,
    );
    local.apply_event_with_buffer(tagged).await.unwrap();
    assert!(crate::metrics::ignored_residency_events() > after_replay);
    assert!(local.dump_events().await.unwrap().is_empty());
}

/// Tagged events on the recovery ingest path go to recurrent presence,
/// not into the attention tree, and a rank reset forgets them.
#[tokio::test]
async fn try_apply_event_routes_tagged_events_to_group_residency() {
    use crate::prelude::{
        ExternalSequenceBlockHash, KvCacheGroupKind, KvCacheGroupTag, KvCacheStoreData,
        KvCacheStoredBlockData,
    };

    let indexer = create_indexer(4, 1);
    let worker = WorkerWithDpRank::new(9, 0);
    let tagged = RouterEvent::with_storage_tier(
        worker.worker_id,
        KvCacheEvent {
            event_id: 1,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: vec![KvCacheStoredBlockData {
                    block_hash: ExternalSequenceBlockHash(77),
                    tokens_hash: LocalBlockHash(11),
                    mm_extra_info: None,
                }],
            }),
            dp_rank: worker.dp_rank,
        },
        StorageTier::Device,
    )
    .with_kv_cache_group(KvCacheGroupTag {
        kind: KvCacheGroupKind::RecurrentCheckpoint,
    });
    indexer.try_apply_event(tagged).await.unwrap();
    flush(&indexer).await;
    if let Indexer::Single { lower_tier, .. } = &indexer {
        assert!(lower_tier.group_residency().is_active());
        let mut held = false;
        lower_tier.group_residency().device_records().visit(
            ExternalSequenceBlockHash(77),
            u64::MAX,
            |workers| held = workers.contains(&worker),
        );
        assert!(held);
    }
    // The attention tree never saw the hash.
    let scores = indexer
        .find_matches(vec![LocalBlockHash(11)])
        .await
        .unwrap();
    assert!(scores.scores.is_empty());

    indexer
        .reset_worker_dp_rank_and_wait(worker.worker_id, worker.dp_rank)
        .await
        .unwrap();
    if let Indexer::Single { lower_tier, .. } = &indexer {
        assert!(lower_tier.group_residency().is_active());
        let mut held = false;
        lower_tier.group_residency().device_records().visit(
            ExternalSequenceBlockHash(77),
            u64::MAX,
            |workers| held = workers.contains(&worker),
        );
        assert!(!held);
    }
}

/// A hybrid worker's attention chain matches 3 blocks but its recurrent
/// group only checkpointed block 1: the tiered match and the hint chain
/// must stop at block 1, while a dense worker keeps its full match.
#[tokio::test]
async fn recurrent_group_presence_cuts_tiered_match_and_hint_chain() {
    use crate::LowerTierQueryOptions;
    use crate::kv_hints::KvTransferCandidateSource;
    use crate::prelude::{
        ExternalSequenceBlockHash, KvCacheGroupKind, KvCacheGroupTag, KvCacheStoreData,
        KvCacheStoredBlockData, compute_seq_hash_for_block,
    };

    let indexer = create_indexer(4, 1);
    let hybrid = WorkerWithDpRank::new(7, 0);
    let dense = WorkerWithDpRank::new(8, 0);
    let local = [11_u64, 12, 13];
    for (event_id, worker) in [(1, hybrid), (2, dense)] {
        indexer
            .apply_event_routed(store_event(
                worker.worker_id,
                worker.dp_rank,
                event_id,
                &[],
                &local,
                StorageTier::Device,
            ))
            .await
            .unwrap();
    }
    let chain: Vec<u64> = compute_seq_hash_for_block(
        &local
            .iter()
            .copied()
            .map(LocalBlockHash)
            .collect::<Vec<_>>(),
    );
    let mamba = RouterEvent::with_storage_tier(
        hybrid.worker_id,
        KvCacheEvent {
            event_id: 3,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: vec![KvCacheStoredBlockData {
                    block_hash: ExternalSequenceBlockHash(chain[0]),
                    tokens_hash: LocalBlockHash(local[0]),
                    mm_extra_info: None,
                }],
            }),
            dp_rank: hybrid.dp_rank,
        },
        StorageTier::Device,
    )
    .with_kv_cache_group(KvCacheGroupTag {
        kind: KvCacheGroupKind::RecurrentCheckpoint,
    });
    indexer.apply_event_routed(mamba).await.unwrap();
    flush(&indexer).await;

    let sequence: Vec<LocalBlockHash> = local.iter().copied().map(LocalBlockHash).collect();
    let tiered = indexer
        .find_tiered_matches_with_options(
            sequence.clone(),
            LowerTierQueryOptions {
                retain_kv_transfer_chain: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        tiered.device.overlap_scores.scores.get(&hybrid).copied(),
        Some(1)
    );
    assert_eq!(
        tiered.device.overlap_scores.scores.get(&dense).copied(),
        Some(3)
    );
    assert_eq!(
        tiered.device.last_matched_hashes.get(&hybrid).copied(),
        Some(ExternalSequenceBlockHash(chain[0]))
    );
    let candidates = tiered
        .device
        .kv_transfer_candidates
        .as_ref()
        .expect("chain retained");
    assert_eq!(
        candidates.block_hashes.len(),
        3,
        "dense worker keeps the chain"
    );
    assert!(
        candidates
            .owner_prefix_blocks
            .contains(&(KvTransferCandidateSource::Worker(hybrid), 1))
    );
    assert!(
        candidates
            .owner_prefix_blocks
            .contains(&(KvTransferCandidateSource::Worker(dense), 3))
    );

    // Plain overlap scores (no hint retention requested) are cut too, and
    // the chain is not leaked to callers that did not ask for it.
    let plain = indexer.find_tiered_matches(sequence.clone()).await.unwrap();
    assert_eq!(
        plain.device.overlap_scores.scores.get(&hybrid).copied(),
        Some(1)
    );
    assert!(plain.device.kv_transfer_candidates.is_none());
    let scores = indexer.find_matches(sequence).await.unwrap();
    assert_eq!(scores.scores.get(&hybrid).copied(), Some(1));
    assert_eq!(scores.scores.get(&dense).copied(), Some(3));
}

/// The same cut fed through the ZMQ ingress: `filter_reason` keeps the
/// Mamba store, the tag routes it to the presence table, and the lookup
/// cuts the hybrid worker. Qwen3.5 group order: GDN groups first,
/// attention last.
#[tokio::test]
async fn recurrent_group_presence_cuts_match_fed_through_ingress() {
    use crate::LowerTierQueryOptions;
    use crate::prelude::{BlockHashOptions, compute_block_hash_for_seq};
    use dynamo_kv_events::zmq_wire::{
        BlockHashValue, KvCacheSpecKind, RawKvEvent, ZmqEventNormalizer,
    };

    async fn overlap_and_hint(with_checkpoint: bool) -> (Option<u32>, usize) {
        let block_size = 2u32;
        let tokens: Vec<u32> = (10..16).collect();
        let worker = WorkerWithDpRank::new(3, 0);
        let stored =
            |hashes: Vec<u64>, token_ids: Vec<u32>, group_idx: u32, kind| RawKvEvent::BlockStored {
                block_hashes: hashes.into_iter().map(BlockHashValue::Unsigned).collect(),
                parent_block_hash: None,
                token_ids,
                block_size: block_size as usize,
                medium: None,
                lora_name: None,
                cache_namespace: None,
                request_cache_salt: Default::default(),
                block_mm_infos: None,
                lookahead_tokens: None,
                group_idx: Some(group_idx),
                kv_cache_spec_kind: Some(kind),
                kv_cache_spec_sliding_window: None,
                locality: None,
                ownership: None,
                session_id: None,
                extra_key_folds: None,
            };
        let mut raws = vec![stored(
            vec![11, 12, 13],
            tokens.clone(),
            3,
            KvCacheSpecKind::FullAttention,
        )];
        if with_checkpoint {
            raws.push(stored(
                vec![11],
                tokens[..2].to_vec(),
                0,
                KvCacheSpecKind::Mamba,
            ));
        }
        let indexer = create_indexer(block_size, 1);
        let mut normalizer =
            ZmqEventNormalizer::new(block_size).with_recurrent_groups(Some(vec![0]));
        for (i, raw) in raws.into_iter().enumerate() {
            let raw = normalizer
                .preprocess_with_reason(raw, worker)
                .expect("kept at ingress");
            let event = normalizer
                .normalize_preprocessed(raw, i as u64 + 1, worker)
                .expect("converts")
                .into_router_event()
                .expect("router event");
            indexer.apply_event_routed(event).await.unwrap();
        }
        flush(&indexer).await;
        let sequence = compute_block_hash_for_seq(&tokens, block_size, BlockHashOptions::default());
        let tiered = indexer
            .find_tiered_matches_with_options(
                sequence,
                LowerTierQueryOptions {
                    retain_kv_transfer_chain: true,
                },
            )
            .await
            .unwrap();
        let overlap = tiered.device.overlap_scores.scores.get(&worker).copied();
        let hint = tiered
            .device
            .kv_transfer_candidates
            .as_ref()
            .and_then(|candidates| {
                candidates
                    .owner_prefix_blocks
                    .iter()
                    .filter(|(source, _)| {
                        *source == crate::kv_hints::KvTransferCandidateSource::Worker(worker)
                    })
                    .map(|(_, blocks)| *blocks)
                    .max()
            })
            .unwrap_or(0);
        (overlap, hint)
    }

    assert_eq!(overlap_and_hint(false).await, (Some(3), 3));
    assert_eq!(overlap_and_hint(true).await, (Some(1), 1));
}

/// Dump every tier's events from a populated indexer, replay through a
/// fresh indexer with `apply_event_routed`, and assert the tiered query
/// result is identical. This is the peer-recovery round trip: it would
/// fail if `dump_events` skipped lower-tier events or omitted their tier
/// tags (peer would replay HostPinned events into the device primary).
#[tokio::test]
async fn dump_events_round_trips_through_apply_event_routed() {
    let block_size = 4;
    let worker = WorkerWithDpRank::new(7, 0);
    let source = create_indexer(block_size, 1);

    source
        .apply_event_routed(store_event(
            worker.worker_id,
            worker.dp_rank,
            1,
            &[],
            &[11, 12],
            StorageTier::Device,
        ))
        .await
        .unwrap();
    source
        .apply_event_routed(store_event(
            worker.worker_id,
            worker.dp_rank,
            2,
            &[11, 12],
            &[13],
            StorageTier::HostPinned,
        ))
        .await
        .unwrap();
    source
        .apply_event_routed(store_event(
            worker.worker_id,
            worker.dp_rank,
            3,
            &[11, 12, 13],
            &[14],
            StorageTier::Disk,
        ))
        .await
        .unwrap();

    if let Indexer::Single {
        primary,
        lower_tier,
        ..
    } = &source
    {
        let _ = primary.flush().await;
        for inner in lower_tier.all() {
            let _ = inner.dump_events().await.unwrap();
        }
    }

    let dump = source.dump_events().await.unwrap();

    // Sanity: dump must surface events from every tier we fed in.
    assert!(
        dump.iter()
            .any(|e| matches!(e.storage_tier, StorageTier::Device)),
        "dump must contain Device events"
    );
    assert!(
        dump.iter()
            .any(|e| matches!(e.storage_tier, StorageTier::HostPinned)),
        "dump must contain HostPinned events with tier retagged"
    );
    assert!(
        dump.iter()
            .any(|e| matches!(e.storage_tier, StorageTier::Disk)),
        "dump must contain Disk events with tier retagged"
    );

    let replayed = create_indexer(block_size, 1);
    for event in dump {
        replayed.apply_event_routed(event).await.unwrap();
    }
    if let Indexer::Single {
        primary,
        lower_tier,
        ..
    } = &replayed
    {
        let _ = primary.flush().await;
        for inner in lower_tier.all() {
            let _ = inner.dump_events().await.unwrap();
        }
    }

    let sequence = vec![
        LocalBlockHash(11),
        LocalBlockHash(12),
        LocalBlockHash(13),
        LocalBlockHash(14),
    ];
    let tiered = replayed.find_tiered_matches(sequence).await.unwrap();

    assert_eq!(
        tiered.device.overlap_scores.scores.get(&worker).copied(),
        Some(2),
        "device should match 2 blocks after replay"
    );
    assert_eq!(
        tiered
            .lower_tier
            .get(&StorageTier::HostPinned)
            .and_then(|d| d.hits.get(&worker).copied()),
        Some(1),
        "host-pinned should report 1 additional block after replay"
    );
    assert_eq!(
        tiered
            .lower_tier
            .get(&StorageTier::Disk)
            .and_then(|d| d.hits.get(&worker).copied()),
        Some(1),
        "disk should report 1 additional block after replay"
    );
}

#[tokio::test]
async fn clear_reports_partial_failure_after_attempting_every_tier() {
    let indexer = create_indexer(4, 1);
    let worker = WorkerWithDpRank::new(7, 0);
    let (failed_tier, healthy_tier) = match &indexer {
        Indexer::Single { lower_tier, .. } => (
            lower_tier.get_or_create(StorageTier::HostPinned),
            lower_tier.get_or_create(StorageTier::Disk),
        ),
        Indexer::Concurrent { .. } | Indexer::Remote { .. } | Indexer::None => {
            unreachable!("test creates the single indexer")
        }
    };

    indexer
        .apply_event_routed(store_event(
            worker.worker_id,
            worker.dp_rank,
            1,
            &[],
            &[11],
            StorageTier::Disk,
        ))
        .await
        .unwrap();
    let _ = healthy_tier.dump_events().await.unwrap();
    failed_tier.shutdown();

    let error = indexer
        .apply_event_routed(RouterEvent::with_residency_domain(
            worker.worker_id,
            KvCacheEvent {
                event_id: 2,
                data: KvCacheEventData::Cleared,
                dp_rank: worker.dp_rank,
            },
            StorageTier::Device,
            ResidencyDomain::Worker,
        ))
        .await
        .unwrap_err();

    assert!(matches!(error, KvRouterError::IndexerOffline));
    assert!(healthy_tier.dump_events().await.unwrap().is_empty());
}

fn policy_indexer(num_threads: usize, policy: IndexerPolicy) -> Indexer {
    create_indexer_with_policy(
        4,
        num_threads,
        Arc::new(KvIndexerMetrics::new_unregistered()),
        &policy,
    )
}

#[tokio::test]
async fn event_driven_policy_ignores_routing_decisions() {
    let indexer = policy_indexer(1, IndexerPolicy::event_driven());
    assert!(!indexer.records_routing_decisions());
    assert!(indexer.supports_kv_transfer_chain_retention());
    let worker = WorkerWithDpRank::new(7, 0);
    indexer
        .record_routing_decision_hashes(
            worker,
            RoutingDecisionHashes::from_local_hashes(vec![LocalBlockHash(11)]),
        )
        .await
        .unwrap();
    flush(&indexer).await;
    let tiered = indexer
        .find_tiered_matches(vec![LocalBlockHash(11)])
        .await
        .unwrap();
    assert!(tiered.device.overlap_scores.scores.is_empty());
}

#[tokio::test]
async fn approximate_primary_records_routing_decisions() {
    for num_threads in [1, 2] {
        let indexer = policy_indexer(
            num_threads,
            IndexerPolicy {
                primary: PrimaryRetention::ApproximateTtl(Duration::from_secs(60)),
                side_ttl: None,
            },
        );
        assert!(indexer.records_routing_decisions());
        assert!(!indexer.supports_kv_transfer_chain_retention());
        let worker = WorkerWithDpRank::new(7, 0);
        indexer
            .record_routing_decision_hashes(
                worker,
                RoutingDecisionHashes::from_local_hashes(vec![
                    LocalBlockHash(11),
                    LocalBlockHash(12),
                ]),
            )
            .await
            .unwrap();
        flush(&indexer).await;

        let sequence = vec![LocalBlockHash(11), LocalBlockHash(12), LocalBlockHash(13)];
        let tiered = indexer.find_tiered_matches(sequence.clone()).await.unwrap();
        assert_eq!(
            tiered.device.overlap_scores.scores.get(&worker).copied(),
            Some(2),
            "{num_threads} thread(s): approximate primary should credit the routed prefix"
        );
        let flat = indexer.find_matches(sequence).await.unwrap();
        assert_eq!(flat.scores.get(&worker).copied(), Some(2));
        let counts = indexer.track_resident_blocks().unwrap();
        flush(&indexer).await;
        assert_eq!(
            counts.load().get(worker),
            Some(2),
            "{num_threads} thread(s): routed prefix"
        );

        // The recorded prefix is dumped like any other primary state, so a
        // recovering peer inherits it.
        assert!(!indexer.dump_events().await.unwrap().is_empty());
    }
}

#[tokio::test]
async fn side_indexer_merges_predicted_scores_by_worker_max() {
    for num_threads in [1, 2] {
        let indexer = policy_indexer(
            num_threads,
            IndexerPolicy {
                primary: PrimaryRetention::EventDriven,
                side_ttl: Some(Duration::from_secs(60)),
            },
        );
        assert!(indexer.records_routing_decisions());
        let confirmed = WorkerWithDpRank::new(7, 0);
        let predicted = WorkerWithDpRank::new(8, 0);

        // Engine event: worker 7 confirmed holds [11, 12].
        indexer
            .apply_event_routed(store_event(
                confirmed.worker_id,
                confirmed.dp_rank,
                1,
                &[],
                &[11, 12],
                StorageTier::Device,
            ))
            .await
            .unwrap();
        // Routing decisions: worker 8 was just routed [11, 12, 13]; worker 7
        // was routed [11] (shorter than what the engine confirmed).
        indexer
            .record_routing_decision_hashes(
                predicted,
                RoutingDecisionHashes::from_local_hashes(vec![
                    LocalBlockHash(11),
                    LocalBlockHash(12),
                    LocalBlockHash(13),
                ]),
            )
            .await
            .unwrap();
        indexer
            .record_routing_decision_hashes(
                confirmed,
                RoutingDecisionHashes::from_local_hashes(vec![LocalBlockHash(11)]),
            )
            .await
            .unwrap();
        flush(&indexer).await;

        let sequence = vec![LocalBlockHash(11), LocalBlockHash(12), LocalBlockHash(13)];
        let tiered = indexer.find_tiered_matches(sequence.clone()).await.unwrap();
        let scores = &tiered.device.overlap_scores.scores;
        assert_eq!(
            scores.get(&predicted).copied(),
            Some(3),
            "{num_threads} thread(s)"
        );
        assert_eq!(
            scores.get(&confirmed).copied(),
            Some(2),
            "{num_threads} thread(s): primary wins when it saw the longer prefix"
        );
        // Side scores never seed lower tiers and are never dumped.
        assert!(tiered.lower_tier.values().all(|tier| tier.hits.is_empty()));
        let dumped = indexer.dump_events().await.unwrap();
        assert!(
            dumped
                .iter()
                .all(|event| event.worker_id == confirmed.worker_id)
        );

        indexer.remove_worker(predicted.worker_id).await;
        flush(&indexer).await;
        let tiered = indexer.find_tiered_matches(sequence).await.unwrap();
        assert!(!tiered.device.overlap_scores.scores.contains_key(&predicted));
    }
}

#[tokio::test]
async fn remote_primary_merges_local_side_scores() {
    struct TestRemote(Indexer);

    #[async_trait]
    impl RemotePrimary for TestRemote {
        async fn find_matches_by_tier(
            &self,
            hashes: Vec<LocalBlockHash>,
            _device_only: bool,
        ) -> Result<TieredMatchDetails> {
            Ok(self.0.find_tiered_matches(hashes).await?)
        }

        async fn record_routing_decision(
            &self,
            _worker: WorkerWithDpRank,
            _hashes: RoutingDecisionHashes,
        ) -> Result<()> {
            anyhow::bail!("event-driven remote primary must not receive routing decisions")
        }

        fn use_kv_events(&self) -> bool {
            true
        }
    }

    let served_indexer = create_indexer(4, 1);
    let confirmed = WorkerWithDpRank::new(7, 0);
    served_indexer
        .apply_event_routed(store_event(7, 0, 1, &[], &[11, 12], StorageTier::Device))
        .await
        .unwrap();
    served_indexer
        .apply_event_routed(store_event(
            7,
            0,
            2,
            &[11, 12],
            &[13],
            StorageTier::HostPinned,
        ))
        .await
        .unwrap();
    flush(&served_indexer).await;
    if let Indexer::Single { lower_tier, .. } = &served_indexer {
        for inner in lower_tier.all() {
            let _ = inner.dump_events().await.unwrap();
        }
    }
    let indexer = Indexer::Remote {
        recurrent_layouts: Arc::new(crate::KvCacheGroupResidency::new()),
        primary: Arc::new(TestRemote(served_indexer)),
        approx: Some(SideIndexer::new(
            Duration::from_secs(60),
            4,
            1,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            CancellationToken::new(),
        )),
        primary_records_routing_decisions: false,
    };
    assert!(indexer.records_routing_decisions());
    assert!(!indexer.supports_kv_transfer_chain_retention());

    // Local events are dropped: the remote service owns the primary.
    indexer
        .apply_event_routed(store_event(
            9,
            0,
            1,
            &[],
            &[11, 12, 13],
            StorageTier::Device,
        ))
        .await
        .unwrap();
    assert!(indexer.dump_events().await.unwrap().is_empty());

    // A routing decision lands in the local side indexer only.
    let predicted = WorkerWithDpRank::new(8, 0);
    indexer
        .record_routing_decision_hashes(
            predicted,
            RoutingDecisionHashes::from_local_hashes(vec![LocalBlockHash(11)]),
        )
        .await
        .unwrap();
    flush(&indexer).await;

    let sequence = vec![LocalBlockHash(11), LocalBlockHash(12), LocalBlockHash(13)];
    let tiered = indexer.find_tiered_matches(sequence.clone()).await.unwrap();
    let scores = &tiered.device.overlap_scores.scores;
    assert_eq!(
        scores.get(&confirmed).copied(),
        Some(2),
        "remote device match"
    );
    assert_eq!(scores.get(&predicted).copied(), Some(1), "local side match");
    assert!(!scores.contains_key(&WorkerWithDpRank::new(9, 0)));
    assert_eq!(
        tiered
            .lower_tier
            .get(&StorageTier::HostPinned)
            .and_then(|d| d.hits.get(&confirmed).copied()),
        Some(1),
        "remote lower tiers are carried through"
    );
    let flat = indexer.find_matches(sequence).await.unwrap();
    assert_eq!(flat.scores.get(&confirmed).copied(), Some(2));
    assert_eq!(flat.scores.get(&predicted).copied(), Some(1));
    indexer.declare_recurrent_layout(predicted);
    let capped = indexer
        .find_tiered_matches(vec![
            LocalBlockHash(11),
            LocalBlockHash(12),
            LocalBlockHash(13),
        ])
        .await
        .unwrap();
    assert!(!capped.device.overlap_scores.scores.contains_key(&predicted));
    let direct = indexer
        .find_matches(vec![
            LocalBlockHash(11),
            LocalBlockHash(12),
            LocalBlockHash(13),
        ])
        .await
        .unwrap();
    assert!(!direct.scores.contains_key(&predicted));

    // A rank that left discovery stops being hybrid, so its prediction
    // counts again; no other removal reaches a remote primary's table.
    let layouts = match &indexer {
        Indexer::Remote {
            recurrent_layouts, ..
        } => recurrent_layouts.clone(),
        _ => unreachable!("the indexer under test is remote"),
    };
    indexer.retire_recurrent_layout(WorkerWithDpRank::new(predicted.worker_id, 1));
    assert!(
        layouts.is_active(),
        "another rank's retirement is no change"
    );
    indexer.retire_recurrent_layout(predicted);
    assert!(!layouts.is_active());
    let departed = indexer
        .find_matches(vec![
            LocalBlockHash(11),
            LocalBlockHash(12),
            LocalBlockHash(13),
        ])
        .await
        .unwrap();
    assert_eq!(departed.scores.get(&predicted).copied(), Some(1));

    indexer.declare_recurrent_layout(predicted);
    assert!(layouts.is_active());
    indexer.remove_worker(predicted.worker_id).await;
    assert!(!layouts.is_active());
}

/// A local indexer keeps a departed rank's layout: the rank's reset
/// clears its checkpoints, and only a removal, which the standalone
/// indexer service issues, unlists it.
#[tokio::test]
async fn retiring_a_recurrent_layout_leaves_a_local_indexer_s_table_alone() {
    let indexer = create_indexer(4, 1);
    let worker = WorkerWithDpRank::new(7, 0);
    indexer.declare_recurrent_layout(worker);
    flush(&indexer).await;
    let Indexer::Single { lower_tier, .. } = &indexer else {
        unreachable!("one event thread builds a single indexer");
    };
    assert!(lower_tier.group_residency().is_hybrid(worker));
    indexer.retire_recurrent_layout(worker);
    flush(&indexer).await;
    assert!(lower_tier.group_residency().is_hybrid(worker));
}

/// The lower-tier indexers of a local indexer, which hold its checkpoint
/// lanes.
fn local_lower_tier(indexer: &Indexer) -> &LowerTierIndexers {
    match indexer {
        Indexer::Single { lower_tier, .. } | Indexer::Concurrent { lower_tier, .. } => lower_tier,
        Indexer::Remote { .. } | Indexer::None => unreachable!("a local indexer"),
    }
}

/// A recurrent checkpoint store of `worker` that names `hashes`. With no
/// hash, it is how a publisher announces a hybrid rank.
fn checkpoint_store(worker: WorkerWithDpRank, hashes: &[u64]) -> RouterEvent {
    use crate::prelude::{
        KvCacheGroupKind, KvCacheGroupTag, KvCacheStoreData, KvCacheStoredBlockData,
    };

    let blocks = hashes
        .iter()
        .map(|&hash| KvCacheStoredBlockData {
            block_hash: ExternalSequenceBlockHash(hash),
            tokens_hash: LocalBlockHash(0),
            mm_extra_info: None,
        })
        .collect();
    RouterEvent::with_storage_tier(
        worker.worker_id,
        KvCacheEvent {
            event_id: 1,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks,
            }),
            dp_rank: worker.dp_rank,
        },
        StorageTier::Device,
    )
    .with_kv_cache_group(KvCacheGroupTag {
        kind: KvCacheGroupKind::RecurrentCheckpoint,
    })
}

/// Whether the checkpoint table holds `hash` for `worker` on the device.
fn has_checkpoint(indexer: &Indexer, worker: WorkerWithDpRank, hash: u64) -> bool {
    let table = local_lower_tier(indexer).group_residency();
    let mut held = false;
    table
        .device_records()
        .visit(ExternalSequenceBlockHash(hash), u64::MAX, |workers| {
            held = workers.contains(&worker)
        });
    held
}

/// Waits for the attention primary alone: the checkpoint lanes may be
/// stopped.
async fn flush_attention(indexer: &Indexer) {
    match indexer {
        Indexer::Single { primary, .. } => {
            let _ = primary.flush().await;
        }
        Indexer::Concurrent { primary, .. } => {
            let _ = primary.flush().await;
        }
        Indexer::Remote { .. } | Indexer::None => unreachable!("a local indexer"),
    }
}

/// A removal unlists a hybrid rank after its attention blocks are gone.
/// A lookup reads a rank the table does not list as a dense worker, so a
/// rank that was unlisted first would be credited with the attention
/// prefix it still had.
#[tokio::test]
async fn a_removed_hybrid_rank_stays_listed_until_its_attention_blocks_are_gone() {
    use crate::prelude::ResidencyOwner;
    use crate::testing::make_store_event_with_dp_rank;

    enum Removal {
        Rank,
        Worker,
        AwaitedRank,
    }
    let worker = WorkerWithDpRank::new(1, 0);
    for (threads, method) in [
        (1, Removal::Rank),
        (1, Removal::Worker),
        (1, Removal::AwaitedRank),
        (4, Removal::Rank),
        (4, Removal::Worker),
        (4, Removal::AwaitedRank),
    ] {
        let indexer = create_indexer(16, threads);
        let lower_tier = local_lower_tier(&indexer);
        let counts = indexer.track_resident_blocks().unwrap();
        indexer.declare_recurrent_layout(worker);
        indexer
            .apply_event(make_store_event_with_dp_rank(1, &[1, 2, 3], 0))
            .await;
        flush(&indexer).await;
        assert_eq!(counts.load().get(worker), Some(3));
        assert!(lower_tier.group_residency().is_hybrid(worker));

        // The checkpoint lane is stopped, so the removal cannot unlist
        // the rank yet. The attention blocks go all the same.
        let held = lower_tier
            .checkpoint_lanes()
            .hold(ResidencyOwner::worker(worker));
        let removal = tokio::spawn({
            let indexer = indexer.clone();
            async move {
                match method {
                    Removal::Worker => indexer.remove_worker(worker.worker_id).await,
                    Removal::Rank => {
                        indexer
                            .remove_worker_dp_rank(worker.worker_id, worker.dp_rank)
                            .await;
                    }
                    Removal::AwaitedRank => {
                        indexer
                            .remove_worker_dp_rank_and_wait(worker.worker_id, worker.dp_rank)
                            .await
                            .unwrap();
                    }
                }
            }
        });
        wait_until(|| counts.load().get(worker).is_none()).await;
        assert!(lower_tier.group_residency().is_hybrid(worker));
        assert!(!removal.is_finished());

        drop(held);
        removal.await.unwrap();
        assert!(!lower_tier.group_residency().is_hybrid(worker));
    }
}

/// A single-threaded primary only queues a removal. With a hybrid rank
/// listed, the removal waits until the primary has applied it and
/// unlists the rank after that. A fleet with no hybrid rank has nothing
/// to unlist: its removal is queued and returns.
///
/// The clock is paused, so a sleep or a timeout ends as soon as every
/// task of the test is parked, and takes no time.
#[tokio::test(start_paused = true)]
async fn a_removal_waits_for_a_queue_only_primary_only_when_a_rank_is_hybrid() {
    let worker = WorkerWithDpRank::new(1, 0);
    for hybrid in [true, false] {
        for whole_worker in [false, true] {
            // The primary's thread applies nothing until it is released.
            let (primary, release) = KvIndexer::new_parked(
                CancellationToken::new(),
                16,
                Arc::new(KvIndexerMetrics::new_unregistered()),
                None,
            );
            let indexer = Indexer::Single {
                primary,
                lower_tier: LowerTierIndexers::new(1, 16),
                approx: None,
                primary_records_routing_decisions: false,
                session_updates: None,
            };
            let lower_tier = local_lower_tier(&indexer);
            if hybrid {
                indexer.declare_recurrent_layout(worker);
                lower_tier.checkpoint_lanes().flush().await.unwrap();
            }
            let removal = tokio::spawn({
                let indexer = indexer.clone();
                async move {
                    if whole_worker {
                        indexer.remove_worker(worker.worker_id).await;
                    } else {
                        indexer
                            .remove_worker_dp_rank(worker.worker_id, worker.dp_rank)
                            .await;
                    }
                }
            });

            if hybrid {
                // The removal has queued what it can. The checkpoint
                // lanes are free and have applied what they were
                // handed, and the rank is still listed: the removal
                // waits for the primary.
                tokio::time::sleep(Duration::from_millis(100)).await;
                lower_tier.checkpoint_lanes().flush().await.unwrap();
                assert!(lower_tier.group_residency().is_hybrid(worker));
                assert!(!removal.is_finished(), "{whole_worker}");
                release.send(()).unwrap();
                removal.await.unwrap();
                assert!(!lower_tier.group_residency().is_hybrid(worker));
            } else {
                // Nothing parks this removal: a wait would end the
                // timeout at once.
                let done = tokio::time::timeout(Duration::from_secs(5), removal).await;
                done.unwrap().unwrap();
                drop(release);
            }
        }
    }
}

/// A publisher announces a hybrid rank with a tagged store, then sends
/// its attention stores. The task that delivers them hands over no
/// attention store until the checkpoint lane has listed the rank: a
/// lookup reads an unlisted rank as a dense worker and would credit
/// those blocks in full. Each way an event reaches the indexer waits.
#[tokio::test(start_paused = true)]
async fn a_hybrid_rank_is_listed_before_its_attention_blocks_are_indexed() {
    use crate::prelude::ResidencyOwner;
    use crate::testing::make_store_event_with_dp_rank;

    #[derive(Clone, Copy, Debug)]
    enum Ingest {
        Apply,
        Routed,
        Try,
    }

    async fn deliver(indexer: &Indexer, ingest: Ingest, event: RouterEvent) {
        match ingest {
            Ingest::Apply => indexer.apply_event(event).await,
            Ingest::Routed => indexer.apply_event_routed(event).await.unwrap(),
            Ingest::Try => indexer.try_apply_event(event).await.unwrap(),
        }
    }

    let worker = WorkerWithDpRank::new(1, 0);
    for threads in [1, 4] {
        for ingest in [Ingest::Apply, Ingest::Routed, Ingest::Try] {
            let indexer = create_indexer(16, threads);
            let lower_tier = local_lower_tier(&indexer);
            let counts = indexer.track_resident_blocks().unwrap();
            let held = lower_tier
                .checkpoint_lanes()
                .hold(ResidencyOwner::worker(worker));
            let delivery = tokio::spawn({
                let indexer = indexer.clone();
                async move {
                    // A tagged store that names no checkpoint.
                    let announcement = checkpoint_store(worker, &[]);
                    deliver(&indexer, ingest, announcement).await;
                    let attention = make_store_event_with_dp_rank(1, &[1, 2, 3], 0);
                    deliver(&indexer, ingest, attention).await;
                }
            });

            // The checkpoint lane is stopped. The clock is paused, so
            // the sleep ends once the delivery is parked, with all it
            // could hand over queued. The attention index drains, and
            // holds nothing of the rank: the announcement is still
            // waiting.
            tokio::time::sleep(Duration::from_millis(100)).await;
            flush_attention(&indexer).await;
            assert_eq!(counts.load().get(worker), None, "{threads} {ingest:?}");
            assert!(!lower_tier.group_residency().is_hybrid(worker));
            assert!(!delivery.is_finished());

            drop(held);
            delivery.await.unwrap();
            flush(&indexer).await;
            assert!(lower_tier.group_residency().is_hybrid(worker));
            assert_eq!(counts.load().get(worker), Some(3), "{threads} {ingest:?}");
        }
    }
}

/// Recovery replays a rank's dump and then takes the dump's cursor, so
/// the replay returns with the dump's recurrent checkpoints applied. It
/// applies them first, though the dump lists the attention blocks first:
/// it hands over no attention block until the checkpoint lane has
/// applied them, whether the table lists the rank or not.
#[tokio::test(start_paused = true)]
async fn a_replayed_dump_s_checkpoints_are_applied_when_the_replay_returns() {
    use crate::prelude::ResidencyOwner;
    use crate::testing::make_store_event_with_dp_rank;

    let worker = WorkerWithDpRank::new(1, 0);
    let source = create_indexer(16, 1);
    source
        .apply_event(make_store_event_with_dp_rank(1, &[1, 2, 3], 0))
        .await;
    source.apply_event(checkpoint_store(worker, &[77])).await;
    flush(&source).await;
    let dump = source.dump_events().await.unwrap();

    for (threads, listed) in [(1, true), (1, false), (4, true), (4, false)] {
        let target = create_indexer(16, threads);
        let lower_tier = local_lower_tier(&target);
        let counts = target.track_resident_blocks().unwrap();
        if listed {
            target.declare_recurrent_layout(worker);
            flush(&target).await;
        }
        let held = lower_tier
            .checkpoint_lanes()
            .hold(ResidencyOwner::worker(worker));
        let replay = tokio::spawn({
            let target = target.clone();
            let dump = dump.clone();
            async move { target.replay_dump(dump).await }
        });

        // The checkpoint lane is stopped. The clock is paused, so the
        // sleep ends once the replay is parked.
        tokio::time::sleep(Duration::from_millis(100)).await;
        flush_attention(&target).await;
        assert_eq!(counts.load().get(worker), None, "{threads} {listed}");
        assert!(!replay.is_finished(), "{threads} {listed}");
        assert!(!has_checkpoint(&target, worker, 77));

        drop(held);
        replay.await.unwrap().unwrap();
        // No flush: the checkpoint is there when the replay returns.
        assert!(has_checkpoint(&target, worker, 77), "{threads} {listed}");
        flush(&target).await;
        assert_eq!(counts.load().get(worker), Some(3), "{threads} {listed}");
    }
}

/// A peer's dump lists a whole fleet. The replay queues every rank's
/// checkpoint stores and waits once, so the checkpoint lane lists the
/// ranks with one registry snapshot. Admitted one by one, the store
/// that lists a rank is waited for, and each rank gets a snapshot.
#[tokio::test(start_paused = true)]
async fn a_replayed_fleet_dump_lists_its_ranks_with_one_snapshot() {
    use crate::prelude::ResidencyOwner;
    use crate::testing::make_store_event_with_dp_rank;

    let workers: Vec<WorkerWithDpRank> = (1..=8).map(|id| WorkerWithDpRank::new(id, 0)).collect();
    let source = create_indexer(16, 1);
    for &worker in &workers {
        let id = worker.worker_id;
        source
            .apply_event(make_store_event_with_dp_rank(id, &[1, 2, 3], 0))
            .await;
        let checkpoint = checkpoint_store(worker, &[70 + id]);
        source.apply_event(checkpoint).await;
    }
    flush(&source).await;
    let dump = source.dump_events().await.unwrap();

    // One event thread, so one checkpoint lane. It is stopped, and
    // finds every store of the dump queued when it starts again.
    let target = create_indexer(16, 1);
    let lower_tier = local_lower_tier(&target);
    let table = lower_tier.group_residency();
    let counts = target.track_resident_blocks().unwrap();
    let held = lower_tier
        .checkpoint_lanes()
        .hold(ResidencyOwner::worker(workers[0]));
    let replay = tokio::spawn({
        let target = target.clone();
        async move { target.replay_dump(dump).await }
    });
    // The clock is paused, so the sleep ends once the replay is parked.
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!replay.is_finished());
    assert!(!table.is_active());

    drop(held);
    replay.await.unwrap().unwrap();
    for &worker in &workers {
        assert!(table.is_hybrid(worker), "{worker:?}");
        assert!(has_checkpoint(&target, worker, 70 + worker.worker_id));
    }
    // One publish: the snapshot before the current one lists no rank.
    assert_eq!(table.replaced_snapshot_workers(), Some(0));
    flush(&target).await;
    for &worker in &workers {
        assert_eq!(counts.load().get(worker), Some(3), "{worker:?}");
    }
}

/// Events that are not in a dump's order are replayed in the order they
/// have: a recurrent checkpoint event or a clear that comes before an
/// attention event is applied before it.
#[tokio::test]
async fn a_replay_keeps_the_order_of_events_that_are_not_in_a_dump_s() {
    use crate::prelude::KvCacheRemoveData;
    use crate::testing::{make_clear_event_with_dp_rank, make_store_event_with_dp_rank};

    let worker = WorkerWithDpRank::new(1, 0);
    let attention = || make_store_event_with_dp_rank(1, &[1, 2, 3], 0);
    let removal = |hash: u64| {
        let mut event = checkpoint_store(worker, &[]);
        event.event.data = KvCacheEventData::Removed(KvCacheRemoveData {
            block_hashes: vec![ExternalSequenceBlockHash(hash)],
        });
        event
    };

    // A store, then its removal at the end: moved ahead of the store,
    // the removal would find nothing and the checkpoint would stay.
    let target = create_indexer(16, 1);
    let events = vec![checkpoint_store(worker, &[77]), attention(), removal(77)];
    target.replay_dump(events).await.unwrap();
    assert!(!has_checkpoint(&target, worker, 77));

    // A clear resets both kinds: moved ahead of it, the store at the
    // end would be cleared.
    let target = create_indexer(16, 1);
    let counts = target.track_resident_blocks().unwrap();
    let events = vec![
        attention(),
        make_clear_event_with_dp_rank(1, 0),
        checkpoint_store(worker, &[78]),
    ];
    target.replay_dump(events).await.unwrap();
    assert!(has_checkpoint(&target, worker, 78));
    flush(&target).await;
    assert_eq!(counts.load().get(worker), Some(0));
}

/// A checkpoint lane that ends with a store of the dump queued fails the
/// replay, so recovery does not take the dump's cursor.
#[tokio::test(start_paused = true)]
async fn a_replayed_dump_fails_when_its_checkpoint_lane_ends() {
    use crate::prelude::ResidencyOwner;

    let worker = WorkerWithDpRank::new(1, 0);
    let target = create_indexer(16, 1);
    target.declare_recurrent_layout(worker);
    flush(&target).await;
    let held = local_lower_tier(&target)
        .checkpoint_lanes()
        .hold(ResidencyOwner::worker(worker));
    let replay = tokio::spawn({
        let target = target.clone();
        let dump = vec![checkpoint_store(worker, &[77])];
        async move { target.replay_dump(dump).await }
    });
    // The store is queued behind the stopped lane, and the replay waits
    // for it. The clock is paused, so the sleep ends once it is parked.
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!replay.is_finished());

    held.send(()).unwrap();
    assert!(replay.await.unwrap().is_err());
    assert!(!has_checkpoint(&target, worker, 77));
}

#[test]
fn indexer_policy_mirrors_frontend_resolution() {
    let event_driven = IndexerConfig::default();
    assert_eq!(
        IndexerPolicy::from_config(&event_driven).unwrap(),
        IndexerPolicy::event_driven()
    );

    let side = IndexerConfig {
        predicted_ttl_secs: Some(2.5),
        ..Default::default()
    };
    assert_eq!(
        IndexerPolicy::from_config(&side).unwrap().side_ttl,
        Some(Duration::from_secs_f64(2.5))
    );

    let approximate = IndexerConfig {
        use_kv_events: false,
        ttl_secs: 30.0,
        ..Default::default()
    };
    assert_eq!(
        IndexerPolicy::from_config(&approximate).unwrap(),
        IndexerPolicy {
            primary: PrimaryRetention::ApproximateTtl(Duration::from_secs(30)),
            side_ttl: None,
        }
    );

    let lru_without_events = IndexerConfig {
        use_kv_events: false,
        approximate_cache_policy: ApproximateCachePolicyKind::Lru,
        ..Default::default()
    };
    assert!(matches!(
        IndexerPolicy::from_config(&lru_without_events)
            .unwrap()
            .primary,
        PrimaryRetention::ApproximateTtl(_)
    ));

    let lru_with_events = IndexerConfig {
        approximate_cache_policy: ApproximateCachePolicyKind::Lru,
        ..Default::default()
    };
    assert!(IndexerPolicy::from_config(&lru_with_events).is_err());

    let side_without_events = IndexerConfig {
        use_kv_events: false,
        predicted_ttl_secs: Some(1.0),
        ..Default::default()
    };
    assert!(IndexerPolicy::from_config(&side_without_events).is_err());
}

#[cfg(feature = "export")]
#[tokio::test]
async fn acknowledged_clear_records_primary_event_for_both_indexers() {
    for num_threads in [1, 2] {
        let metrics = Arc::new(KvIndexerMetrics::new_unregistered());
        let indexer = create_indexer_with_metrics(4, num_threads, metrics.clone());
        indexer
            .apply_event_routed(RouterEvent::with_residency_domain(
                7,
                KvCacheEvent {
                    event_id: 1,
                    data: KvCacheEventData::Cleared,
                    dp_rank: 0,
                },
                StorageTier::Device,
                ResidencyDomain::Worker,
            ))
            .await
            .unwrap();

        assert_eq!(
            metrics
                .kv_cache_events_applied
                .get_metric_with_label_values(&[METRIC_EVENT_CLEARED, METRIC_STATUS_OK])
                .unwrap()
                .get(),
            1,
            "clear metric mismatch for {num_threads} indexer thread(s)"
        );
    }
}

async fn wait_until(mut done: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while !done() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("condition not reached");
}

#[tokio::test]
async fn resident_block_counts_track_each_rank() {
    use crate::prelude::compute_seq_hash_for_block;
    use crate::testing::{make_clear_event_with_dp_rank, make_store_event_with_dp_rank};

    for num_threads in [1, 4] {
        let indexer = create_indexer(16, num_threads);
        // Stored before tracking starts, so the rank is backfilled.
        indexer
            .apply_event(make_store_event_with_dp_rank(1, &[1, 2, 3], 0))
            .await;
        flush(&indexer).await;
        let counts = indexer.track_resident_blocks().unwrap();
        let held =
            |worker_id, dp_rank| counts.load().get(WorkerWithDpRank::new(worker_id, dp_rank));
        for event in [
            // A repeated store must not count its blocks twice.
            make_store_event_with_dp_rank(1, &[1, 2, 3], 0),
            make_store_event_with_dp_rank(1, &[1, 2], 1),
            make_store_event_with_dp_rank(2, &[1], 0),
        ] {
            indexer.apply_event(event).await;
        }
        let chain = [LocalBlockHash(1), LocalBlockHash(2), LocalBlockHash(3)];
        let tail = ExternalSequenceBlockHash(compute_seq_hash_for_block(&chain)[2]);
        indexer
            .apply_event(crate::testing::remove_event(1, 1, 0, vec![tail]))
            .await;
        flush(&indexer).await;
        assert_eq!(
            [held(1, 0), held(1, 1), held(2, 0), held(3, 0)],
            [Some(2), Some(2), Some(1), None],
            "{num_threads} indexer thread(s)"
        );

        // A cleared rank stays known and empty; a removed rank is gone. The clear takes the
        // path the frontend admits live engine events through.
        indexer
            .try_apply_event(make_clear_event_with_dp_rank(2, 0))
            .await
            .unwrap();
        indexer.remove_worker_dp_rank(1, 1).await;
        flush(&indexer).await;
        assert_eq!(
            [held(2, 0), held(1, 1)],
            [Some(0), None],
            "{num_threads} indexer thread(s)"
        );
        // Clones of the indexer share one set of counters.
        assert_eq!(
            indexer
                .clone()
                .track_resident_blocks()
                .unwrap()
                .load()
                .get(WorkerWithDpRank::new(1, 0)),
            Some(2)
        );
        indexer.remove_worker(1).await;
        flush(&indexer).await;
        assert_eq!(held(1, 0), None, "{num_threads} indexer thread(s)");
    }
}

#[tokio::test]
async fn resident_block_counts_withdraw_when_the_primary_stops() {
    for num_threads in [1, 4] {
        let indexer = create_indexer(16, num_threads);
        let counts = indexer.track_resident_blocks().unwrap();
        indexer
            .apply_event(crate::testing::make_store_event_with_dp_rank(1, &[1, 2], 0))
            .await;
        let worker = WorkerWithDpRank::new(1, 0);
        flush(&indexer).await;
        assert_eq!(counts.load().get(worker), Some(2));
        match &indexer {
            Indexer::Single { primary, .. } => primary.shutdown(),
            Indexer::Concurrent { primary, .. } => primary.shutdown(),
            Indexer::Remote { .. } | Indexer::None => unreachable!(),
        }
        // A stopped primary's ranks read None, not counts nothing updates anymore.
        wait_until(|| counts.load().get(worker).is_none()).await;
    }
}
