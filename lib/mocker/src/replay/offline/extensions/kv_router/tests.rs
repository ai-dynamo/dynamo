// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io::Write;
use std::sync::Arc;
use std::time::Duration;

use dynamo_admission::host::RouterQueuePolicy;
use dynamo_kv_events::event::{
    KvCacheEvent, KvCacheEventData, KvCacheStoreData, KvCacheStoredBlockData, RouterEvent,
};
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
use dynamo_kv_indexer::host::ApproximateCachePolicyKind;
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_router_protocol::WorkerType;
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use dynamo_scheduler::host::{PrefillLoadEstimator, RouterPrefillLoadModel, TrackingHashAlgorithm};
use rustc_hash::FxHashMap;
use serde_json::Value;
use tempfile::NamedTempFile;
use uuid::Uuid;

use super::{
    KvReplayMetadata, KvRouterPlacement, OfflineReplayRouter, ReplayRequestHashes,
    RouterEventBatch, SyncReplayIndexer, WorkerAdmission,
};
use crate::common::protocols::{DirectRequest, MockerConfig};
use crate::replay::ReplayPrefillLoadEstimator;
use crate::replay::router_shared::replay_cache_owner;
use aisim_core::replay::{
    KvFetchAction, KvHints, Placement, PlacementDecision, PlacementPolicy, ReplayPromptTokenSource,
    ReplayRequestContext, WorkerTopology,
};
use dynamo_kv_indexer::host::KvTransferCandidateSource;

#[rstest::rstest]
#[case(2, 1)]
#[case(1, 2)]
fn native_affinity_waits_for_dispatch_and_queues_only_on_its_bound_rank(
    #[case] num_workers: usize,
    #[case] dp_size: u32,
) {
    use super::KvRouterPlacement as Policy;
    use aisim_core::replay::PlacementPolicy;
    let mut args = queueing_args();
    args.dp_size = dp_size;
    let mut policy = Policy::new_with_selector_seed(
        &args,
        Some(queueing_router_config()),
        None,
        &topology(num_workers, dp_size, false),
        Some(0),
        WorkerType::Aggregated,
        None,
    )
    .unwrap()
    .with_conversation_affinity(Some(crate::replay::ConversationAffinityConfig {
        ttl_seconds: 1.0,
        ..Default::default()
    }))
    .unwrap();
    let submit = |policy: &mut Policy, id, session: &str, now| {
        policy
            .router
            .on_request_arrival_for_session(
                &request(id, id as u32),
                None,
                Some(session.into()),
                now,
            )
            .unwrap()
            .admissions
    };
    let commit = |policy: &mut Policy, id, now| {
        <Policy as PlacementPolicy<DirectRequest>>::dispatch_committed(policy, id, now).unwrap();
    };
    let advance = |policy: &mut Policy, now| {
        <Policy as PlacementPolicy<DirectRequest>>::advance_clock(policy, now).unwrap()
    };
    let terminal = |policy: &mut Policy, id, now| {
        <Policy as PlacementPolicy<DirectRequest>>::request_terminal(policy, id, now).unwrap()
    };
    let first = submit(&mut policy, 1, "a", 0.0)[0];
    assert!(submit(&mut policy, 2, "a", 0.0).is_empty());
    assert_eq!(policy.router.affinity_waiting.len(), 1);
    commit(&mut policy, first.uuid, 0.0);
    assert!(advance(&mut policy, 0.0).is_empty());
    // An idle unrelated worker cannot override a binding to a busy rank.
    assert_eq!(policy.router.pending_count(), 1);
    let other = submit(&mut policy, 3, "b", 0.0);
    let other = if other.is_empty() {
        advance(&mut policy, 0.0)
    } else {
        policy.placements(other)
    };
    assert_eq!(other.len(), 1);
    assert_ne!(other[0].scheduler_id, first.worker_idx);
    commit(&mut policy, other[0].request_id, 0.0);
    let released = terminal(&mut policy, first.uuid, 10.0);
    assert_eq!(released.len(), 1);
    assert_eq!(released[0].scheduler_id, first.worker_idx);
    commit(&mut policy, released[0].request_id, 10.0);
    terminal(&mut policy, released[0].request_id, 20.0);
    let key = policy
        .router
        .affinity_id(&request(4, 4), Some("a"))
        .unwrap()
        .unwrap();
    for (now, bound) in [(1019.0, true), (1020.0, false)] {
        advance(&mut policy, now);
        assert_eq!(
            policy
                .router
                .affinity
                .as_ref()
                .unwrap()
                .1
                .query_target(&key, None)
                .unwrap()
                .is_some(),
            bound
        );
    }
    // Cancellation during tokenization must release an uncommitted initializer.
    let canceled = submit(&mut policy, 4, "a", 1020.0)[0];
    assert!(submit(&mut policy, 5, "a", 1020.0).is_empty());
    terminal(&mut policy, canceled.uuid, 1020.0);
    let retry = advance(&mut policy, 1020.0);
    assert_eq!(retry.len(), 1);
    assert_eq!(retry[0].request_id, Uuid::from_u128(5));
    <Policy as PlacementPolicy<DirectRequest>>::dispatch_aborted(
        &mut policy,
        retry[0].request_id,
        1020.0,
    )
    .unwrap();
    assert_eq!(policy.router.pending_count(), 0);
    assert!(policy.router.affinity_staged.is_empty());
}

#[test]
fn unknown_policy_class_fails_at_class_entry_and_releases_session_affinity() {
    use super::KvRouterPlacement as Policy;
    use aisim_core::replay::PlacementPolicy;
    use dynamo_scheduler::host::KvSchedulerError;
    let mut policy = Policy::new_with_selector_seed(
        &queueing_args(),
        Some(queueing_router_config()),
        None,
        &topology(1, 1, false),
        Some(0),
        WorkerType::Aggregated,
        None,
    )
    .unwrap()
    .with_conversation_affinity(Some(Default::default()))
    .unwrap();
    let arrive = |policy: &mut Policy, id: u128, policy_class: Option<&str>| {
        let mut request = request(id, id as u32);
        request.policy_class = policy_class.map(str::to_string);
        policy
            .router
            .on_request_arrival_for_session(&request, None, Some("a".into()), 0.0)
    };
    let is_unknown = |error: anyhow::Error| {
        matches!(
            error.downcast_ref::<KvSchedulerError>(),
            Some(KvSchedulerError::UnknownPolicyClass(name)) if name == "unknown"
        )
    };

    // Entering its class at arrival, the request fails and releases its session hold,
    // so the next request for the session is not blocked by it.
    assert!(is_unknown(
        arrive(&mut policy, 1, Some("unknown")).unwrap_err()
    ));
    let first = arrive(&mut policy, 2, None).unwrap().admissions;
    assert_eq!(first.len(), 1);
    // Behind that uncommitted request it waits for the session, and fails only when it
    // enters its class.
    assert!(
        arrive(&mut policy, 3, Some("unknown"))
            .unwrap()
            .admissions
            .is_empty()
    );
    assert_eq!(policy.router.affinity_waiting.len(), 1);
    <Policy as PlacementPolicy<DirectRequest>>::dispatch_committed(&mut policy, first[0].uuid, 0.0)
        .unwrap();
    assert!(is_unknown(
        <Policy as PlacementPolicy<DirectRequest>>::advance_clock(&mut policy, 0.0).unwrap_err()
    ));
    assert!(policy.router.affinity_waiting.is_empty());
    assert_eq!(policy.router.pending_count(), 0);
}

#[test]
fn affinity_queue_cost_uses_only_the_bound_rank_cache() {
    use aisim_core::replay::PlacementPolicy;
    let mut args = queueing_args();
    args.dp_size = 2;
    let mut policy = super::KvRouterPlacement::new_with_selector_seed(
        &args,
        Some(queueing_router_config_with_policy(RouterQueuePolicy::Wspt)),
        None,
        &topology(1, 2, false),
        Some(0),
        WorkerType::Aggregated,
        None,
    )
    .unwrap()
    .with_conversation_affinity(Some(Default::default()))
    .unwrap();
    let first = policy
        .router
        .on_request_arrival_for_session(&request(1, 1), None, Some("a".into()), 0.0)
        .unwrap()
        .admissions[0];
    <super::KvRouterPlacement as PlacementPolicy<DirectRequest>>::dispatch_committed(
        &mut policy,
        first.uuid,
        0.0,
    )
    .unwrap();
    policy
        .router
        .on_kv_events(vec![store_event_for_rank(
            0,
            1 - first.worker_idx as u32,
            1,
            77,
            StorageTier::Device,
        )])
        .unwrap();
    for (id, tokens, hashes) in [
        (
            2,
            64,
            Some(ReplayRequestHashes {
                local_block_hashes: vec![77],
                sequence_hashes: vec![77],
            }),
        ),
        (3, 16, None),
    ] {
        assert!(
            policy
                .router
                .on_request_arrival_for_session(
                    &request_with_priorities(id, id as u32, tokens, 0, 0),
                    hashes,
                    Some("a".into()),
                    0.0,
                )
                .unwrap()
                .admissions
                .is_empty()
        );
    }
    let released = policy
        .router
        .on_request_completed(first.uuid, 1.0)
        .unwrap()
        .admissions;
    assert_eq!(released[0].uuid, Uuid::from_u128(3));
    assert_eq!(released[0].worker_idx, first.worker_idx);
}

#[rstest::rstest]
#[case(false, false)]
#[case(false, true)]
#[case(true, false)]
#[case(true, true)]
fn affinity_waiter_refreshes_cache_before_admission(
    #[case] evict: bool,
    #[case] authored_hashes: bool,
) {
    use aisim_core::replay::PlacementPolicy;
    let mut policy = super::KvRouterPlacement::new_with_selector_seed(
        &queueing_args(),
        Some(queueing_router_config()),
        None,
        &topology(1, 1, false),
        Some(0),
        WorkerType::Aggregated,
        None,
    )
    .unwrap()
    .with_conversation_affinity(Some(Default::default()))
    .unwrap();
    let waiter = request(3, 7);
    let hash = if authored_hashes {
        77
    } else {
        compute_block_hash_for_seq(&waiter.tokens, 64, BlockHashOptions::default())[0].0
    };
    let stored = || store_event(0, 1, hash, StorageTier::Device);
    if evict {
        policy.router.on_kv_events(vec![stored()]).unwrap();
    }
    policy
        .router
        .on_request_arrival_for_session(&request(1, 1), None, Some("busy".into()), 0.0)
        .unwrap();
    assert!(
        policy
            .router
            .on_request_arrival_for_session(
                &request_with_priorities(2, 2, 16, 0, 0),
                None,
                Some("a".into()),
                0.0,
            )
            .unwrap()
            .admissions
            .is_empty()
    );
    let hashes = authored_hashes.then(|| ReplayRequestHashes {
        local_block_hashes: vec![hash],
        sequence_hashes: vec![hash],
    });
    assert!(
        policy
            .router
            .on_request_arrival_for_session(&waiter, hashes, Some("a".into()), 0.0,)
            .unwrap()
            .admissions
            .is_empty()
    );
    assert_eq!(policy.router.affinity_waiting.len(), 1);
    let mut event = stored();
    if evict {
        event.event.data = KvCacheEventData::Cleared;
    }
    policy.router.on_kv_events(vec![event]).unwrap();
    let initializer = policy
        .router
        .on_request_completed(Uuid::from_u128(1), 1.0)
        .unwrap()
        .admissions;
    assert_eq!(initializer[0].uuid, Uuid::from_u128(2));
    <super::KvRouterPlacement as PlacementPolicy<DirectRequest>>::dispatch_committed(
        &mut policy,
        initializer[0].uuid,
        1.0,
    )
    .unwrap();
    let released = <super::KvRouterPlacement as PlacementPolicy<DirectRequest>>::advance_clock(
        &mut policy,
        1.0,
    )
    .unwrap();
    assert_eq!(released.len(), 1);
    assert_eq!(released[0].request_id, Uuid::from_u128(3));
    assert_eq!(
        released[0].reported_overlap_tokens,
        if evict { 0 } else { 64 }
    );
}

#[rstest::rstest]
#[case(false)]
#[case(true)]
fn affinity_clock_does_not_drain_on_decay_and_abort_releases_capacity(#[case] affinity: bool) {
    use aisim_core::replay::PlacementPolicy;
    let mut config = queueing_router_config();
    config.router_prefill_load_model = RouterPrefillLoadModel::Ais;
    let mut policy = super::KvRouterPlacement::new_with_selector_seed(
        &queueing_args(),
        Some(config),
        Some(estimator(Duration::from_secs(10))),
        &topology(1, 1, false),
        Some(0),
        WorkerType::Aggregated,
        None,
    )
    .unwrap()
    .with_conversation_affinity(affinity.then(Default::default))
    .unwrap();
    for (id, session) in [(1, "a"), (2, "b")] {
        let result = policy
            .router
            .on_request_arrival_for_session(
                &request(id, id as u32),
                None,
                Some(session.into()),
                0.0,
            )
            .unwrap();
        assert_eq!(result.admissions.len(), usize::from(id == 1));
    }
    assert!(
        <super::KvRouterPlacement as PlacementPolicy<DirectRequest>>::advance_clock(
            &mut policy,
            0.0
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        <super::KvRouterPlacement as PlacementPolicy<DirectRequest>>::advance_clock(
            &mut policy,
            10_000.0
        )
        .unwrap()
        .is_empty()
    );
    assert_eq!(policy.router.pending_count(), 1);
    <super::KvRouterPlacement as PlacementPolicy<DirectRequest>>::dispatch_aborted(
        &mut policy,
        Uuid::from_u128(1),
        10_000.0,
    )
    .unwrap();
    assert!(
        policy
            .router
            .debug_snapshot(10_000.0)
            .active_blocks_by_worker
            .iter()
            .all(|(_, blocks)| *blocks == 0)
    );
    let released = <super::KvRouterPlacement as PlacementPolicy<DirectRequest>>::advance_clock(
        &mut policy,
        10_000.0,
    )
    .unwrap();
    assert_eq!(released.len(), 1);
    assert_eq!(released[0].request_id, Uuid::from_u128(2));
}

#[test]
fn affinity_table_full_routes_without_affinity() {
    use super::{KvRouterPlacement as Policy, SessionAffinity, SessionAffinityConfig};
    use aisim_core::replay::PlacementPolicy;
    let mut policy = Policy::new_with_selector_seed(
        &replay_args(),
        None,
        None,
        &topology(1, 1, false),
        Some(0),
        WorkerType::Aggregated,
        None,
    )
    .unwrap();
    let mut config = SessionAffinityConfig::new(Duration::from_secs(60));
    config.max_entries = 1;
    policy.router.affinity = Some((
        Default::default(),
        SessionAffinity::with_manual_clock(config, policy.router.decay_time_epoch).unwrap(),
    ));
    for (id, session) in [(1, "a"), (2, "b"), (3, "a")] {
        let admitted = policy
            .router
            .on_request_arrival_for_session(
                &request(id, id as u32),
                None,
                Some(session.into()),
                id as f64,
            )
            .unwrap()
            .admissions;
        assert_eq!(admitted.len(), 1);
        assert_eq!(
            policy
                .router
                .affinity_staged
                .contains_key(&admitted[0].uuid),
            session == "a"
        );
        <Policy as PlacementPolicy<DirectRequest>>::dispatch_committed(
            &mut policy,
            admitted[0].uuid,
            id as f64,
        )
        .unwrap();
        <Policy as PlacementPolicy<DirectRequest>>::request_terminal(
            &mut policy,
            admitted[0].uuid,
            id as f64,
        )
        .unwrap();
    }
}

struct FixedPrefillLoadEstimator {
    duration: Duration,
}

impl PrefillLoadEstimator for FixedPrefillLoadEstimator {
    fn predict_prefill_duration(
        &self,
        _batch_size: usize,
        _effective_isl: usize,
        _prefix: usize,
    ) -> anyhow::Result<Duration> {
        Ok(self.duration)
    }
}

fn replay_args() -> MockerConfig {
    MockerConfig::from_value(serde_json::json!({
        "engine": {
            "block_size": 64,
            "max_num_batched_tokens": 256
        }
    }))
    .unwrap()
}

fn queueing_args() -> MockerConfig {
    MockerConfig::from_value(serde_json::json!({
        "engine": {
            "block_size": 64,
            "max_num_batched_tokens": 64
        }
    }))
    .unwrap()
}

fn router_config() -> KvRouterConfig {
    KvRouterConfig {
        router_track_prefill_tokens: true,
        router_prefill_load_model: RouterPrefillLoadModel::Ais,
        ..KvRouterConfig::default()
    }
}

fn queueing_router_config() -> KvRouterConfig {
    queueing_router_config_with_policy(RouterQueuePolicy::Fcfs)
}

fn queueing_router_config_with_policy(policy: RouterQueuePolicy) -> KvRouterConfig {
    KvRouterConfig {
        router_queue_threshold: Some(0.5),
        router_queue_policy: policy,
        ..KvRouterConfig::default()
    }
}

fn estimator(duration: Duration) -> ReplayPrefillLoadEstimator {
    Arc::new(FixedPrefillLoadEstimator { duration })
}

fn request(uuid: u128, token: u32) -> DirectRequest {
    request_with_priorities(uuid, token, 64, 0, 0)
}

fn request_with_priorities(
    uuid: u128,
    token: u32,
    input_tokens: usize,
    priority: i32,
    strict_priority: u32,
) -> DirectRequest {
    DirectRequest {
        tokens: vec![token; input_tokens],
        max_output_tokens: 2,
        output_token_ids: None,
        uuid: Some(Uuid::from_u128(uuid)),
        dp_rank: 0,
        preferred_dp_rank: None,
        preferred_prefill_dp_rank: None,
        kv_hints: None,
        arrival_timestamp_ms: Some(0.0),
        priority,
        strict_priority,
        policy_class: None,
        replay_context: None,
        images: Vec::new(),
        cache_salt: None,
    }
}

#[test]
fn unhandled_request_fields_are_rejected_instead_of_dropped() {
    let mut router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
    let mut request = request(1, 7);
    request.kv_hints = Some(aisim_core::replay::AuthoredKvHints {
        source_worker: 0,
        source_dp_rank: 0,
    });
    let error = router.on_request_arrival(&request, None, 0.0).unwrap_err();
    assert!(error.to_string().contains("authored KV fetch hints"));
    assert_eq!(router.pending_count(), 0);
    request.kv_hints = None;
    request.images.push(aisim_core::engine::ImageSpec {
        identity: 1,
        token_start: 0,
        token_end: 1,
        encoder: aisim_core::engine::EncoderShape {
            sequences: 1,
            patch_tokens: 1,
            transformer_tokens: 1,
            output_tokens: 1,
        },
        embedding_bytes: 1,
    });
    let error = router.on_request_arrival(&request, None, 0.0).unwrap_err();
    assert!(error.to_string().contains("image requests"));
    assert_eq!(router.pending_count(), 0);
    request.images.clear();
    assert_eq!(
        router
            .on_request_arrival(&request, None, 0.0)
            .unwrap()
            .admissions
            .len(),
        1
    );
}

#[test]
fn length_only_execution_tokens_are_rejected_without_replay_hashes() {
    let router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
    let mut request = request(1, 7);
    request.replay_context = Some(ReplayRequestContext {
        agentic: None,
        authored_id: "length-only".into(),
        session_id: None,
        turn_index: None,
        metadata: Value::Null,
        prompt_token_source: ReplayPromptTokenSource::LengthOnlySynthetic,
    });

    let error = match router.build_pending_request(&request, request.max_output_tokens, None, None)
    {
        Ok(_) => panic!("length-only request unexpectedly reached KV placement"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("requires authored prompt token IDs or replay hashes"),
        "{error}"
    );
}

fn store_event(
    worker_id: WorkerId,
    event_id: u64,
    tokens_hash: u64,
    storage_tier: StorageTier,
) -> RouterEvent {
    store_event_for_rank(worker_id, 0, event_id, tokens_hash, storage_tier)
}

fn store_event_for_rank(
    worker_id: WorkerId,
    dp_rank: u32,
    event_id: u64,
    tokens_hash: u64,
    storage_tier: StorageTier,
) -> RouterEvent {
    RouterEvent::with_storage_tier(
        worker_id,
        KvCacheEvent {
            event_id,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: None,
                start_position: None,
                blocks: vec![KvCacheStoredBlockData {
                    block_hash: ExternalSequenceBlockHash(event_id),
                    tokens_hash: LocalBlockHash(tokens_hash),
                    mm_extra_info: None,
                }],
            }),
            dp_rank,
        },
        storage_tier,
    )
}

#[test]
fn session_identity_reaches_scheduling_request() {
    let router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
    let request = request(1, 7);
    let mut pending = router
        .build_pending_request(
            &request,
            request.max_output_tokens,
            None,
            Some("session-a".to_string()),
        )
        .unwrap();
    let scheduling_request = pending.scheduling_request(FxHashMap::default());

    assert_eq!(
        scheduling_request
            .session_context
            .as_ref()
            .map(|context| context.session_id()),
        Some("session-a")
    );
}

#[test]
fn keyed_replay_hashes_derive_tracking_identities_from_tokens() {
    let mut key_file = NamedTempFile::new().unwrap();
    key_file.write_all(&[0x39; 32]).unwrap();
    let config = KvRouterConfig {
        router_tracking_hash: TrackingHashAlgorithm::KeyedXxh3V1,
        router_tracking_key_file: Some(key_file.path().to_path_buf()),
        router_tracking_key_id: Some("2026-01".to_string()),
        ..Default::default()
    };
    let router = OfflineReplayRouter::new(&replay_args(), Some(config), None, 1).unwrap();
    let request = request(1, 7);
    let replay_hashes = ReplayRequestHashes::from_tokens(&request.tokens, router.block_size);
    let expected = router.config.compute_seq_hashes_for_tracking_with_context(
        &router.tracking_hash,
        router.tracking_hash_scope(),
        &request.tokens,
        None,
        BlockHashOptions::default(),
        None,
    );

    let pending = router
        .build_pending_request(
            &request,
            request.max_output_tokens,
            Some(replay_hashes.clone()),
            None,
        )
        .unwrap();

    assert_eq!(pending.token_seq, expected);
    assert_ne!(pending.token_seq, Some(replay_hashes.sequence_hashes));
}

fn cache_salt_request(uuid: u128, cache_salt: Option<&str>) -> DirectRequest {
    DirectRequest {
        cache_salt: cache_salt.map(str::to_owned),
        ..request(uuid, 7)
    }
}

/// A request list reaches the router without replay hashes. Its salted
/// requests still have to match what the engine publishes for the salt.
#[test]
fn request_list_cache_salt_selects_the_engine_cache_namespace() {
    let mut router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
    let block_size = router.block_size;
    let published = |cache_salt| {
        ReplayRequestHashes::from_tokens_with_cache_salt(
            &request(0, 7).tokens,
            block_size,
            cache_salt,
        )
    };
    // The worker holds the one-block prompt under salt "a".
    router
        .on_kv_events(vec![store_event(
            0,
            1,
            published(Some("a")).local_block_hashes[0],
            StorageTier::Device,
        )])
        .unwrap();

    // Routing overlap and the worker's active blocks after each arrival.
    // Active blocks are shared only inside a namespace, and an empty salt
    // is the unsalted one.
    let namespaces = [Some("a"), Some("b"), None, Some(""), Some("a")];
    let mut observed = Vec::new();
    for (index, cache_salt) in namespaces.into_iter().enumerate() {
        let request = cache_salt_request(index as u128 + 1, cache_salt);
        let effects = router.on_request_arrival(&request, None, 0.0).unwrap();
        observed.push((
            effects.admissions[0].best_available_overlap_blocks,
            router.debug_snapshot(0.0).active_blocks_by_worker[0].1,
        ));
    }
    assert_eq!(observed, [(1, 1), (0, 2), (0, 3), (0, 3), (1, 3)]);

    // Public tracking identities are the engine's sequence hashes.
    for cache_salt in namespaces {
        let request = cache_salt_request(9, cache_salt);
        let pending = router
            .build_pending_request(&request, request.max_output_tokens, None, None)
            .unwrap();
        assert_eq!(
            pending.token_seq,
            Some(published(cache_salt).sequence_hashes),
            "{cache_salt:?}"
        );
    }
}

#[rstest::rstest]
#[case::request_list(false)]
#[case::replay_hashes(true)]
fn keyed_tracking_identities_follow_the_cache_salt(#[case] with_replay_hashes: bool) {
    let mut key_file = NamedTempFile::new().unwrap();
    key_file.write_all(&[0x39; 32]).unwrap();
    let config = KvRouterConfig {
        router_tracking_hash: TrackingHashAlgorithm::KeyedXxh3V1,
        router_tracking_key_file: Some(key_file.path().to_path_buf()),
        router_tracking_key_id: Some("2026-01".to_string()),
        ..Default::default()
    };
    let router = OfflineReplayRouter::new(&replay_args(), Some(config), None, 1).unwrap();
    let identities = |cache_salt: Option<&str>| {
        let request = cache_salt_request(1, cache_salt);
        let replay_hashes = with_replay_hashes.then(|| {
            ReplayRequestHashes::from_tokens_with_cache_salt(
                &request.tokens,
                router.block_size,
                cache_salt,
            )
        });
        router
            .build_pending_request(&request, request.max_output_tokens, replay_hashes, None)
            .unwrap()
            .token_seq
            .expect("active blocks are tracked")
    };
    let unsalted = identities(None);
    assert_eq!(unsalted.len(), 1);
    assert_eq!(identities(Some("")), unsalted);
    assert_eq!(identities(Some("a")), identities(Some("a")));
    assert_ne!(identities(Some("a")), unsalted);
    assert_ne!(identities(Some("a")), identities(Some("b")));
}

#[test]
fn lower_tier_events_are_indexed_outside_the_primary_tree() {
    let mut indexer = SyncReplayIndexer::new(64);
    let worker = WorkerWithDpRank::new(7, 0);

    indexer
        .apply_event(store_event(7, 1, 101, StorageTier::HostPinned))
        .unwrap();
    assert_eq!(indexer.debug_snapshot().total_cached_blocks, 0);
    let tiered = indexer.find_matches_for_hashes(vec![LocalBlockHash(101)]);
    assert_eq!(tiered.device.overlap_scores.scores.get(&worker), None);
    assert_eq!(
        tiered.lower_tier[&StorageTier::HostPinned]
            .hits
            .get(&worker),
        Some(&1)
    );

    indexer
        .apply_event(store_event(7, 2, 101, StorageTier::Device))
        .unwrap();
    assert_eq!(indexer.debug_snapshot().total_cached_blocks, 1);

    indexer.remove_worker(7).unwrap();
    let tiered = indexer.find_matches_for_hashes(vec![LocalBlockHash(101)]);
    assert!(tiered.device.overlap_scores.scores.is_empty());
    assert!(
        tiered
            .lower_tier
            .values()
            .all(|matches| matches.hits.is_empty())
    );
}

/// One store event covering a whole prompt, as AISimulate relays a
/// cluster-shared G2 pool's residency (`HostPinned`) to each subscribed rank.
fn prompt_store_event(
    worker_id: WorkerId,
    event_id: u64,
    local_hashes: &[LocalBlockHash],
    storage_tier: StorageTier,
) -> RouterEvent {
    chain_store_event(worker_id, event_id, 0, local_hashes, storage_tier)
}

/// Stores `local_hashes` as prompt blocks `first..`, chained under block
/// `first - 1` so a lower tier can continue a device match.
fn chain_store_event(
    worker_id: WorkerId,
    event_id: u64,
    first: usize,
    local_hashes: &[LocalBlockHash],
    storage_tier: StorageTier,
) -> RouterEvent {
    let block_hash = |index: usize| ExternalSequenceBlockHash(1_000 + index as u64);
    RouterEvent::with_storage_tier(
        worker_id,
        KvCacheEvent {
            event_id,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: first.checked_sub(1).map(block_hash),
                start_position: None,
                blocks: local_hashes
                    .iter()
                    .enumerate()
                    .map(|(offset, hash)| KvCacheStoredBlockData {
                        block_hash: block_hash(first + offset),
                        tokens_hash: *hash,
                        mm_extra_info: None,
                    })
                    .collect(),
            }),
            dp_rank: 0,
        },
        storage_tier,
    )
}

#[test]
fn host_pinned_hits_are_weighted_into_offline_placement() {
    let mut router = OfflineReplayRouter::new(&replay_args(), Some(router_config()), None, 2)
        .expect("router construction");
    let target = request_with_priorities(1, 7, 256, 0, 0);
    let local_hashes = compute_block_hash_for_seq(
        &target.tokens,
        router.block_size,
        BlockHashOptions::default(),
    );
    assert_eq!(local_hashes.len(), 4);
    router
        .on_kv_events(vec![prompt_store_event(
            1,
            1,
            &local_hashes,
            StorageTier::HostPinned,
        )])
        .unwrap();

    let effects = router.on_request_arrival(&target, None, 0.0).unwrap();
    // Four G2 blocks at the default host_cache_hit_weight of 0.75 score
    // three effective blocks, counted the same way for best and selected.
    assert_eq!(
        effects.admissions,
        vec![WorkerAdmission {
            uuid: Uuid::from_u128(1),
            worker_idx: 1,
            overlap_blocks: 3,
            best_available_overlap_blocks: 3,
            isl_blocks: 4,
            kv_fetch_source: None,
        }]
    );
}

#[test]
fn host_pinned_blocks_extend_a_partial_device_match() {
    let mut router = OfflineReplayRouter::new(&replay_args(), Some(router_config()), None, 2)
        .expect("router construction");
    let target = request_with_priorities(1, 7, 256, 0, 0);
    let local_hashes = compute_block_hash_for_seq(
        &target.tokens,
        router.block_size,
        BlockHashOptions::default(),
    );
    assert_eq!(local_hashes.len(), 4);
    // Worker 1 holds block 0 in G1 and blocks 1..4 in G2.
    router
        .on_kv_events(vec![
            chain_store_event(1, 1, 0, &local_hashes[..1], StorageTier::Device),
            chain_store_event(1, 2, 1, &local_hashes[1..], StorageTier::HostPinned),
        ])
        .unwrap();

    let effects = router.on_request_arrival(&target, None, 0.0).unwrap();
    // One G1 block plus three G2 blocks at 0.75 is 3.25, rounded to 3.
    // Without the device-to-host continuation the G2 chain would not match.
    assert_eq!(
        effects.admissions,
        vec![WorkerAdmission {
            uuid: Uuid::from_u128(1),
            worker_idx: 1,
            overlap_blocks: 3,
            best_available_overlap_blocks: 3,
            isl_blocks: 4,
            kv_fetch_source: None,
        }]
    );
}

#[test]
fn test_prefill_load_estimator_decays_offline_router_active_tokens() {
    let mut router = OfflineReplayRouter::new(
        &replay_args(),
        Some(router_config()),
        Some(estimator(Duration::from_secs(10))),
        1,
    )
    .unwrap();

    let effects = router
        .on_request_arrival(&request(1, 7), None, 0.0)
        .unwrap();
    assert_eq!(effects.admissions.len(), 1);
    assert_eq!(
        router.debug_snapshot(0.0).active_tokens_by_worker,
        vec![(0, 64)]
    );
    assert_eq!(
        router.debug_snapshot(5_000.0).active_tokens_by_worker,
        vec![(0, 32)]
    );
    assert_eq!(
        router.debug_snapshot(10_000.0).active_tokens_by_worker,
        vec![(0, 0)]
    );
}

#[test]
fn test_single_worker_router_honors_queue_threshold() {
    let mut router =
        OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
            .unwrap();

    let first = router
        .on_request_arrival(&request(1, 7), None, 0.0)
        .unwrap();
    assert_eq!(first.admissions.len(), 1);

    let second = router
        .on_request_arrival(&request(2, 8), None, 0.0)
        .unwrap();
    assert!(second.admissions.is_empty());
    assert_eq!(router.pending_count(), 1);
    assert_eq!(
        router
            .debug_snapshot(0.0)
            .pending
            .into_iter()
            .map(|request| request.uuid)
            .collect::<Vec<_>>(),
        vec![Uuid::from_u128(2)]
    );
}

#[test]
fn attention_dp_routes_one_mocker_worker_across_rank_targets() {
    let mut args = queueing_args();
    args.dp_size = 2;
    let mut router =
        OfflineReplayRouter::new(&args, Some(queueing_router_config()), None, 1).unwrap();

    let first = router
        .on_request_arrival(&request(1, 7), None, 0.0)
        .unwrap();
    let second = router
        .on_request_arrival(&request(2, 8), None, 0.0)
        .unwrap();
    let mut targets = first
        .admissions
        .into_iter()
        .chain(second.admissions)
        .map(|admission| admission.worker_idx)
        .collect::<Vec<_>>();
    targets.sort_unstable();

    assert_eq!(targets, vec![0, 1]);
    assert_eq!(router.pending_count(), 0);
}

#[test]
fn attention_dp_kv_router_routes_cached_prefix_to_matching_rank() {
    let mut args = replay_args();
    args.dp_size = 2;
    let mut router = OfflineReplayRouter::new(&args, Some(router_config()), None, 1).unwrap();
    let target = request(1, 7);
    let hashes = ReplayRequestHashes::from_tokens(&target.tokens, router.block_size);

    router
        .on_kv_events(vec![store_event_for_rank(
            0,
            1,
            1,
            hashes.local_block_hashes[0],
            StorageTier::Device,
        )])
        .unwrap();

    let effects = router
        .on_request_arrival(&target, Some(hashes), 0.0)
        .unwrap();
    assert_eq!(
        effects.admissions,
        vec![WorkerAdmission {
            uuid: Uuid::from_u128(1),
            worker_idx: 1,
            overlap_blocks: 1,
            best_available_overlap_blocks: 1,
            isl_blocks: 1,
            kv_fetch_source: None,
        }]
    );
}

#[test]
fn prompt_token_lookup_scores_indexed_prefix() {
    let mut router = OfflineReplayRouter::new(&replay_args(), Some(router_config()), None, 2)
        .expect("router construction");
    let target = request(1, 7);
    let local_hashes = compute_block_hash_for_seq(
        &target.tokens,
        router.block_size,
        BlockHashOptions::default(),
    );
    router
        .on_kv_events(vec![store_event(
            1,
            1,
            local_hashes[0].0,
            StorageTier::Device,
        )])
        .unwrap();

    let effects = router.on_request_arrival(&target, None, 0.0).unwrap();
    assert_eq!(
        effects.admissions,
        vec![WorkerAdmission {
            uuid: Uuid::from_u128(1),
            worker_idx: 1,
            overlap_blocks: 1,
            best_available_overlap_blocks: 1,
            isl_blocks: 1,
            kv_fetch_source: None,
        }]
    );
}

#[test]
fn canceled_pending_request_is_not_admitted_after_capacity_frees() {
    let mut router =
        OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
            .unwrap();

    assert_eq!(
        router
            .on_request_arrival(&request(1, 7), None, 0.0)
            .unwrap()
            .admissions
            .len(),
        1
    );
    assert!(
        router
            .on_request_arrival(&request(2, 8), None, 0.0)
            .unwrap()
            .admissions
            .is_empty()
    );
    assert!(router.cancel_pending(Uuid::from_u128(2)));
    assert!(!router.cancel_pending(Uuid::from_u128(2)));
    assert_eq!(router.pending_count(), 0);

    let effects = router
        .on_request_completed(Uuid::from_u128(1), 1.0)
        .unwrap();
    assert!(effects.admissions.is_empty());
}

#[test]
fn policy_mapping_and_model_selection_use_shared_replay_queue_logic() {
    let path = std::env::temp_dir().join(format!("dynamo-replay-policy-{}.yaml", Uuid::new_v4()));
    std::fs::write(
        &path,
        r#"
policy_classes:
  - name: root
    quantum: 1
models:
  replay-model:
    default_policy_class: latency
    policy_classes:
      - name: latency
        quantum: 1
        prefill_busy_threshold: 0
        request_queue_limit_per_worker: 1
      - name: interactive
        quantum: 1
        prefill_busy_threshold: 0
        request_queue_limit_per_worker: 0
      - name: batch
        quantum: 4
        prefill_busy_threshold: 1024
"#,
    )
    .unwrap();
    let config = KvRouterConfig {
        router_policy_config: Some(path.display().to_string()),
        ..KvRouterConfig::default()
    }
    .with_policy_model_name(Some("replay-model".to_string()));
    let mut router = OfflineReplayRouter::new(&queueing_args(), Some(config), None, 1).unwrap();
    std::fs::remove_file(path).unwrap();

    let mut active = request(1, 1);
    active.policy_class = Some("interactive".to_string());
    assert_eq!(
        router
            .on_request_arrival(&active, None, 0.0)
            .unwrap()
            .admissions
            .len(),
        1
    );

    let mut mapped_batch = request(2, 2);
    mapped_batch.policy_class = Some("batch".to_string());
    assert_eq!(
        router
            .on_request_arrival(&mapped_batch, None, 0.0)
            .unwrap()
            .admissions
            .len(),
        1,
        "batch should select its own class and use its higher busy threshold"
    );

    let mut cached_latency = request(3, 3);
    cached_latency.policy_class = Some("latency".to_string());
    let cached_hashes = ReplayRequestHashes::from_tokens(&cached_latency.tokens, router.block_size);
    router
        .on_kv_events(vec![store_event(
            0,
            1,
            cached_hashes.local_block_hashes[0],
            StorageTier::Device,
        )])
        .unwrap();
    assert!(
        router
            .on_request_arrival(&cached_latency, Some(cached_hashes), 0.0)
            .unwrap()
            .admissions
            .is_empty(),
        "latency should queue while the worker is busy"
    );

    let mut fail_fast = request(4, 4);
    fail_fast.policy_class = Some("interactive".to_string());
    let error = router
        .on_request_arrival(&fail_fast, None, 0.0)
        .unwrap_err();
    let rejection = error
        .downcast_ref::<dynamo_admission::host::QueueRejection>()
        .expect("replay should preserve the typed queue rejection");
    assert_eq!(rejection.policy_class, "interactive");
    assert_eq!(rejection.current, 0);
    assert_eq!(rejection.limit, 0);

    router.add_worker(1, false).unwrap();
    let mut uncached_latency = request(5, 5);
    uncached_latency.policy_class = Some("latency".to_string());
    assert!(
        router
            .on_request_arrival(&uncached_latency, None, 0.0)
            .unwrap()
            .admissions
            .is_empty(),
        "an uncached request should join the same latency backlog under the raised limit"
    );
    assert_eq!(router.pending_count(), 2);

    router.remove_worker(1).unwrap();
    let mut root_class = request(6, 6);
    root_class.policy_class = Some("root".to_string());
    let error = router
        .on_request_arrival(&root_class, None, 0.0)
        .unwrap_err();
    assert!(
        matches!(
            error.downcast_ref::<dynamo_scheduler::host::KvSchedulerError>(),
            Some(dynamo_scheduler::host::KvSchedulerError::UnknownPolicyClass(name))
                if name == "root"
        ),
        "a root class name is unknown to the model profile: {error:?}"
    );
    assert_eq!(router.pending_count(), 2);

    let error = router
        .on_request_arrival(&request(7, 7), None, 0.0)
        .unwrap_err();
    let rejection = error
        .downcast_ref::<dynamo_admission::host::QueueRejection>()
        .expect("worker removal should retain the typed queue rejection");
    assert_eq!(
        rejection.policy_class, "latency",
        "an omitted name uses the model's default class"
    );
    assert_eq!(rejection.current, 2);
    assert_eq!(rejection.limit, 1);
    assert_eq!(router.pending_count(), 2);
}

#[test]
fn replay_snapshot_ignores_removed_worker_cache() {
    let path = std::env::temp_dir().join(format!("dynamo-replay-policy-{}.yaml", Uuid::new_v4()));
    std::fs::write(
        &path,
        r#"
policy_classes:
  - name: standard
    quantum: 1
    prefill_busy_threshold: 0
"#,
    )
    .unwrap();
    let config = KvRouterConfig {
        router_policy_config: Some(path.display().to_string()),
        ..KvRouterConfig::default()
    };
    let mut router = OfflineReplayRouter::new(&queueing_args(), Some(config), None, 2).unwrap();
    std::fs::remove_file(path).unwrap();

    let target = request(2, 2);
    let target_hashes = ReplayRequestHashes::from_tokens(&target.tokens, router.block_size);
    router
        .on_kv_events(vec![store_event(
            1,
            1,
            target_hashes.local_block_hashes[0],
            StorageTier::Device,
        )])
        .unwrap();
    router.remove_worker(1).unwrap();

    router
        .on_request_arrival(&request(1, 1), None, 0.0)
        .unwrap();
    assert!(
        router
            .on_request_arrival(&target, Some(target_hashes), 0.0)
            .unwrap()
            .admissions
            .is_empty()
    );
    let stats = router.pending.class_stats(0);
    assert_eq!(
        (stats.requests, stats.raw_isl_tokens, stats.cached_tokens),
        (1, 64, 0),
        "cache state from a removed worker must not reach the queued snapshot"
    );

    let cached = request(3, 3);
    let cached_hashes = ReplayRequestHashes::from_tokens(&cached.tokens, router.block_size);
    router
        .on_kv_events(vec![store_event(
            0,
            2,
            cached_hashes.local_block_hashes[0],
            StorageTier::Device,
        )])
        .unwrap();
    assert!(
        router
            .on_request_arrival(&cached, Some(cached_hashes), 0.0)
            .unwrap()
            .admissions
            .is_empty()
    );
    let stats = router.pending.class_stats(0);
    assert_eq!(
        (stats.requests, stats.raw_isl_tokens, stats.cached_tokens),
        (2, 128, 64)
    );
}

#[test]
fn strict_priority_precedes_each_offline_queue_policy() {
    for policy in [
        RouterQueuePolicy::Fcfs,
        RouterQueuePolicy::Lcfs,
        RouterQueuePolicy::Wspt,
    ] {
        let mut router = OfflineReplayRouter::new(
            &queueing_args(),
            Some(queueing_router_config_with_policy(policy)),
            None,
            1,
        )
        .unwrap();
        router
            .on_request_arrival(&request(1, 1), None, 0.0)
            .unwrap();
        router
            .on_request_arrival(&request_with_priorities(2, 2, 1, 1_000_000, 0), None, 0.0)
            .unwrap();
        router
            .on_request_arrival(&request_with_priorities(3, 3, 64, 0, 1), None, 1_000.0)
            .unwrap();

        let pending = router
            .debug_snapshot(1_000.0)
            .pending
            .into_iter()
            .map(|request| request.uuid)
            .collect::<Vec<_>>();
        assert_eq!(pending, vec![Uuid::from_u128(3), Uuid::from_u128(2)]);
    }
}

#[test]
fn equal_strict_tiers_retain_offline_queue_policy_ordering() {
    let cases = [
        (RouterQueuePolicy::Fcfs, vec![2, 3]),
        (RouterQueuePolicy::Lcfs, vec![3, 2]),
        (RouterQueuePolicy::Wspt, vec![3, 2]),
    ];

    for (policy, expected) in cases {
        let mut router = OfflineReplayRouter::new(
            &queueing_args(),
            Some(queueing_router_config_with_policy(policy)),
            None,
            1,
        )
        .unwrap();
        router
            .on_request_arrival(&request(1, 1), None, 0.0)
            .unwrap();
        router
            .on_request_arrival(&request_with_priorities(2, 2, 64, 0, 4), None, 0.0)
            .unwrap();
        router
            .on_request_arrival(&request_with_priorities(3, 3, 1, 0, 4), None, 100.0)
            .unwrap();

        let pending = router
            .debug_snapshot(100.0)
            .pending
            .into_iter()
            .map(|request| request.uuid.as_u128())
            .collect::<Vec<_>>();
        assert_eq!(pending, expected);
    }
}

#[test]
fn soft_priority_orders_within_an_offline_strict_tier() {
    let mut router =
        OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
            .unwrap();
    router
        .on_request_arrival(&request(1, 1), None, 0.0)
        .unwrap();
    router
        .on_request_arrival(&request_with_priorities(2, 2, 64, 0, 2), None, 0.0)
        .unwrap();
    router
        .on_request_arrival(&request_with_priorities(3, 3, 64, 1_000, 2), None, 100.0)
        .unwrap();

    let pending = router
        .debug_snapshot(100.0)
        .pending
        .into_iter()
        .map(|request| request.uuid)
        .collect::<Vec<_>>();
    assert_eq!(pending, vec![Uuid::from_u128(3), Uuid::from_u128(2)]);
}

#[test]
fn edf_offline_queue_orders_by_virtual_due_time_without_priority_modifiers() {
    let path = std::env::temp_dir().join(format!("dynamo-replay-edf-{}.yaml", Uuid::new_v4()));
    std::fs::write(
        &path,
        r#"
policy_classes:
  - name: standard
    quantum: 64
    slo_ttft_ms: 250
    prefill_busy_threshold_frac: 0.5
"#,
    )
    .unwrap();
    let config = KvRouterConfig {
        router_policy_config: Some(path.display().to_string()),
        ..KvRouterConfig::default()
    };
    let mut router = OfflineReplayRouter::new(&queueing_args(), Some(config), None, 1).unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!(router.profile.class(0).queue_policy, RouterQueuePolicy::Edf);

    router
        .on_request_arrival(&request(1, 1), None, 0.0)
        .unwrap();
    // Each class due time counts from the virtual arrival, so later arrivals keep their
    // order; soft and strict priority do not move them ahead.
    for (uuid, priority, strict_priority, now_ms) in
        [(2, 0, 0, 10.0), (3, 1_000_000, 9, 20.0), (4, 0, 0, 30.0)]
    {
        router
            .on_request_arrival(
                &request_with_priorities(uuid, uuid as u32, 64, priority, strict_priority),
                None,
                now_ms,
            )
            .unwrap();
    }
    let pending = router
        .debug_snapshot(30.0)
        .pending
        .into_iter()
        .map(|request| request.uuid.as_u128())
        .collect::<Vec<_>>();
    assert_eq!(pending, [2, 3, 4]);

    // A passed class budget neither rejects nor delays a queued request.
    let admitted = router
        .on_request_completed(Uuid::from_u128(1), 10_000.0)
        .unwrap();
    assert_eq!(admitted_uuids(admitted), [Uuid::from_u128(2)]);
    assert_eq!(router.pending_count(), 2);
}

#[test]
fn test_scaled_down_router_matches_fresh_single_worker_queueing() {
    let mut fresh =
        OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
            .unwrap();
    fresh.on_request_arrival(&request(1, 7), None, 0.0).unwrap();
    fresh.on_request_arrival(&request(2, 8), None, 0.0).unwrap();

    let mut scaled =
        OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 2)
            .unwrap();
    scaled.remove_worker(1).unwrap();
    scaled
        .on_request_arrival(&request(1, 7), None, 0.0)
        .unwrap();
    scaled
        .on_request_arrival(&request(2, 8), None, 0.0)
        .unwrap();

    assert_eq!(scaled.pending_count(), fresh.pending_count());
    assert_eq!(
        scaled
            .debug_snapshot(0.0)
            .pending
            .into_iter()
            .map(|request| request.uuid)
            .collect::<Vec<_>>(),
        fresh
            .debug_snapshot(0.0)
            .pending
            .into_iter()
            .map(|request| request.uuid)
            .collect::<Vec<_>>()
    );
}

#[test]
fn test_router_can_scale_from_zero_workers() {
    let mut router =
        OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
            .unwrap();

    router.remove_worker(0).unwrap();
    router.add_worker(3, false).unwrap();

    let effects = router
        .on_request_arrival(&request(1, 7), None, 0.0)
        .unwrap();
    assert_eq!(
        effects.admissions,
        vec![WorkerAdmission {
            uuid: Uuid::from_u128(1),
            worker_idx: 3,
            overlap_blocks: 0,
            best_available_overlap_blocks: 0,
            isl_blocks: 1,
            kv_fetch_source: None,
        }]
    );
}

#[test]
fn cache_telemetry_excludes_removed_workers() {
    let mut router =
        OfflineReplayRouter::new(&replay_args(), Some(router_config()), None, 2).unwrap();
    let target = request(1, 7);
    let hashes = ReplayRequestHashes::from_tokens(&target.tokens, router.block_size);
    router
        .on_kv_events(vec![store_event(
            1,
            1,
            hashes.local_block_hashes[0],
            StorageTier::Device,
        )])
        .unwrap();
    router.remove_worker(1).unwrap();

    let effects = router
        .on_request_arrival(&target, Some(hashes), 0.0)
        .unwrap();
    assert_eq!(effects.admissions.len(), 1);
    assert_eq!(effects.admissions[0].worker_idx, 0);
    assert_eq!(effects.admissions[0].overlap_blocks, 0);
    assert_eq!(effects.admissions[0].best_available_overlap_blocks, 0);
}

#[test]
fn finalized_worker_removal_drops_retained_topology_and_cache_state() {
    let mut router =
        OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
            .unwrap();
    let target = request(1, 7);
    let hashes = ReplayRequestHashes::from_tokens(&target.tokens, router.block_size);
    router
        .on_kv_events(vec![store_event(
            0,
            1,
            hashes.local_block_hashes[0],
            StorageTier::Device,
        )])
        .unwrap();
    assert_eq!(router.debug_snapshot(0.0).indexer.total_cached_blocks, 1);

    router.remove_worker(0).unwrap();
    router.finalize_worker_removal(0).unwrap();
    let snapshot = router.debug_snapshot(0.0);
    assert!(snapshot.active_blocks_by_worker.is_empty());
    assert!(snapshot.indexer.cached_blocks_by_worker.is_empty());
    router.add_worker(0, false).unwrap();
}

#[test]
fn test_add_worker_preserves_draining_worker_state() {
    let mut router =
        OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 2)
            .unwrap();

    router
        .on_request_arrival(&request(1, 7), None, 0.0)
        .unwrap();
    router
        .on_request_arrival(&request(2, 8), None, 0.0)
        .unwrap();
    assert_eq!(
        router.debug_snapshot(0.0).active_tokens_by_worker,
        vec![(0, 64), (1, 64)]
    );

    router.remove_worker(1).unwrap();
    router.add_worker(2, false).unwrap();

    assert_eq!(
        router.debug_snapshot(0.0).active_tokens_by_worker,
        vec![(0, 64), (1, 64), (2, 0)]
    );
}

#[test]
fn test_readding_removed_worker_reuses_slot_state() {
    let mut router =
        OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
            .unwrap();

    router
        .on_request_arrival(&request(1, 7), None, 0.0)
        .unwrap();
    router.remove_worker(0).unwrap();
    router.add_worker(0, false).unwrap();

    assert_eq!(
        router.debug_snapshot(0.0).active_tokens_by_worker,
        vec![(0, 64)]
    );
}

#[test]
fn test_topology_change_drains_pending_after_scale_up() {
    let mut router =
        OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
            .unwrap();

    router
        .on_request_arrival(&request(1, 7), None, 0.0)
        .unwrap();
    router
        .on_request_arrival(&request(2, 8), None, 0.0)
        .unwrap();
    assert_eq!(router.pending_count(), 1);

    router.add_worker(1, false).unwrap();
    let effects = router.on_topology_changed(0.0).unwrap();

    assert_eq!(
        effects.admissions,
        vec![WorkerAdmission {
            uuid: Uuid::from_u128(2),
            worker_idx: 1,
            overlap_blocks: 0,
            best_available_overlap_blocks: 0,
            isl_blocks: 1,
            kv_fetch_source: None,
        }]
    );
    assert_eq!(router.pending_count(), 0);
    assert_eq!(
        router.debug_snapshot(0.0).active_tokens_by_worker,
        vec![(0, 64), (1, 64)]
    );
}

#[test]
fn no_workers_preserves_pending_requests_during_completion_drain() {
    let mut router =
        OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
            .unwrap();

    router
        .on_request_arrival(&request(1, 7), None, 0.0)
        .unwrap();
    router
        .on_request_arrival(&request(2, 8), None, 0.0)
        .unwrap();
    assert_eq!(router.pending_count(), 1);

    router.remove_worker(0).unwrap();
    let effects = router
        .on_request_completed(Uuid::from_u128(1), 0.0)
        .unwrap();

    assert!(effects.admissions.is_empty());
    assert_eq!(router.pending_count(), 1);
    assert_eq!(
        router.debug_snapshot(0.0).pending[0].uuid,
        Uuid::from_u128(2)
    );
}

fn admitted_uuids(effects: super::RouterEffects) -> Vec<Uuid> {
    effects
        .admissions
        .iter()
        .map(|admission| admission.uuid)
        .collect()
}

#[test]
fn lagged_kv_events_stay_invisible_to_routing_until_due() {
    let mut router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
    router.set_kv_event_lag_ms(50.0).unwrap();
    let first = request(1, 7);
    let hashes = ReplayRequestHashes::from_tokens(&first.tokens, router.block_size);
    router
        .on_kv_events_at(
            vec![store_event(
                0,
                1,
                hashes.local_block_hashes[0],
                StorageTier::Device,
            )],
            0.0,
        )
        .unwrap();

    let hidden = router
        .on_request_arrival(&first, Some(hashes.clone()), 49.0)
        .unwrap();
    assert_eq!(hidden.admissions[0].best_available_overlap_blocks, 0);
    let visible = router
        .on_request_arrival(&request(2, 7), Some(hashes), 50.0)
        .unwrap();
    assert_eq!(visible.admissions[0].best_available_overlap_blocks, 1);
}

#[test]
fn completions_stay_immediate_under_kv_event_lag() {
    let mut router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
    router.set_kv_event_lag_ms(50.0).unwrap();
    router
        .on_request_arrival(&request(1, 7), None, 0.0)
        .unwrap();
    let admitted = router.debug_snapshot(0.0);
    assert_eq!(admitted.active_tokens_by_worker, vec![(0, 64)]);
    assert_ne!(admitted.active_blocks_by_worker, vec![(0, 0)]);

    router
        .on_prefill_completed(Uuid::from_u128(1), 10.0)
        .unwrap();
    assert_eq!(
        router.debug_snapshot(10.0).active_tokens_by_worker,
        vec![(0, 0)]
    );
    router
        .on_request_completed(Uuid::from_u128(1), 20.0)
        .unwrap();
    assert_eq!(
        router.debug_snapshot(20.0).active_blocks_by_worker,
        vec![(0, 0)]
    );

    let mut router =
        OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
            .unwrap();
    router.set_kv_event_lag_ms(50.0).unwrap();
    router
        .on_request_arrival(&request(1, 7), None, 0.0)
        .unwrap();
    router
        .on_request_arrival(&request(2, 8), None, 0.0)
        .unwrap();
    assert_eq!(router.pending_count(), 1);

    let released = router
        .on_request_completed(Uuid::from_u128(1), 10.0)
        .unwrap();
    assert_eq!(admitted_uuids(released), vec![Uuid::from_u128(2)]);
    assert_eq!(router.pending_count(), 0);
}

#[test]
fn completion_drain_applies_due_kv_events_first() {
    let mut router =
        OfflineReplayRouter::new(&queueing_args(), Some(queueing_router_config()), None, 1)
            .unwrap();
    router.set_kv_event_lag_ms(50.0).unwrap();
    router
        .on_request_arrival(&request(1, 7), None, 0.0)
        .unwrap();
    router
        .on_request_arrival(&request(2, 8), None, 0.0)
        .unwrap();
    router
        .on_kv_events_at(vec![store_event(0, 1, 11, StorageTier::Device)], 0.0)
        .unwrap();
    router
        .on_kv_events_at(vec![store_event(0, 2, 12, StorageTier::Device)], 20.0)
        .unwrap();
    assert_eq!(router.debug_snapshot(20.0).indexer.total_cached_blocks, 0);

    // The batch due at 50 ms lands before the drain at 60 ms; the batch due at 70 ms does not.
    let released = router
        .on_request_completed(Uuid::from_u128(1), 60.0)
        .unwrap();
    assert_eq!(admitted_uuids(released), vec![Uuid::from_u128(2)]);
    assert_eq!(router.debug_snapshot(60.0).indexer.total_cached_blocks, 1);
}

#[test]
fn finalized_worker_removal_drops_its_lagged_kv_events() {
    let mut router = OfflineReplayRouter::new(&replay_args(), None, None, 2).unwrap();
    router.set_kv_event_lag_ms(50.0).unwrap();
    router
        .on_kv_events_at(
            vec![
                store_event(0, 1, 11, StorageTier::Device),
                store_event(1, 2, 12, StorageTier::Device),
            ],
            0.0,
        )
        .unwrap();
    router.remove_worker(1).unwrap();
    router.finalize_worker_removal(1).unwrap();

    router.on_topology_changed(50.0).unwrap();
    assert_eq!(
        router.debug_snapshot(50.0).indexer.cached_blocks_by_worker,
        vec![(0, 1)]
    );
}

#[test]
fn kv_event_lag_is_validated() {
    let mut router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
    assert!(router.set_kv_event_lag_ms(-1.0).is_err());
    assert!(router.set_kv_event_lag_ms(f64::NAN).is_err());
}

fn session_router_config() -> KvRouterConfig {
    KvRouterConfig {
        enable_session_prefix_index: true,
        ..Default::default()
    }
}

fn session_store(worker: u64, rank: u32, hash: u64, local: u64, session: &str) -> RouterEvent {
    let mut event = store_event_for_rank(worker, rank, hash, local, StorageTier::Device);
    event.session_id = Some(session.to_owned());
    event
}

fn session_lineage(
    router: &OfflineReplayRouter,
    session: &str,
    worker: u64,
    rank: u32,
) -> Vec<Vec<u64>> {
    let mut paths = router
        .indexer
        .session_prefix_index
        .as_ref()
        .unwrap()
        .get_session_block_lineage(session, WorkerWithDpRank::new(worker, rank), None)
        .unwrap()
        .into_iter()
        .map(|path| path.into_iter().map(|hash| hash.0).collect())
        .collect::<Vec<Vec<u64>>>();
    paths.sort();
    paths
}

fn session_remove(worker: u64, rank: u32, hashes: Vec<u64>) -> RouterEvent {
    RouterEvent::new(
        worker,
        KvCacheEvent {
            event_id: 100,
            dp_rank: rank,
            data: KvCacheEventData::Removed(dynamo_kv_events::event::KvCacheRemoveData {
                block_hashes: hashes.into_iter().map(ExternalSequenceBlockHash).collect(),
            }),
        },
    )
}

#[test]
fn session_prefix_is_opt_in_and_requires_local_kv_events() {
    let router = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
    assert!(router.indexer.session_prefix_index.is_none());
    for config in [
        KvRouterConfig {
            use_kv_events: false,
            ..session_router_config()
        },
        KvRouterConfig {
            use_remote_indexer: true,
            ..session_router_config()
        },
    ] {
        assert!(OfflineReplayRouter::new(&replay_args(), Some(config), None, 1).is_err());
    }
}

#[test]
fn session_prefix_stores_removes_and_clears_are_worker_rank_scoped() {
    let mut args = replay_args();
    args.dp_size = 2;
    let mut router =
        OfflineReplayRouter::new(&args, Some(session_router_config()), None, 2).unwrap();
    let root = session_store(0, 0, 11, 1, "a");
    let mut child = session_store(0, 0, 12, 2, "a");
    let KvCacheEventData::Stored(stored) = &mut child.event.data else {
        unreachable!()
    };
    stored.parent_hash = Some(ExternalSequenceBlockHash(11));
    router
        .on_kv_events(vec![
            root,
            child,
            session_store(0, 1, 11, 1, "a"),
            session_store(1, 0, 11, 1, "b"),
        ])
        .unwrap();
    assert_eq!(session_lineage(&router, "a", 0, 0), vec![vec![11, 12]]);
    router
        .on_kv_events(vec![session_remove(0, 0, vec![12])])
        .unwrap();
    assert_eq!(session_lineage(&router, "a", 0, 0), vec![vec![11]]);
    router
        .on_kv_events(vec![RouterEvent::new(
            0,
            KvCacheEvent {
                event_id: 101,
                dp_rank: 0,
                data: KvCacheEventData::Cleared,
            },
        )])
        .unwrap();
    assert!(session_lineage(&router, "a", 0, 0).is_empty());
    assert_eq!(session_lineage(&router, "a", 0, 1), vec![vec![11]]);
    assert_eq!(session_lineage(&router, "b", 1, 0), vec![vec![11]]);
    router.remove_worker(0).unwrap();
    router.finalize_worker_removal(0).unwrap();
    assert!(session_lineage(&router, "a", 0, 1).is_empty());
    assert_eq!(session_lineage(&router, "b", 1, 0), vec![vec![11]]);
}

#[test]
fn session_prefix_ignores_unattributed_and_lower_tier_stores() {
    let mut router =
        OfflineReplayRouter::new(&replay_args(), Some(session_router_config()), None, 1).unwrap();
    let mut host = session_store(0, 0, 12, 2, "a");
    host.storage_tier = StorageTier::HostPinned;
    router
        .on_kv_events(vec![store_event(0, 11, 1, StorageTier::Device), host])
        .unwrap();
    assert_eq!(
        router
            .indexer
            .session_prefix_index
            .as_ref()
            .unwrap()
            .session_count(),
        0
    );
    // A host-only match must not create a G1 session frontier.
    let hashes = ReplayRequestHashes {
        local_block_hashes: vec![2],
        sequence_hashes: vec![12],
    };
    router
        .on_request_arrival_for_session(&request(1, 7), Some(hashes), Some("a".into()), 0.0)
        .unwrap();
    assert!(session_lineage(&router, "a", 0, 0).is_empty());
}

#[test]
fn session_prefix_does_not_apply_a_physically_rejected_store() {
    let mut router =
        OfflineReplayRouter::new(&replay_args(), Some(session_router_config()), None, 1).unwrap();
    let mut child = session_store(0, 0, 12, 2, "a");
    let KvCacheEventData::Stored(stored) = &mut child.event.data else {
        unreachable!()
    };
    stored.parent_hash = Some(ExternalSequenceBlockHash(11));
    assert!(router.on_kv_events(vec![child]).is_err());
    assert_eq!(
        router
            .indexer
            .session_prefix_index
            .as_ref()
            .unwrap()
            .node_count(),
        0
    );
}

#[test]
fn session_prefix_route_match_uses_device_hashes_not_active_tracking_hashes() {
    for track_active in [true, false] {
        let config = KvRouterConfig {
            router_track_active_blocks: track_active,
            router_assume_kv_reuse: false,
            ..session_router_config()
        };
        let mut router = OfflineReplayRouter::new(&replay_args(), Some(config), None, 2).unwrap();
        router
            .on_kv_events(vec![session_store(1, 0, 11, 1, "producer")])
            .unwrap();
        let hashes = ReplayRequestHashes {
            local_block_hashes: vec![1],
            sequence_hashes: vec![999],
        };
        let effects = router
            .on_request_arrival_for_session(
                &request(1, 7),
                Some(hashes),
                Some("consumer".into()),
                0.0,
            )
            .unwrap();
        assert_eq!(effects.admissions[0].worker_idx, 1);
        assert_eq!(session_lineage(&router, "consumer", 1, 0), vec![vec![11]]);
        assert!(session_lineage(&router, "consumer", 0, 0).is_empty());
    }
}

#[test]
fn session_prefix_queued_match_rechecks_residency_at_admission() {
    let config = KvRouterConfig {
        enable_session_prefix_index: true,
        ..queueing_router_config()
    };
    let mut router = OfflineReplayRouter::new(&queueing_args(), Some(config), None, 1).unwrap();
    router
        .on_request_arrival(&request(1, 7), None, 0.0)
        .unwrap();
    router
        .on_kv_events(vec![session_store(0, 0, 11, 1, "producer")])
        .unwrap();
    let hashes = ReplayRequestHashes {
        local_block_hashes: vec![1],
        sequence_hashes: vec![11],
    };
    let effects = router
        .on_request_arrival_for_session(&request(2, 8), Some(hashes), Some("consumer".into()), 0.0)
        .unwrap();
    assert!(effects.admissions.is_empty());
    assert!(session_lineage(&router, "consumer", 0, 0).is_empty());
    router
        .on_kv_events(vec![session_remove(0, 0, vec![11])])
        .unwrap();
    let effects = router
        .on_request_completed(Uuid::from_u128(1), 10.0)
        .unwrap();
    assert_eq!(effects.admissions.len(), 1);
    assert!(session_lineage(&router, "consumer", 0, 0).is_empty());
}

#[test]
fn session_prefix_respects_virtual_event_lag_and_worker_removal() {
    let mut router =
        OfflineReplayRouter::new(&replay_args(), Some(session_router_config()), None, 2).unwrap();
    router.set_kv_event_lag_ms(50.0).unwrap();
    router
        .on_kv_events_at(
            vec![
                session_store(0, 0, 11, 1, "a"),
                session_store(1, 0, 11, 1, "b"),
            ],
            0.0,
        )
        .unwrap();
    assert!(session_lineage(&router, "a", 0, 0).is_empty());
    router.remove_worker(1).unwrap();
    router.finalize_worker_removal(1).unwrap();
    router.on_topology_changed(50.0).unwrap();
    assert_eq!(session_lineage(&router, "a", 0, 0), vec![vec![11]]);
    assert!(session_lineage(&router, "b", 1, 0).is_empty());
}

#[test]
fn session_prefix_materialized_requests_preserve_placement() {
    let target = request(1, 7);
    let local = compute_block_hash_for_seq(&target.tokens, 64, BlockHashOptions::default())[0].0;
    let mut baseline = OfflineReplayRouter::new(&replay_args(), None, None, 1).unwrap();
    let mut tracked =
        OfflineReplayRouter::new(&replay_args(), Some(session_router_config()), None, 1).unwrap();
    for router in [&mut baseline, &mut tracked] {
        router
            .on_kv_events(vec![session_store(0, 0, 11, local, "producer")])
            .unwrap();
    }
    let before = baseline
        .on_request_arrival_for_session(&target, None, Some("consumer".into()), 0.0)
        .unwrap();
    let after = tracked
        .on_request_arrival_for_session(&target, None, Some("consumer".into()), 0.0)
        .unwrap();
    assert_eq!(before.admissions, after.admissions);
    assert_eq!(session_lineage(&tracked, "consumer", 0, 0), vec![vec![11]]);
}

#[test]
fn session_prefix_incomplete_attribution_does_not_fail_physical_routing() {
    let mut router =
        OfflineReplayRouter::new(&replay_args(), Some(session_router_config()), None, 1).unwrap();
    let mut child = session_store(0, 0, 12, 2, "a");
    let KvCacheEventData::Stored(stored) = &mut child.event.data else {
        unreachable!()
    };
    stored.parent_hash = Some(ExternalSequenceBlockHash(11));
    // The physical parent is known, but its store had no session attribution.
    router
        .on_kv_events(vec![store_event(0, 11, 1, StorageTier::Device), child])
        .unwrap();
    let details = router
        .indexer
        .find_matches_for_hashes(vec![LocalBlockHash(1), LocalBlockHash(2)]);
    assert_eq!(
        details.device.last_matched_hashes[&WorkerWithDpRank::new(0, 0)],
        ExternalSequenceBlockHash(12)
    );
}

fn worker_topology(worker_id: usize, dp_size: u32, router_hint: bool) -> WorkerTopology {
    let dp_size = dp_size as usize;
    WorkerTopology {
        worker_id,
        scheduler_ids: (worker_id * dp_size..(worker_id + 1) * dp_size).collect(),
        router_hint,
    }
}

pub(super) fn topology(workers: usize, dp_size: u32, router_hint: bool) -> Vec<WorkerTopology> {
    (0..workers)
        .map(|worker_id| worker_topology(worker_id, dp_size, router_hint))
        .collect()
}

/// `config` with the `kv_fetch` hint policy listed for every role. The default policy
/// sends no KV fetch hints, as in the live router.
pub(super) fn with_kv_fetch_hints(config: KvRouterConfig) -> KvRouterConfig {
    KvRouterConfig {
        router_policy_config: Some(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/src/replay/offline/extensions/kv_router/testdata/kv_fetch_policy.yaml"
            )
            .to_string(),
        ),
        ..config
    }
}

fn kv_fetch_placement(
    args: &MockerConfig,
    config: KvRouterConfig,
    workers: usize,
    router_hint: bool,
) -> KvRouterPlacement {
    seeded_placement(args, with_kv_fetch_hints(config), workers, router_hint)
}

fn seeded_placement(
    args: &MockerConfig,
    config: KvRouterConfig,
    workers: usize,
    router_hint: bool,
) -> KvRouterPlacement {
    let topology = topology(workers, args.dp_size.max(1), router_hint);
    KvRouterPlacement::new_with_selector_seed(
        args,
        Some(config),
        None,
        &topology,
        Some(0),
        WorkerType::Aggregated,
        None,
    )
    .unwrap()
}

fn assert_fetches_from_a_peer(placement: &Placement) {
    assert_ne!(
        placement
            .kv_hints
            .map(|hints| hints.fetch.source_scheduler_id),
        Some(placement.scheduler_id)
    );
}

pub(super) fn place_now(
    placement: &mut KvRouterPlacement,
    request: &DirectRequest,
    now_ms: f64,
) -> Placement {
    match placement
        .place(request, KvReplayMetadata::default(), None, now_ms)
        .unwrap()
        .decision
    {
        PlacementDecision::Immediate(placement) => {
            assert_fetches_from_a_peer(&placement);
            placement
        }
        PlacementDecision::Queued => panic!("the request was queued"),
    }
}

pub(super) fn fetch_hint(source_scheduler_id: usize) -> Option<KvHints> {
    Some(KvHints {
        fetch: KvFetchAction {
            source_scheduler_id,
        },
    })
}

/// The 8-block prompt whose prefix the KV fetch tests look for.
pub(super) fn kv_fetch_target(uuid: u128) -> DirectRequest {
    request_with_priorities(uuid, 7, 512, 0, 0)
}

fn kv_fetch_target_hashes() -> Vec<LocalBlockHash> {
    compute_block_hash_for_seq(&kv_fetch_target(0).tokens, 64, BlockHashOptions::default())
}

/// Worker `worker_id`, rank `dp_rank`, holds the whole target prompt in `tier`.
fn target_prefix(worker_id: WorkerId, dp_rank: u32, tier: StorageTier) -> RouterEvent {
    let mut event = prompt_store_event(worker_id, 2, &kv_fetch_target_hashes(), tier);
    event.event.dp_rank = dp_rank;
    event
}

pub(super) fn target_prefix_in_g2(worker_id: WorkerId, dp_rank: u32) -> RouterEvent {
    target_prefix(worker_id, dp_rank, StorageTier::HostPinned)
}

/// Places a request of `input_tokens` on worker `worker_id`, rank `dp_rank`,
/// where its first block is cached in G1.
fn load_worker(
    placement: &mut KvRouterPlacement,
    worker_id: WorkerId,
    dp_rank: u32,
    input_tokens: usize,
) {
    let request = request_with_priorities(100, 9, input_tokens, 0, 0);
    let first_block =
        compute_block_hash_for_seq(&request.tokens, 64, BlockHashOptions::default())[0];
    placement
        .router
        .on_kv_events(vec![store_event_for_rank(
            worker_id,
            dp_rank,
            1,
            first_block.0,
            StorageTier::Device,
        )])
        .unwrap();
    let scheduler_id = (worker_id * placement.router.dp_size as u64 + dp_rank as u64) as usize;
    assert_eq!(
        place_now(placement, &request, 0.0).scheduler_id,
        scheduler_id
    );
}

/// Loads worker 1, rank `dp_rank`, with a 16-block request. Its prefill
/// load outweighs that rank's G2 credit for the target, so the selector
/// sends the target elsewhere.
pub(super) fn occupy_worker_1(placement: &mut KvRouterPlacement, dp_rank: u32) {
    load_worker(placement, 1, dp_rank, 1024);
}

#[test]
fn kv_fetch_hints_need_a_hint_capable_target_and_holder() {
    // `router_hint` of (target worker 0, holder worker 1), whether the role lists
    // `kv_fetch`, whether lookups retain the chain, and the target's hint. As in the
    // live router, the default policy sends no KV fetch hint.
    for (router_hint, kv_fetch, retained, hint) in [
        ((true, true), true, true, fetch_hint(1)),
        ((true, true), false, false, None),
        ((false, false), true, false, None),
        ((false, true), true, true, None),
        ((true, false), true, true, None),
    ] {
        let topology = [
            worker_topology(0, 1, router_hint.0),
            worker_topology(1, 1, router_hint.1),
        ];
        let mut placement = KvRouterPlacement::new_with_selector_seed(
            &replay_args(),
            Some(if kv_fetch {
                with_kv_fetch_hints(router_config())
            } else {
                router_config()
            }),
            None,
            &topology,
            Some(0),
            WorkerType::Aggregated,
            None,
        )
        .unwrap();
        occupy_worker_1(&mut placement, 0);
        placement
            .router
            .on_kv_events(vec![target_prefix_in_g2(1, 0)])
            .unwrap();
        let target = kv_fetch_target(1);

        // Every lookup sees worker 1's G2 prefix.
        let pending = placement
            .router
            .build_pending_request(&target, target.max_output_tokens, None, None)
            .unwrap();
        assert_eq!(
            pending
                .overlap
                .tier_overlap_blocks
                .host_pinned
                .get(&WorkerWithDpRank::new(1, 0)),
            Some(&8)
        );
        assert_eq!(
            placement.router.indexer.retain_kv_transfer_chain, retained,
            "{router_hint:?} {kv_fetch}"
        );
        assert_eq!(
            pending.kv_transfer_candidates.is_some(),
            retained,
            "{router_hint:?} {kv_fetch}"
        );
        let placed = place_now(&mut placement, &target, 0.0);
        assert_eq!(
            (placed.scheduler_id, placed.kv_hints),
            (0, hint),
            "{router_hint:?} {kv_fetch}"
        );
    }
}

#[test]
fn a_configured_kv_fetch_policy_starts_the_index_it_needs() {
    // Overlap credit 0 zeroes every inherited cache weight, so the selection reads
    // no KV index. As in production, the listed `kv_fetch` still starts one: the
    // selection follows load and the idle target fetches from the busy holder.
    let config = KvRouterConfig {
        overlap_score_credit: 0.0,
        ..router_config()
    };
    let mut placement = kv_fetch_placement(&replay_args(), config, 2, true);
    assert!(placement.router.indexer.retain_kv_transfer_chain);
    let busy = place_now(
        &mut placement,
        &request_with_priorities(100, 9, 1024, 0, 0),
        0.0,
    )
    .scheduler_id;
    placement
        .router
        .on_kv_events(vec![target_prefix_in_g2(busy as WorkerId, 0)])
        .unwrap();
    let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
    assert_eq!(
        (placed.scheduler_id, placed.kv_hints),
        (1 - busy, fetch_hint(busy))
    );
}

#[test]
fn default_kv_fetch_of_kvcr_sends_hints_without_copy_credit() {
    // With `shared_cache_multiplier: 0` the `kvcr` selection reads no copy sources.
    // Its default `kv_fetch` still sends the selected worker a fetch; `hints: []`
    // turns that off.
    for (hints, hint) in [("", fetch_hint(1)), ("    hints: []\n", None)] {
        let policy = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            policy.path(),
            format!(
                "worker_selection:\n  aggregated:\n    type: kvcr\n    parameters: {{shared_cache_multiplier: 0.0}}\n{hints}"
            ),
        )
        .unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(policy.path().display().to_string()),
            ..router_config()
        };
        let mut placement = seeded_placement(&replay_args(), config, 2, true);
        occupy_worker_1(&mut placement, 0);
        placement
            .router
            .on_kv_events(vec![target_prefix_in_g2(1, 0)])
            .unwrap();
        let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
        assert_eq!(
            (placed.scheduler_id, placed.kv_hints),
            (0, hint),
            "hints {hints:?}"
        );
    }
}

#[test]
fn replay_rejects_the_roles_the_live_router_rejects() {
    // A listed `kv_fetch` over an index that retains no chain (approximate, remote
    // or predict-on-route), and a `kvcr` selection whose copies no hint policy sends.
    let unsent_copies = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        unsent_copies.path(),
        "worker_selection:\n  aggregated:\n    type: kvcr\n    parameters: {shared_cache_multiplier: 0.5}\n    hints: []\n",
    )
    .unwrap();
    use dynamo_kv_router::plugins::host::PluginConfigError;
    let no_chain = |config| (with_kv_fetch_hints(config), true);
    for (case, (config, copy_sources_unavailable)) in [
        no_chain(KvRouterConfig {
            use_kv_events: false,
            ..router_config()
        }),
        no_chain(KvRouterConfig {
            use_remote_indexer: true,
            ..router_config()
        }),
        no_chain(KvRouterConfig {
            router_predicted_ttl_secs: Some(1.0),
            ..router_config()
        }),
        (
            KvRouterConfig {
                router_policy_config: Some(unsent_copies.path().display().to_string()),
                ..router_config()
            },
            false,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let Err(error) = KvRouterPlacement::new_with_selector_seed(
            &replay_args(),
            Some(config),
            None,
            &topology(2, 1, true),
            Some(0),
            WorkerType::Aggregated,
            None,
        ) else {
            panic!("case {case} was accepted")
        };
        let expected = match error.downcast_ref::<PluginConfigError>() {
            Some(PluginConfigError::CopySourcesUnavailable { .. }) => copy_sources_unavailable,
            Some(PluginConfigError::UnsentCopies { .. }) => !copy_sources_unavailable,
            _ => false,
        };
        assert!(expected, "case {case}: {error}");
    }
}

/// A router config written with the `KvRouterConfig` JSON names the router
/// simulation adapter sends to replay.
fn router_config_json(value: Value) -> KvRouterConfig {
    serde_json::from_value(value).unwrap()
}

#[rstest::rstest]
#[case::kv_events(true, 512)]
#[case::approximate(false, 0)]
fn engine_kv_events_reach_only_an_event_driven_index(
    #[case] use_kv_events: bool,
    #[case] overlap_tokens: usize,
) {
    let config = router_config_json(serde_json::json!({ "use_kv_events": use_kv_events }));
    let mut placement = seeded_placement(&replay_args(), config, 2, false);
    PlacementPolicy::<DirectRequest>::observe(
        &mut placement,
        RouterEventBatch(vec![target_prefix(1, 0, StorageTier::Device)]),
        0.0,
    )
    .unwrap();
    let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
    assert_eq!(placed.reported_overlap_tokens, overlap_tokens);
}

#[test]
fn approximate_index_expires_routing_decisions_after_router_ttl() {
    let config = router_config_json(serde_json::json!({
        "use_kv_events": false,
        "router_ttl_secs": 1.0,
    }));
    let mut placement = seeded_placement(&replay_args(), config, 2, false);
    let cached_blocks = |placement: &mut KvRouterPlacement, now_ms: f64| {
        placement.router.apply_due_kv_events(now_ms).unwrap();
        placement
            .router
            .indexer
            .debug_snapshot()
            .total_cached_blocks
    };

    let first = place_now(&mut placement, &kv_fetch_target(1), 0.0);
    assert_eq!(first.reported_overlap_tokens, 0);
    PlacementPolicy::<DirectRequest>::request_terminal(&mut placement, Uuid::from_u128(1), 1.0)
        .unwrap();
    // A repeat inside the TTL hits the decision the router recorded, and
    // restarts the TTL of its blocks.
    let repeat = place_now(&mut placement, &kv_fetch_target(2), 900.0);
    assert_eq!(
        (repeat.scheduler_id, repeat.reported_overlap_tokens),
        (first.scheduler_id, 512)
    );
    PlacementPolicy::<DirectRequest>::request_terminal(&mut placement, Uuid::from_u128(2), 901.0)
        .unwrap();
    assert_eq!(cached_blocks(&mut placement, 1_850.0), 8);
    assert_eq!(cached_blocks(&mut placement, 1_950.0), 0);
    let expired = place_now(&mut placement, &kv_fetch_target(3), 1_950.0);
    assert_eq!(expired.reported_overlap_tokens, 0);
}

#[test]
fn approximate_index_rejects_the_lru_cache_policy() {
    let config = KvRouterConfig {
        use_kv_events: false,
        router_approximate_cache_policy: ApproximateCachePolicyKind::Lru,
        ..KvRouterConfig::default()
    };
    let Err(error) = KvRouterPlacement::new_with_selector_seed(
        &replay_args(),
        Some(config),
        None,
        &topology(2, 1, false),
        Some(0),
        WorkerType::Aggregated,
        None,
    ) else {
        panic!("offline replay accepted the lru approximate cache policy");
    };
    assert!(
        format!("{error:#}").contains("ttl retention, not lru"),
        "{error:#}"
    );
}

/// A removed worker's decision timers go with it, as in production, so their
/// expiry does not re-create the worker in the index.
#[test]
fn approximate_index_drops_a_removed_workers_timers() {
    let config = router_config_json(serde_json::json!({
        "use_kv_events": false,
        "router_ttl_secs": 1.0,
    }));
    let mut placement = seeded_placement(&replay_args(), config, 2, false);
    let worker = place_now(&mut placement, &kv_fetch_target(1), 0.0).scheduler_id;
    PlacementPolicy::<DirectRequest>::request_terminal(&mut placement, Uuid::from_u128(1), 1.0)
        .unwrap();
    let indexed_workers =
        |placement: &KvRouterPlacement| placement.router.indexer.tree.get_workers();
    assert!(indexed_workers(&placement).contains(&(worker as WorkerId)));
    placement.router.remove_worker(worker).unwrap();
    placement.router.finalize_worker_removal(worker).unwrap();
    placement.router.apply_due_kv_events(2_000.0).unwrap();
    assert!(!indexed_workers(&placement).contains(&(worker as WorkerId)));
}

/// Queues the target while both workers are busy and worker 1 holds its
/// prefix in G2, or with `cache_owner` in its KVCR-owned memory.
fn queue_kv_fetch_target(cache_owner: bool) -> KvRouterPlacement {
    let mut args = queueing_args();
    if cache_owner {
        args.engine.kvcr = Some(
            serde_json::from_value(serde_json::json!({"local_g2": {"num_blocks": 8}})).unwrap(),
        );
    }
    let mut placement = kv_fetch_placement(&args, queueing_router_config(), 2, true);
    occupy_worker_1(&mut placement, 0);
    let worker_0_request = request_with_priorities(101, 8, 512, 0, 0);
    assert_eq!(
        place_now(&mut placement, &worker_0_request, 0.0).scheduler_id,
        0
    );
    let holder = target_prefix_in_g2(1, 0);
    placement
        .router
        .on_kv_events(vec![if cache_owner {
            cache_owned(holder)
        } else {
            holder
        }])
        .unwrap();
    let effects = placement
        .place(&kv_fetch_target(1), KvReplayMetadata::default(), None, 0.0)
        .unwrap();
    assert!(matches!(effects.decision, PlacementDecision::Queued));
    placement
}

/// Completes worker 0's request and returns the admitted target.
fn admit_queued_kv_fetch_target(placement: &mut KvRouterPlacement) -> Placement {
    let released =
        PlacementPolicy::<DirectRequest>::request_terminal(placement, Uuid::from_u128(101), 10.0)
            .unwrap();
    assert_eq!(released.len(), 1);
    assert_eq!(released[0].request_id, Uuid::from_u128(1));
    assert_fetches_from_a_peer(&released[0]);
    released[0]
}

#[test]
fn queued_request_gets_kv_fetch_hint_at_admission() {
    for cache_owner in [false, true] {
        let mut placement = queue_kv_fetch_target(cache_owner);
        let admitted = admit_queued_kv_fetch_target(&mut placement);
        assert_eq!(
            (admitted.scheduler_id, admitted.kv_hints),
            (0, fetch_hint(1)),
            "cache owner {cache_owner}"
        );
    }
}

#[test]
fn queued_request_gets_no_kv_fetch_hint_after_holder_drains() {
    for cache_owner in [false, true] {
        let mut placement = queue_kv_fetch_target(cache_owner);
        // Candidates date from arrival and still name the holder; eligibility is
        // checked at admission.
        let queued_holders = placement
            .router
            .pending
            .entries()
            .flat_map(|entry| entry.payload().kv_transfer_candidates.iter())
            .flat_map(|candidates| candidates.owner_prefix_blocks.iter())
            .map(|&(source, _)| source)
            .collect::<Vec<_>>();
        let owners = queued_holders
            .iter()
            .filter(|holder| matches!(holder, KvTransferCandidateSource::CacheOwner(_)))
            .count();
        assert_eq!(owners, usize::from(cache_owner), "{queued_holders:?}");
        assert!(
            queued_holders.contains(&KvTransferCandidateSource::Worker(WorkerWithDpRank::new(
                1, 0
            ))) || cache_owner
        );
        placement.router.remove_worker(1).unwrap();
        let admitted = admit_queued_kv_fetch_target(&mut placement);
        assert_eq!(
            (admitted.scheduler_id, admitted.kv_hints),
            (0, None),
            "cache owner {cache_owner}"
        );
    }
}

#[test]
fn kv_fetch_source_maps_dp_rank_to_scheduler_id() {
    let mut args = replay_args();
    args.dp_size = 2;
    let mut placement = kv_fetch_placement(&args, router_config(), 2, true);
    occupy_worker_1(&mut placement, 1);
    // Worker 0 rank 0 caches the first block in G1, so the target lands there.
    placement
        .router
        .on_kv_events(vec![
            target_prefix_in_g2(1, 1),
            chain_store_event(0, 3, 0, &kv_fetch_target_hashes()[..1], StorageTier::Device),
        ])
        .unwrap();

    let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
    assert_eq!((placed.scheduler_id, placed.kv_hints), (0, fetch_hint(3)));
}

#[test]
fn removed_worker_is_never_a_kv_fetch_source() {
    let mut placement = kv_fetch_placement(&replay_args(), router_config(), 2, true);
    occupy_worker_1(&mut placement, 0);
    placement
        .router
        .on_kv_events(vec![target_prefix_in_g2(1, 0)])
        .unwrap();
    let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
    assert_eq!((placed.scheduler_id, placed.kv_hints), (0, fetch_hint(1)));

    // A draining worker keeps its indexed blocks but is no longer a source.
    placement.router.remove_worker(1).unwrap();
    let placed = place_now(&mut placement, &kv_fetch_target(2), 0.0);
    assert_eq!((placed.scheduler_id, placed.kv_hints), (0, None));

    // Without a hint-capable worker, lookups stop retaining candidates.
    placement.router.remove_worker(0).unwrap();
    let target = kv_fetch_target(3);
    let pending = placement
        .router
        .build_pending_request(&target, target.max_output_tokens, None, None)
        .unwrap();
    assert!(!placement.router.indexer.retain_kv_transfer_chain);
    assert!(pending.kv_transfer_candidates.is_none());
}

fn cache_owned(event: RouterEvent) -> RouterEvent {
    let owner = replay_cache_owner(WorkerWithDpRank::new(event.worker_id, event.event.dp_rank));
    RouterEvent::with_cache_owner(event.worker_id, event.event, event.storage_tier, owner)
}

#[test]
fn cache_owners_are_the_kv_fetch_sources_of_their_ranks() {
    let mut args = replay_args();
    args.dp_size = 2;
    args.engine.kvcr =
        Some(serde_json::from_value(serde_json::json!({"local_g2": {"num_blocks": 8}})).unwrap());
    let mut placement = kv_fetch_placement(&args, router_config(), 2, true);
    occupy_worker_1(&mut placement, 1);
    // Worker 0 rank 0 caches the first block in G1, so the target lands there. Worker 1
    // rank 1 holds the target in its own G2, which a worker with cache owners never serves.
    placement
        .router
        .on_kv_events(vec![
            target_prefix_in_g2(1, 1),
            chain_store_event(0, 3, 0, &kv_fetch_target_hashes()[..1], StorageTier::Device),
        ])
        .unwrap();
    let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
    assert_eq!((placed.scheduler_id, placed.kv_hints), (0, None));

    // The owner's chain is a source, and the engine pulls from the owner's rank.
    placement
        .router
        .on_kv_events(vec![cache_owned(target_prefix_in_g2(1, 1))])
        .unwrap();
    let placed = place_now(&mut placement, &kv_fetch_target(2), 0.0);
    assert_eq!(placed.kv_hints, fetch_hint(3));

    // A draining worker's cache owner is no source.
    placement.router.remove_worker(1).unwrap();
    let placed = place_now(&mut placement, &kv_fetch_target(3), 0.0);
    assert_eq!(placed.kv_hints, None);

    // The owner's residency scores for its rank until the worker's state is dropped,
    // and a later worker with the same id starts without it.
    let host_blocks = |placement: &KvRouterPlacement| {
        let target = kv_fetch_target(4);
        let pending = placement
            .router
            .build_pending_request(&target, target.max_output_tokens, None, None)
            .unwrap();
        let rank = WorkerWithDpRank::new(1, 1);
        pending
            .overlap
            .tier_overlap_blocks
            .host_pinned
            .get(&rank)
            .copied()
    };
    assert_eq!(host_blocks(&placement), Some(8));
    placement.router.finalize_worker_removal(1).unwrap();
    placement.router.add_worker(1, true).unwrap();
    assert_eq!(host_blocks(&placement), None);
}

#[test]
fn worker_added_mid_run_participates_in_kv_fetch_hints() {
    // Lookups retain no chain until a worker that takes hints arrives.
    let mut placement = kv_fetch_placement(&replay_args(), router_config(), 0, true);
    assert!(!placement.router.indexer.retain_kv_transfer_chain);
    for worker_id in [0, 1] {
        PlacementPolicy::<DirectRequest>::worker_ready(
            &mut placement,
            worker_topology(worker_id, 1, true),
            0.0,
        )
        .unwrap();
    }
    occupy_worker_1(&mut placement, 0);
    placement
        .router
        .on_kv_events(vec![target_prefix_in_g2(1, 0)])
        .unwrap();

    let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
    assert_eq!((placed.scheduler_id, placed.kv_hints), (0, fetch_hint(1)));
}

#[test]
fn affinity_waiter_refreshes_kv_fetch_candidates_with_its_overlap() {
    let mut policy = kv_fetch_placement(&replay_args(), router_config(), 2, true)
        .with_conversation_affinity(Some(Default::default()))
        .unwrap();
    // The session's first request binds it to worker 0, where its block is cached.
    let first = request(1, 3);
    let first_block = compute_block_hash_for_seq(&first.tokens, 64, BlockHashOptions::default())[0];
    policy
        .router
        .on_kv_events(vec![store_event(0, 1, first_block.0, StorageTier::Device)])
        .unwrap();
    let admitted = policy
        .router
        .on_request_arrival_for_session(&first, None, Some("a".into()), 0.0)
        .unwrap()
        .admissions;
    assert_eq!(admitted[0].worker_idx, 0);
    // The target waits for that binding; worker 1 stores its prefix meanwhile.
    assert!(
        policy
            .router
            .on_request_arrival_for_session(&kv_fetch_target(2), None, Some("a".into()), 0.0)
            .unwrap()
            .admissions
            .is_empty()
    );
    policy
        .router
        .on_kv_events(vec![target_prefix_in_g2(1, 0)])
        .unwrap();
    PlacementPolicy::<DirectRequest>::dispatch_committed(&mut policy, Uuid::from_u128(1), 0.0)
        .unwrap();

    let released = PlacementPolicy::<DirectRequest>::advance_clock(&mut policy, 0.0).unwrap();
    assert_eq!(released.len(), 1);
    assert_fetches_from_a_peer(&released[0]);
    assert_eq!(
        (released[0].scheduler_id, released[0].kv_hints),
        (0, fetch_hint(1))
    );
}

#[test]
fn kv_fetch_hint_names_a_busy_g1_holder() {
    // The chain then comes from the device tier: alone, with no lower tier, or
    // with the holder's G2 copy, which adds nothing past its G1 prefix.
    for g2_copy in [false, true] {
        let mut placement = kv_fetch_placement(&replay_args(), router_config(), 2, true);
        occupy_worker_1(&mut placement, 0);
        let mut events = vec![target_prefix(1, 0, StorageTier::Device)];
        if g2_copy {
            events.push(target_prefix_in_g2(1, 0));
        }
        placement.router.on_kv_events(events).unwrap();
        assert_eq!(placement.router.indexer.lower_tier.is_some(), g2_copy);

        let placed = place_now(&mut placement, &kv_fetch_target(1), 0.0);
        assert_eq!(
            (placed.scheduler_id, placed.kv_hints),
            (0, fetch_hint(1)),
            "g2_copy={g2_copy}"
        );
    }
}
